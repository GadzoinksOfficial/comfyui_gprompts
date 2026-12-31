"""
Meshy Multi-View (My Key)
From Gadzoinks Official
https://github.com/GadzoinksOfficial/comfyui_gprompts

Front, side and back views of a character -> textured 3D model, made by Meshy
with your own Meshy API key, so it uses the credits of your Meshy plan and not
Comfy credits.

The key lives in Settings > Gadzoinks > Meshy. It is never on the node: widget
values are saved into workflows and image metadata.

Each render costs credits, so:
  - a create request that may have reached Meshy is never sent twice;
  - the task id is written to disk as soon as Meshy accepts it. After a cancel,
    a lost connection or a ComfyUI restart, running the same thing again picks
    up that render instead of paying for a new one.
"""
import asyncio
import base64
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request

import comfy.model_management as model_management
import comfy.utils
import folder_paths
import numpy as np
from PIL import Image
from comfy_api.latest import Types
from comfy_api.latest import io as cio

from .common import get_logger
from .comfyui_gprompts import get_setting

log = get_logger("meshy")

API = "https://api.meshy.ai/openapi/v2"
KEY_HELP = "Settings > Gadzoinks > Meshy API key"
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 15 * 1024 * 1024      # Meshy's limit is 20 MB an image
MAX_TEXTURE_PROMPT = 800
GIVE_UP_SECONDS = 60 * 60
OFFLINE_SECONDS = 5 * 60                # keep trying this long when Meshy can't be reached
TASK_KEPT_SECONDS = 3 * 24 * 3600       # Meshy keeps results for 3 days
FORMATS = ("glb", "fbx")


class MeshyError(RuntimeError):
    def __init__(self, message, status=None, code="", retry_after=None):
        super().__init__(message)
        self.status, self.code, self.retry_after = status, code, retry_after


class MeshyOffline(MeshyError):
    """No answer from Meshy (as opposed to an answer that says no)."""


# --- HTTP ---------------------------------------------------------------------

def _seconds(value):
    try:
        return min(60.0, max(1.0, float(value)))
    except (TypeError, ValueError):
        return None


def _call(key, method, path, body=None, timeout=60):
    """(json, Retry-After seconds or None)"""
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json",
               "User-Agent": "comfyui_gprompts"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()), _seconds(r.headers.get("Retry-After"))
    except urllib.error.HTTPError as e:
        code, message = "", ""
        try:
            err = json.loads(e.read())
            err = err.get("error") if isinstance(err.get("error"), dict) else err
            code, message = str(err.get("code") or ""), str(err.get("message") or "")
        except Exception:
            pass
        raise MeshyError((message or f"HTTP {e.code}")[:400], e.code, code,
                         _seconds(e.headers.get("Retry-After"))) from None
    except (OSError, ValueError) as e:      # URLError, timeouts, a cut-off answer
        raise MeshyOffline(str(getattr(e, "reason", e))[:200]) from None
    except Exception as e:                  # http.client.IncompleteRead and friends
        raise MeshyOffline(type(e).__name__) from None


def _wait(seconds):
    """Sleep, but notice ComfyUI's Cancel button."""
    end = time.monotonic() + seconds
    while True:
        model_management.throw_exception_if_processing_interrupted()
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.5, left))


# --- Unfinished renders ---------------------------------------------------------

_tasks_lock = threading.Lock()


def _tasks_file():
    return os.path.join(folder_paths.get_user_directory(), "gadzoinks_meshy_tasks.json")


def _load_tasks():
    try:
        with open(_tasks_file()) as f:
            tasks = json.load(f)
        return {k: v for k, v in tasks.items() if time.time() - v["at"] < TASK_KEPT_SECONDS}
    except FileNotFoundError:
        return {}
    except Exception as e:
        log.warning(f"Meshy: could not read unfinished renders: {e}")
        return {}


def _remember(request_id, task_id):
    """task_id None forgets it."""
    with _tasks_lock:
        tasks = _load_tasks()
        if task_id:
            tasks[request_id] = {"task": task_id, "at": time.time()}
        elif tasks.pop(request_id, None) is None:
            return
        try:
            tmp = _tasks_file() + ".tmp"
            with open(tmp, "w") as f:
                json.dump(tasks, f, indent=2)
            os.replace(tmp, _tasks_file())
        except Exception as e:
            log.warning(f"Meshy: could not save the render's id: {e}")


# --- Images and request ---------------------------------------------------------

def _data_uri(image):
    """One HWC image tensor as a data URI."""
    pixels = (image.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(pixels)
    out = io.BytesIO()
    pil.save(out, "PNG")
    kind = "png"
    if out.tell() > MAX_IMAGE_BYTES:
        out, kind = io.BytesIO(), "jpeg"
        pil.convert("RGB").save(out, "JPEG", quality=95)
    return f"data:image/{kind};base64," + base64.b64encode(out.getvalue()).decode()


def collect_views(front, *others):
    """Every image, the front one first. A batch counts as several views."""
    images = [front[0]]
    for batch in (front[1:], *others):
        if batch is not None:
            images.extend(batch)
    if len(images) > MAX_IMAGES:
        raise ValueError(f"Meshy takes at most {MAX_IMAGES} views and {len(images)} are connected. "
                         "Use either other_views, or left/back/right, not both.")
    return images


def build_request(images, model, remesh, topology, target_polycount, texture, texture_resolution,
                  enable_pbr, texture_prompt, texture_image, pose_mode, ultra_mode, ultra_resolution):
    if ultra_mode and ultra_resolution == "4k" and model == "meshy-7.1":
        raise ValueError("4k ultra_resolution needs meshy-7.5 or latest")
    body = {
        "image_urls": [_data_uri(i) for i in images],
        "ai_model": model,
        "geometry_resolution": ultra_resolution if ultra_mode else "standard",
        "should_remesh": bool(remesh),
        "should_texture": bool(texture),
        "target_formats": list(FORMATS),
    }
    if remesh:
        body.update(topology=topology, target_polycount=int(target_polycount))
    if pose_mode:
        body["pose_mode"] = pose_mode.lower()
    if texture:
        body.update(texture_model="meshy-7", texture_resolution=texture_resolution,
                    enable_pbr=bool(enable_pbr))
        prompt = (texture_prompt or "").strip()
        if prompt and texture_image is not None:
            raise ValueError("Use texture_prompt or texture_image, not both")
        if len(prompt) > MAX_TEXTURE_PROMPT:
            raise ValueError(f"texture_prompt is {len(prompt)} characters; Meshy's limit is {MAX_TEXTURE_PROMPT}")
        if prompt:
            body["texture_prompt"] = prompt
        if texture_image is not None:
            body["texture_image_url"] = _data_uri(texture_image[0])
    return body


# --- Render -----------------------------------------------------------------------

def _balance_text(key):
    try:
        b, _ = _call(key, "GET", "/balance", timeout=20)
        text = f"{b['balance']:,} credits"
        monthly, permanent = b.get("monthly_credits"), b.get("permanent_credits")
        if monthly is not None and permanent is not None:
            text += f" ({monthly:,} monthly + {permanent:,} permanent)"
        resets = b.get("monthly_resets_at")
        if resets and resets / 1000 > time.time():
            text += time.strftime("\nMonthly credits refresh: %Y-%m-%d", time.localtime(resets / 1000))
        return text
    except Exception as e:
        # The model is made and paid for: never lose it over this
        log.warning(f"Meshy: could not read the balance: {e}")
        return "could not be read"


def _explain(e, key):
    """A MeshyError as a message that says what to do."""
    if e.status == 401:
        return f"Meshy did not accept the API key. Check {KEY_HELP}."
    if e.status == 402:
        return f"Meshy: not enough credits, or the key's credit limit is reached ({e}). Balance: {_balance_text(key)}"
    if e.status == 403:
        return f"Meshy refused the request. API access needs a paid Meshy plan. ({e})"
    if e.status == 429:
        return f"Meshy is busy or your plan's limit of renders at once is reached. Try again shortly. ({e})"
    return f"Meshy: {e}"


def _create(key, body):
    for attempt in range(4):
        try:
            task, _ = _call(key, "POST", "/multi-image-to-3d", body, timeout=180)
            if not task.get("id"):
                raise RuntimeError("Meshy's answer had no task id. Check your tasks on meshy.ai "
                                   "before running again: it may have started.")
            return task["id"]
        except MeshyError as e:
            if isinstance(e, MeshyOffline) or e.status >= 500:
                # It may have arrived: sending it again could pay twice
                raise RuntimeError(f"No clear answer from Meshy after sending the images ({e}). Check your tasks "
                                   "or balance on meshy.ai before running again: it may have started.") from None
            # 429 means it was not started, so asking again is safe
            if e.status != 429 or attempt == 3:
                raise RuntimeError(_explain(e, key)) from None
            _wait(e.retry_after or 5)


def _finish(key, task_id, progress):
    """Wait for the task. Returns it, succeeded or failed."""
    started = last_answer = time.monotonic()
    while True:
        pause = 5
        try:
            task, retry_after = _call(key, "GET", f"/tasks/{task_id}")
            last_answer = time.monotonic()
            if task.get("status") in ("SUCCEEDED", "FAILED", "CANCELED"):
                return task
            progress(task.get("progress") or 0)
            pause = retry_after or 5
        except MeshyError as e:
            passing = isinstance(e, MeshyOffline) or e.status == 429 or (e.status or 0) >= 500
            if not passing or time.monotonic() - last_answer > OFFLINE_SECONDS:
                raise
            pause = e.retry_after or 10
        if time.monotonic() - started > GIVE_UP_SECONDS:
            raise MeshyOffline("still not finished after an hour")
        _wait(pause)


def _download(url):
    for attempt in range(4):
        model_management.throw_exception_if_processing_interrupted()
        try:
            # A signed link: the API key is not sent
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
                size = r.headers.get("Content-Length")
                if data and (size is None or len(data) == int(size)):
                    return data
                error = "incomplete file"
        except Exception as e:
            error = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else type(e).__name__
        if attempt < 3:
            _wait(3)
    raise MeshyOffline(f"could not download the model: {error}")


def render(key, body, run_number):
    """Returns (task_id, {"glb": bytes, "fbx": bytes}, usage text)"""
    request_id = hashlib.sha256(json.dumps([body, run_number], sort_keys=True).encode()).hexdigest()
    bar = comfy.utils.ProgressBar(100)
    task_id = _load_tasks().get(request_id, {}).get("task")
    resumed = bool(task_id)
    if resumed:
        log.info(f"Meshy: picking up unfinished render {task_id}, no new charge")
    else:
        task_id = _create(key, body)
        _remember(request_id, task_id)
        log.info(f"Meshy: started {task_id}")

    try:
        task = _finish(key, task_id, lambda p: bar.update_absolute(min(int(p), 99)))
        if task["status"] != "SUCCEEDED":
            _remember(request_id, None)
            reason = (task.get("task_error") or {}).get("message") or task["status"].lower()
            raise RuntimeError(f"Meshy could not make the model: {reason[:400]}. "
                               "Meshy refunds the credits of failed renders. "
                               f"Balance: {_balance_text(key)}")
        urls = (task.get("output") or {}).get("model_urls") or {}
        if not urls.get("glb"):
            raise RuntimeError(f"Meshy finished task {task_id} but sent no GLB. See the task on meshy.ai.")
        files = {f: _download(urls[f]) for f in FORMATS if urls.get(f)}
    except MeshyError as e:
        if e.status == 404:
            _remember(request_id, None)
            raise RuntimeError(f"Meshy no longer has task {task_id}. Run again to make a new one.") from None
        problem = _explain(e, key).rstrip(".")
        raise RuntimeError(f"{problem}. The render ({task_id}) is not lost: run again with the same "
                           "images and settings to pick it up, no new charge.") from None

    out = folder_paths.get_output_directory()
    for ext, data in files.items():
        with open(os.path.join(out, f"{task_id}.{ext}"), "wb") as f:
            f.write(data)
    _remember(request_id, None)
    bar.update_absolute(100)

    cost = task.get("consumed_credits")
    usage = "Last render: " + ("cost not reported" if cost is None else f"{cost:,} credits")
    if resumed:
        usage += " (charged when it was started)"
    usage += f"\nBalance: {_balance_text(key)}\nTask: {task_id}"
    log.info("Meshy: " + usage.replace("\n", ", "))
    return task_id, files, usage


class GMeshyMultiView(cio.ComfyNode):
    @classmethod
    def define_schema(cls):
        view = "Optional. Leave unconnected when you use other_views."
        return cio.Schema(
            node_id="GMeshyMultiView",
            display_name="Meshy Multi-View (My Key)",
            category="gprompts/3d",
            description="Makes a 3D model from 1 to 4 views with your own Meshy API key and plan. "
                        f"Put the key in {KEY_HELP}; it is never saved in the workflow.",
            inputs=[
                cio.Image.Input("front", tooltip="The front view. Meshy wants it first."),
                cio.Image.Input("other_views", optional=True,
                                tooltip="The other views as one batch, from Load Character Views From Immich. "
                                        "Works whichever views the character has."),
                cio.Image.Input("left", optional=True, tooltip=view),
                cio.Image.Input("back", optional=True, tooltip=view),
                cio.Image.Input("right", optional=True, tooltip=view),
                cio.Image.Input("texture_image", optional=True,
                                tooltip="A picture to take the texture's style from. Not together with texture_prompt."),
                cio.Combo.Input("model", options=["meshy-7.5", "meshy-7.1", "latest"]),
                cio.Boolean.Input("remesh", default=True,
                                  tooltip="Off: Meshy's unprocessed triangle mesh; topology and target_polycount are ignored."),
                cio.Combo.Input("topology", options=["triangle", "quad"]),
                cio.Int.Input("target_polycount", default=300000, min=100, max=300000),
                cio.Boolean.Input("texture", default=True,
                                  tooltip="Off: mesh only, and cheaper. The texture settings are ignored."),
                cio.Combo.Input("texture_resolution", options=["2k", "4k", "8k"],
                                tooltip="8k costs more credits."),
                cio.Boolean.Input("enable_pbr", default=False,
                                  tooltip="Metallic, roughness and normal maps as well as color."),
                cio.String.Input("texture_prompt", default="", multiline=True,
                                 tooltip=f"Optional guidance for the texture, up to {MAX_TEXTURE_PROMPT} characters."),
                cio.Combo.Input("pose_mode", options=["", "A-pose", "T-pose"]),
                cio.Boolean.Input("ultra_mode", default=False,
                                  tooltip="Finer surface detail, for extra credits."),
                cio.Combo.Input("ultra_resolution", options=["2k", "4k"],
                                tooltip="Used when ultra_mode is on. 4k needs meshy-7.5 or latest."),
                # Not called "seed": ComfyUI would add "randomize after each run"
                # to it, and every run would then cost credits
                cio.Int.Input("run_number", default=1, min=0, max=2147483647,
                              tooltip="Change it to pay for another try with the same images and settings."),
            ],
            outputs=[
                cio.String.Output(display_name="model_file"),
                cio.Custom("MESHY_TASK_ID,STRING").Output(display_name="meshy_task_id"),
                cio.File3DGLB.Output(display_name="GLB"),
                cio.File3DFBX.Output(display_name="FBX"),
                cio.String.Output(display_name="api_usage",
                                  tooltip="Credits used by the last render, and the balance after it."),
            ],
            is_output_node=True,
        )

    @classmethod
    async def execute(cls, front, model, remesh, topology, target_polycount, texture, texture_resolution,
                      enable_pbr, texture_prompt, pose_mode, ultra_mode, ultra_resolution, run_number,
                      other_views=None, left=None, back=None, right=None, texture_image=None):
        def work():
            images = collect_views(front, other_views, left, back, right)
            body = build_request(images, model, remesh, topology, target_polycount, texture,
                                 texture_resolution, enable_pbr, texture_prompt, texture_image,
                                 pose_mode, ultra_mode, ultra_resolution)
            key = str(get_setting("meshy_api_key") or "").strip()
            if not key:
                raise ValueError(f"No Meshy API key. Make one at meshy.ai/settings/api and put it in {KEY_HELP}.")
            return render(key, body, run_number)

        # In a thread, so ComfyUI can run other nodes while Meshy works
        task_id, files, usage = await asyncio.to_thread(work)
        model_files = [Types.File3D(source=io.BytesIO(files[f]), file_format=f) if f in files else None
                       for f in FORMATS]
        return cio.NodeOutput(f"{task_id}.glb", task_id, *model_files, usage)


MESHY_NODES = {"GMeshyMultiView": GMeshyMultiView}
MESHY_DISPLAY_NAME_MAPPINGS = {"GMeshyMultiView": "Meshy Multi-View (My Key)"}
