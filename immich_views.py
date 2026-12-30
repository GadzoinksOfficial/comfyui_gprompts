"""Load Character Views From Immich: every view of one character at once, found
by the tags the gadzoinks sidecar gives them when it splits a character sheet
(front_<ID>, back_<ID>, left_<ID>, right_<ID>, and sheet_<ID> on the sheet).

Works with any Immich server: the tags can also be added by hand.
"""
import re

import torch

from comfy_api.latest import io as cio
from comfy_execution.graph_utils import ExecutionBlocker
from PIL import Image, ImageOps

from .common import DEFAULT_IMMICH_SERVER, IMMICH_SERVER_TOOLTIP, get_logger, immich_server_names, immich_url
from .comfyui_gprompts import get_immich_settings, get_missing, masked_settings, the_settings
from .image_fit import MAX_MEGAPIXELS_TOOLTIP
from .immich_importer import ImmichImporter, ImmichError
from .immich_loader import CHARACTER_VIEWS, character_ids, load_asset, to_tensors

log = get_logger("immich.views")

OTHER_VIEWS = [v for v in CHARACTER_VIEWS if v != "front"]


def _importer(server):
    settings = get_immich_settings(server)
    missing = get_missing(settings)
    if missing:
        log.debug("settings snapshot: %s", masked_settings(settings))
        raise ValueError(f"Load Character Views: missing {', '.join(missing)}. "
                         f"Open Settings, Gadzoinks to configure.")
    return ImmichImporter(immich_url(settings), settings.get("immich_apikey"),
                          importer_name="GLoadCharacterViewsFromImmich")


def _wanted_ids(text):
    """What was typed, then as the splitter would have written it: 'Jane Doe' is
    tagged Jane-Doe. Pasting the whole tag 'character_Jane' works too."""
    text = (text or "").strip()
    bare = re.sub(r"^character_", "", text, flags=re.IGNORECASE)
    return list(dict.fromkeys(i.lower() for i in (text, bare, re.sub(r"\s+", "-", bare)) if i))


def find_views(importer, character_id):
    """(id as it is in the tags, {view or 'sheet': asset}). A view that isn't
    there is left out."""
    tags = importer.list_tags()
    by_name = {}
    for tag in tags:
        value = str(tag.get("value") or tag.get("name") or "")
        by_name.setdefault(value.lower(), (value, tag["id"]))
    for wanted in _wanted_ids(character_id):
        found, name = {}, ""
        for view in [*CHARACTER_VIEWS, "sheet"]:
            value, tag_id = by_name.get(f"{view}_{wanted}", ("", None))
            if not tag_id:
                continue
            assets = [a for a in importer.search_images(tag_id=tag_id) if not a.get("isTrashed")]
            if not assets:
                continue            # the tag outlives its images
            # Views have the date of their sheet, so go by when they were added.
            assets.sort(key=lambda a: (str(a.get("createdAt") or ""), str(a.get("fileCreatedAt") or ""),
                                       str(a["id"])))
            if len(assets) > 1:
                log.warning(f"Load Character Views: {len(assets)} images are tagged '{value}'; "
                            f"using the newest, {assets[-1].get('originalFileName')}.")
            found[view] = assets[-1]
            name = name or value.partition("_")[2]
        if found:
            return name, found
    known = character_ids(str(t.get("value") or t.get("name") or "") for t in tags)
    more = f" ... and {len(known) - 25} more" if len(known) > 25 else ""
    raise ValueError(f"Load Character Views: nothing in Immich is tagged as a view of "
                     f"'{character_id.strip()}'. Characters: "
                     + ((", ".join(known[:25]) + more) if known else "(none)"))


def _flatten(img):
    """Transparent views on white: an IMAGE has no transparency, and dropping it
    would show whatever color the hidden pixels have."""
    if "A" not in img.getbands() and "transparency" not in img.info:
        return img
    rgba = img.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert("RGB")


def _batch(images):
    """One IMAGE batch. All have to be the same size; the splitter's are, but
    views tagged by hand may not be, so those are fitted to the first one."""
    size = images[0].size
    fitted = [i if i.size == size else
              ImageOps.pad(i.convert("RGB"), size, Image.LANCZOS, color=i.convert("RGB").getpixel((0, 0)))
              for i in images]
    return torch.cat([to_tensors(i)[0] for i in fitted], dim=0)


class GLoadCharacterViewsFromImmich(cio.ComfyNode):
    @classmethod
    def define_schema(cls):
        return cio.Schema(
            node_id="GLoadCharacterViewsFromImmich",
            display_name="Load Character Views From Immich",
            category="gprompts/immich",
            description=(
                "Loads every view of a character (front, back, left, right) by its ID, from the "
                "tags made when a character sheet is split. For Meshy: Multi-Image to Model, "
                "connect 'front' to the first image and 'other_views' to the second; that works "
                "with or without a right view. "
                "Server and API key come from Settings > Gadzoinks."
            ),
            search_aliases=["immich", "character sheet", "character views", "meshy", "front back left right"],
            inputs=[
                cio.String.Input("character_id", default="",
                                 tooltip="The ID in the tags: 6315 for front_6315, back_6315 and so "
                                         "on. Not case-sensitive."),
                cio.Float.Input("max_megapixels", default=0.0, min=0.0, max=64.0, step=0.1,
                                tooltip=MAX_MEGAPIXELS_TOOLTIP),
                cio.Combo.Input("server", options=immich_server_names(the_settings),
                                default=DEFAULT_IMMICH_SERVER, optional=True,
                                tooltip=IMMICH_SERVER_TOOLTIP),
            ],
            outputs=[
                cio.Image.Output("front", display_name="front"),
                cio.Image.Output("other_views", display_name="other_views",
                                 tooltip="Left, back and right in one batch, without any that "
                                         "don't exist."),
                cio.Image.Output("left", display_name="left",
                                 tooltip="Nodes connected to a view that doesn't exist are skipped."),
                cio.Image.Output("back", display_name="back"),
                cio.Image.Output("right", display_name="right"),
                cio.Image.Output("sheet", display_name="sheet",
                                 tooltip="The original character sheet, if it has the sheet_ tag."),
                cio.String.Output("views_found", display_name="views_found",
                                  tooltip="Such as 'front, left, back'."),
            ],
        )

    @classmethod
    def validate_inputs(cls, character_id="", **kwargs):
        # None: it's connected, and not known yet.
        if character_id is not None and not character_id.strip():
            return "Set a character_id."
        return True

    @classmethod
    def fingerprint_inputs(cls, character_id="", max_megapixels=0.0, server=DEFAULT_IMMICH_SERVER):
        """The images' ids: nodes after this one, such as a paid 3D service, run again
        when the views were replaced in Immich and not otherwise."""
        if not (character_id or "").strip():
            return ""               # connected: the other node decides
        try:
            _, found = find_views(_importer(server), character_id)
        except (ImmichError, ValueError):
            return float("nan")     # never equal, so it runs and reports the error
        return ",".join(f"{view}={asset['id']}" for view, asset in found.items())

    @classmethod
    def execute(cls, character_id, max_megapixels=0.0, server=DEFAULT_IMMICH_SERVER) -> cio.NodeOutput:
        if not (character_id or "").strip():
            raise ValueError("Load Character Views: character_id is empty.")
        importer = _importer(server)
        try:
            name, found = find_views(importer, character_id)
            if "front" not in found:
                raise ValueError(f"Load Character Views: '{name}' has no front view. Found: "
                                 f"{', '.join(found)}. Tag one front_{name} in Immich.")
            images = {view: _flatten(load_asset(importer, asset, max_megapixels)[0])
                      for view, asset in found.items()}
        except ImmichError as e:
            raise ValueError(f"Load Character Views: {e}") from e

        def single(view):
            return to_tensors(images[view])[0] if view in images else ExecutionBlocker(None)

        others = [images[v] for v in OTHER_VIEWS if v in images]
        views_found = ", ".join(v for v in CHARACTER_VIEWS if v in images)
        log.info(f"Load Character Views: {name}: {views_found}" + (" and the sheet" if "sheet" in images else ""))
        return cio.NodeOutput(single("front"), _batch(others) if others else ExecutionBlocker(None),
                              single("left"), single("back"), single("right"), single("sheet"), views_found)


IMMICH_VIEWS_NODES = {"GLoadCharacterViewsFromImmich": GLoadCharacterViewsFromImmich}
IMMICH_VIEWS_DISPLAY_NAME_MAPPINGS = {"GLoadCharacterViewsFromImmich": "Load Character Views From Immich"}
