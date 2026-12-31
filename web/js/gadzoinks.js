import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { getPngMetadata, getWebpMetadata, importA1111, getLatentMetadata } from "../../scripts/pnginfo.js";
import { ComfyWidgets } from "../../scripts/widgets.js";
import { createElement as $el, getClosestOrSelf, setAttributes } from "./utils_dom.js";

console.log("LOADED GPROMPTS");

function dprint(...args) {
   // console.log(...args);
}

// Single source of truth for the settingId -> backend key mapping.
// (Previously duplicated in setup() and the request_settings listener.)
const SETTING_MAP = {
    "Gadzoinks.immich.base_tags":        "immich_base_tags",
    "Gadzoinks.immich.default_album":    "immich_default_album",
    "Gadzoinks.immich_save_also":        "immich_save_also",
    "Gadzoinks.immich.port":             "immich_port",
    "Gadzoinks.immich.hostname":         "immich_hostname",
    "Gadzoinks.immich.apikey":           "immich_apikey",
    "Gadzoinks.immich.include.hostname": "immich_includehostname",
    "Gadzoinks.immich.servers":          "immich_servers",
    "Gadzoinks.immich.api_keys":         "immich_api_keys",
    "Gadzoinks.llm.api_key":             "llm_api_key",
    "Gadzoinks.llm.api_keys":            "llm_api_keys",
    "Gadzoinks.llm.servers":             "llm_servers",
    "Gadzoinks.meshy.api_key":           "meshy_api_key",
    "Gadzoinks.debug_logging":           "debug_logging",
};

function collectSettings() {
    const payload = {};
    for (const [settingId, backendKey] of Object.entries(SETTING_MAP)) {
        const value = app.ui.settings.getSettingValue(settingId);
        // Skip undefined/null so an uninitialized settings store sends
        // nothing rather than blanks. The backend also guards against
        // blanks/placeholders, but don't send junk in the first place.
        if (value !== undefined && value !== null) {
            payload[backendKey] = value;
        }
    }
    return payload;
}

// The server's saved settings are the source of truth. Automatic syncs (page
// load, reconnect, backend request) send this browser's values in "fill"
// mode: the server only uses them for settings it has no value for, so a
// stale tab or another computer can't overwrite the current hostname.
// Only an edit in Settings > Gadzoinks is sent in "set" mode and overwrites.
async function syncSettingsToBackend(reason) {
    const payload = collectSettings();
    dprint(`Syncing settings to backend (${reason}, fill only):`, payload);
    return setbackendVariables(payload, "fill");
}

// onChange also fires while ComfyUI loads the settings store, and when we
// copy the server's values into this browser (pullServerSettings). Neither
// is a user edit, so neither may overwrite the server.
let settingsReady = false;
let applyingServerValues = false;

function pushEdit(backendKey, afterEdit) {
    return async (value, oldValue) => {
        if (!settingsReady || applyingServerValues) { return; }
        if (value === oldValue) { return; }
        dprint(`Setting edited: ${backendKey}`);
        await setbackendVariables({[backendKey]: value}, "set");
        await afterEdit?.();
    };
}

// Copy the server's values into this browser's Settings screen, so it shows
// what the nodes really use (and a stale tab is corrected, not obeyed).
// Secret values (API keys, named servers) are never sent by the server.
async function pullServerSettings() {
    let values;
    try {
        const response = await api.fetchApi("/gprompts/settings/current");
        if (!response || !response.ok) { return; }  // older backend
        values = (await response.json()).values || {};
    } catch (e) {
        dprint("Could not read server settings:", e);
        return;
    }
    const settings = app.ui.settings;
    const setValue = (settings.setSettingValueAsync || settings.setSettingValue).bind(settings);
    applyingServerValues = true;
    try {
        for (const [settingId, backendKey] of Object.entries(SETTING_MAP)) {
            let serverValue = values[backendKey];
            if (serverValue === undefined || serverValue === null || serverValue === "") { continue; }
            const local = settings.getSettingValue(settingId);
            if (typeof local === "boolean" && typeof serverValue !== "boolean") {
                serverValue = ["true", "1", "on", "yes"].includes(String(serverValue).trim().toLowerCase());
            }
            if (String(local) !== String(serverValue)) {
                dprint(`Using the server's ${backendKey} in this browser`);
                await setValue(settingId, serverValue);
            }
        }
    } catch (e) {
        dprint("Could not apply server settings:", e);
    } finally {
        applyingServerValues = false;
    }
}

app.registerExtension({
    name: "Comfy.GPrompts.settings",
    settings: [
        {
            id: "Gadzoinks.immich.include.hostname",
            name: "Include hostname in metadata",
            defaultValue: true,
            type: "boolean",
            options: [
                { value: true, text: "On" },
                { value: false, text: "Off" },
            ],
            category: ["Gadzoinks", "Account", "IncludeHostname"],
            onChange: pushEdit("immich_includehostname"),
        },
        {
            id: "Gadzoinks.immich_save_also",
            name: "Save Image to Disk",
            defaultValue: true,
            type: "boolean",
            options: [
                { value: true, text: "On" },
                { value: false, text: "Off" },
            ],
            category: ["Gadzoinks", "Account", "Save_also"],
            onChange: pushEdit("immich_save_also"),
        },
        {
            id: "Gadzoinks.immich.base_tags",
            name: "Default Tags (optional)",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Account", "Tags"],
            onChange: pushEdit("immich_base_tags"),
        },
        {
            id: "Gadzoinks.immich.default_album",
            name: "Default Album (optional)",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Account", "Album"],
            onChange: pushEdit("immich_default_album"),
        },
        {
            id: "Gadzoinks.immich.port",
            name: "Immich server port",
            type: "text",
            defaultValue: "2283",
            category: ["Gadzoinks", "Account", "Port"],
            onChange: pushEdit("immich_port"),
        },
        {
            // NOTE: defaults are now empty instead of "example.local"/"secret".
            // A fresh client answering the settings broadcast with those
            // placeholder values would overwrite real settings on the server
            // (the backend also rejects the old placeholders defensively).
            id: "Gadzoinks.immich.hostname",
            name: "Immich server hostname",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Account", "Hostname"],
            onChange: pushEdit("immich_hostname"),
        },
        {
            id: "Gadzoinks.immich.apikey",
            name: "Immich Server Api Key",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Account", "Apikey"],
            onChange: pushEdit("immich_apikey"),
        },
        {
            // More servers, picked by name in the Immich nodes' server list. The
            // hostname above is "default". Only the name is saved in workflows.
            id: "Gadzoinks.immich.servers",
            name: "Immich servers, named (name=address; name=address)",
            tooltip: "Extra Immich servers, e.g. studio=http://192.168.1.30:2283; " +
                     "photos=https://photos.example.com " +
                     "Pick one by name with server on the Immich nodes. Each needs a key below.",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Account", "Servers"],
            onChange: pushEdit("immich_servers", () => refreshImmichServers()),
        },
        {
            id: "Gadzoinks.immich.api_keys",
            name: "Immich API keys, named (name=key; name=key)",
            tooltip: "The API key for each named Immich server, under the same name, " +
                     "e.g. studio=abc123; photos=def456",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Account", "ServerKeys"],
            onChange: pushEdit("immich_api_keys"),
        },
        {
            // API keys for "Prompt Enhancer Loader (API)". Kept here, not on the
            // node, so they never end up in saved workflows or image metadata.
            id: "Gadzoinks.llm.api_key",
            name: "LLM API key (default)",
            tooltip: "Used by Prompt Enhancer Loader (API) when its api_key_name is blank.",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "LLM", "ApiKey"],
            onChange: pushEdit("llm_api_key"),
        },
        {
            id: "Gadzoinks.llm.api_keys",
            name: "LLM API keys, named (name=key; name=key)",
            tooltip: "Extra keys for other providers, e.g. openrouter=sk-or-...; dashscope=sk-... " +
                     "Select one on the loader with api_key_name.",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "LLM", "ApiKeys"],
            onChange: pushEdit("llm_api_keys"),
        },
        {
            // Server addresses for Prompt Enhancer Loader (API), picked by name in
            // its base_url, so the address is not saved into workflows or images.
            id: "Gadzoinks.llm.servers",
            name: "LLM servers, named (name=url; name=url)",
            tooltip: "Server addresses for Prompt Enhancer Loader (API), e.g. " +
                     "openrouter=https://openrouter.ai/api/v1; studio=http://192.168.1.20:11434/v1 " +
                     "Type the name in the loader's base_url.",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "LLM", "Servers"],
            onChange: pushEdit("llm_servers"),
        },
        {
            // Kept here, not on the node, so it never ends up in saved
            // workflows or image metadata.
            id: "Gadzoinks.meshy.api_key",
            name: "Meshy API key",
            tooltip: "Used by Meshy Multi-View (My Key). Renders use the credits of your own " +
                     "Meshy plan. Make a key at meshy.ai/settings/api",
            type: "text",
            defaultValue: "",
            category: ["Gadzoinks", "Meshy", "ApiKey"],
            onChange: pushEdit("meshy_api_key"),
        },
        {
            // Debug detail in the ComfyUI console. Turn on when reporting a problem.
            id: "Gadzoinks.debug_logging",
            name: "Debug logging (console)",
            tooltip: "Show Gadzoinks debug messages in the ComfyUI console and log. " +
                     "Turn on when reporting a problem; API keys are never logged.",
            type: "boolean",
            defaultValue: false,
            category: ["Gadzoinks", "Debug", "Logging"],
            onChange: pushEdit("debug_logging"),
        },
    ],
    async setup() {
        dprint("Setting up Gadzoinks extension setup()");
        // On load: show the server's settings in this browser, then offer
        // this browser's values for anything the server doesn't have yet
        // (first run). Edits are accepted only after this.
        setTimeout(async () => {
            await pullServerSettings();
            await syncSettingsToBackend("initial load");
            settingsReady = true;
            await refreshImmichServers();
        }, 500);

        // Re-sync whenever the websocket reconnects (fill only). Over a weak
        // link (VPN) the server may have restarted and lost its in-memory
        // settings; this fills them in again without overwriting anything.
        api.addEventListener("reconnected", () => {
            dprint("Websocket reconnected");
            syncSettingsToBackend("reconnect").then(() => refreshImmichServers());
        });

        api.addEventListener("gprompts_executed", ({detail}) => {
            const {node_id, result} = detail;
            dprint("gprompts_executed result", result);
            dprint("gprompts_executed node_id", node_id);
            if (!node_id || !result) { dprint("gprompts_executed node_id return B1"); return; }
            const node = app.graph.getNodeById(node_id);
            if (!node) { dprint("no node"); return; }
            if (!node.properties._meta) { node.properties._meta = {}; }
            node.properties._meta.computed_result = result;
            node.properties._meta.computed_prompt = result;
            for (const widget of node.widgets || []) {
                if (widget.name === "computed_prompt") {
                    widget.value = result;
                    dprint("Updated widget value");
                    break;
                }
            }
            app.graph.setDirtyCanvas(true);
            dprint(node.properties._meta);
        });

        api.addEventListener("gadzoinks.request_settings", () => {
            dprint("Backend requested settings, sending...");
            syncSettingsToBackend("backend request");
        });
    },
    async init(app) {
        dprint("Setting up Gadzoinks init()");
    },
});

async function setbackendVariables(params = {}, mode = "fill") {
    const payload = {};
    for (const [key, value] of Object.entries(params)) {
        if (value != null) { payload[key] = value; }
    }
    if (Object.keys(payload).length === 0) { return null; }
    payload._mode = mode;
    try {
        // POST with a JSON body so the API key doesn't end up in URLs /
        // server access logs. Falls back to the legacy GET endpoint if the
        // backend is an older version without the POST route.
        const response = await api.fetchApi("/gprompts/setting", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        if (response && response.status === 404) {
            return legacyGetFallback(payload);
        }
        return response;
    } catch (e) {
        dprint("POST /gprompts/setting failed, trying legacy GET:", e);
        return legacyGetFallback(payload);
    }
}

async function legacyGetFallback(payload) {
    const urlParams = new URLSearchParams();
    for (const [key, value] of Object.entries(payload)) {
        urlParams.append(key, value);
    }
    return api.fetchApi(`/gprompts/setting?${urlParams.toString()}`);
}


// ---------------------------------------------------------------------------
// Immich nodes: keep the server list current when the named servers change, so
// a new one can be picked without reloading the page.
// ---------------------------------------------------------------------------
const IMMICH_NODES = ["GLoadImageFromImmich", "GLoadCharacterViewsFromImmich", "GImageSaveImmich", "GSaveVideoToImmich", "GSaveAudioToImmich"];
let immichServers = null;       // names from the backend; null until first read

function applyImmichServers(node) {
    const widget = node.widgets?.find((w) => w.name === "server");
    // The node's own choice is kept even if it is not in the list (a workflow
    // from another machine): running it then says which server is missing.
    if (widget?.options && immichServers) widget.options.values = [...immichServers];
}

function forEachNode(graph, fn) {
    for (const node of graph?.nodes ?? graph?._nodes ?? []) {
        fn(node);
        if (node.subgraph) forEachNode(node.subgraph, fn);
    }
}

async function refreshImmichServers() {
    try {
        const response = await api.fetchApi("/gadzoinks/immich/servers");
        if (!response.ok) return;           // older backend
        immichServers = (await response.json()).servers;
    } catch (e) {
        dprint("Could not read the Immich server names:", e);
        return;
    }
    forEachNode(app.graph, (node) => {
        if (IMMICH_NODES.includes(node.comfyClass ?? node.type)) applyImmichServers(node);
    });
    app.graph?.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "Gadzoinks.ImmichServers",
    nodeCreated(node) {
        if (IMMICH_NODES.includes(node.comfyClass)) applyImmichServers(node);
    },
});


// ---------------------------------------------------------------------------
// Load Image From Immich: "choose album" / "choose tag" pickers, and
// Load Character Views From Immich: "choose character".
// The text boxes stay as they are (typeable, linkable, saved as
// before); each picker lists the names from Immich and fills its box. The
// picker buttons are not saved with the workflow or sent to the server.
// ---------------------------------------------------------------------------
const IMMICH_ANY = "(any)";
const IMMICH_REFRESH = "↻ refresh list";
// Node -> its text boxes that get a picker: what it lists, and the names' key
// in the backend's answer.
const IMMICH_PICKERS = {
    GLoadImageFromImmich: {
        album: { label: "album", key: "albums", canBeBlank: true },
        tag: { label: "tag", key: "tags", canBeBlank: true },
    },
    GLoadCharacterViewsFromImmich: {
        character_id: { label: "character", key: "characters", canBeBlank: false },
    },
};

async function fetchImmichNames(server, refresh) {
    const query = new URLSearchParams({ server });
    if (refresh) query.set("refresh", "1");
    try {
        const response = await api.fetchApi(`/gadzoinks/immich/names?${query}`);
        if (!response.ok) {
            return { albums: [], tags: [], error: `the server answered ${response.status} (restart ComfyUI after updating the node?)` };
        }
        return await response.json();
    } catch (e) {
        return { albums: [], tags: [], error: String(e) };
    }
}

function menuEvent(event) {
    // The button passes its pointer event in most frontend versions; otherwise
    // open where the mouse last was on the canvas. The menu only places itself
    // at a real MouseEvent, so anything else is wrapped in one.
    const canvas = app.canvas;
    let src = event;
    if (!src || src.clientX === undefined) src = canvas?.last_mouse_event || canvas?.pointer?.eDown;
    if (!src || src.clientX === undefined) {
        const rect = canvas?.canvas?.getBoundingClientRect?.() || { left: 100, top: 100 };
        src = { clientX: rect.left + 100, clientY: rect.top + 100 };
    }
    if (src instanceof MouseEvent) return src;
    return new MouseEvent("pointerdown", { clientX: src.clientX, clientY: src.clientY, bubbles: true });
}

async function openImmichPicker(node, target, picker, event, refresh = false) {
    const ev = menuEvent(event);
    const server = node.widgets?.find((w) => w.name === "server")?.value || "default";
    const data = await fetchImmichNames(server, refresh);
    const names = data[picker.key] || [];
    const top = picker.canBeBlank ? [IMMICH_ANY] : [];
    const values = [...top, ...names, IMMICH_REFRESH];
    if (data.error) {
        values.splice(top.length, 0, { content: `⚠ ${data.error}`, disabled: true });
    } else if (!names.length) {
        values.splice(top.length, 0, { content: `no ${picker.label}s in Immich`, disabled: true });
    }
    new LiteGraph.ContextMenu(values, {
        event: ev,
        // "dark" is the combo-box style; the frontend adds a type-to-filter box to it.
        className: "dark",
        title: `Immich ${picker.label}s` + (server === "default" ? "" : ` on ${server}`),
        callback: (value) => {
            const v = typeof value === "string" ? value : value?.content;
            if (v === IMMICH_REFRESH) {
                openImmichPicker(node, target, picker, ev, true);
                return;
            }
            if (typeof value !== "string") return;          // a disabled note
            target.value = v === IMMICH_ANY ? "" : v;
            target.callback?.(target.value);
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        },
    });
}

app.registerExtension({
    name: "Gadzoinks.ImmichLoaderPickers",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const pickers = IMMICH_PICKERS[nodeData?.name];
        if (!pickers) return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            for (const [field, picker] of Object.entries(pickers)) {
                const target = this.widgets?.find((w) => w.name === field);
                if (!target) continue;
                // Appended after all real widgets, and not serialized, so saved
                // workflows keep their widget positions.
                const button = this.addWidget("button", `▾ choose ${picker.label}`, null,
                    (widget, canvas, node, pos, event) => openImmichPicker(this, target, picker, event),
                    { serialize: false });
                button.serialize = false;
            }
            return r;
        };
    },
});
