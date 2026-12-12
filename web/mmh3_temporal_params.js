// Front-end helper for MMH3TemporalSplitParams: auto-show/hide the input groups
// that belong to the selected temporal_tile_mode, mirroring what
// Comfyui-MMH3-UltimateExtend's panel does for the same switch.
//
//   standard             -> anchor_strength, auto_split
//   standard + auto      -> cut_threshold, cut_min_shot_frames
//   tiled diff           -> tiled_overlap_mode, tiled_boundary_shift
//
// ('chained' is one of the overlap rules, not a mode: it runs the same one
// sampling run and the same windows as 'tiled diff'.)
//
// Hidden widgets keep their stored values and serialize as usual - the server
// side already clears the values a mode does not own, this is purely cosmetic.
import { app } from "../../scripts/app.js";

const TARGET_NODES = new Set(["MMH3TemporalSplitParams"]);
const MODE_WIDGET = "temporal_tile_mode";
const AUTO_WIDGET = "auto_split";
const STANDARD_WIDGETS = ["anchor_strength"];
const AUTO_WIDGETS = ["cut_threshold", "cut_min_shot_frames"];
const TILED_WIDGETS = ["tiled_overlap_mode"];
const SHIFT_WIDGETS = ["tiled_boundary_shift"];

function findWidget(node, name) {
    return node.widgets ? node.widgets.find((w) => w.name === name) : null;
}

function setWidgetVisible(node, name, visible) {
    const w = findWidget(node, name);
    if (!w) return;
    if ("hidden" in w) {
        // modern ComfyUI frontend: proper hidden flag, excluded from layout
        w.hidden = !visible;
        return;
    }
    // fallback for older frontends: park the widget as "converted"
    if (visible) {
        if (w.type === "converted-widget" && w.origType) {
            w.type = w.origType;
            if (w.origComputeOptions) w.computeOptions = w.origComputeOptions;
        }
    } else if (w.type !== "converted-widget") {
        w.origType = w.type;
        w.origComputeOptions = w.computeOptions;
        w.type = "converted-widget";
        w.computeOptions = () => {};
    }
}

function applyMode(node) {
    const modeWidget = findWidget(node, MODE_WIDGET);
    if (!modeWidget) return false;
    const mode = String(modeWidget.value || "standard");
    const chunked = mode === "standard";
    const autoWidget = findWidget(node, AUTO_WIDGET);
    const auto = chunked && !!(autoWidget && autoWidget.value);

    for (const name of STANDARD_WIDGETS) setWidgetVisible(node, name, chunked);
    setWidgetVisible(node, AUTO_WIDGET, chunked);
    for (const name of AUTO_WIDGETS) setWidgetVisible(node, name, auto);
    for (const name of TILED_WIDGETS) setWidgetVisible(node, name, !chunked);
    for (const name of SHIFT_WIDGETS) setWidgetVisible(node, name, !chunked);
    if (node.onResize) node.onResize(node.size);
    app.graph.setDirtyCanvas(true, true);
    return true;
}

function hookWidget(node, name) {
    const w = findWidget(node, name);
    if (!w) return;
    const origCallback = w.callback;
    w.callback = function () {
        const res = origCallback ? origCallback.apply(this, arguments) : undefined;
        applyMode(node);
        return res;
    };
}

app.registerExtension({
    name: "MMH3UltimateUpscale.TemporalTileMode",
    nodeCreated(node) {
        const cls = node.comfyClass || node.type;
        if (!TARGET_NODES.has(cls)) return;
        console.info("[MMH3-UltimateUpscale] temporal_tile_mode UI hook installed on", cls);

        hookWidget(node, MODE_WIDGET);
        hookWidget(node, AUTO_WIDGET);
        const origConfigure = node.onConfigure;
        node.onConfigure = function () {
            const res = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            setTimeout(() => applyMode(node), 0);
            return res;
        };
        setTimeout(() => applyMode(node), 0);
    },
});
