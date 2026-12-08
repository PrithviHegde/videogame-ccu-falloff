"""Plotly comparison chart with explicit drag and reset events for Streamlit."""

from base64 import b64encode
from functools import lru_cache
import gzip
import json

from plotly.offline import get_plotlyjs
import streamlit as st


@lru_cache(maxsize=1)
def chart_script() -> str:
    # Use the Plotly.js bundle from the installed package so the chart works offline.
    bundle = b64encode(gzip.compress(get_plotlyjs().encode(), mtime=0)).decode()
    return f'const bundle = "{bundle}";\n' + """
async function loadPlotly() {
    const bytes = Uint8Array.from(atob(bundle), byte => byte.charCodeAt(0));
    const source = await new Response(
        new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
    ).text();
    const url = URL.createObjectURL(new Blob(
        ["const module = {exports: {}};\\n", source, "\\nexport default module.exports;"],
        {type: "text/javascript"}
    ));
    try {
        return (await import(url)).default;
    } finally {
        URL.revokeObjectURL(url);
    }
}

const plotly = globalThis[Symbol.for("data511.plotly")] ??= loadPlotly();
const plotState = Symbol.for("data511.comparisonPlotState");

export default function ({ parentElement, data, setTriggerValue }) {
    const graph = parentElement.querySelector(".op-comparison-plot");
    const view = graph[plotState] ??= {pending: plotly};
    graph.style.height = data.height;
    view.emit = setTriggerValue;
    view.zoomed = data.zoomed;
    view.clickable = data.clickable;
    const size = () => ({width: graph.clientWidth, height: graph.clientHeight});
    view.pending = view.pending.then(async Plotly => {
        if (!graph.isConnected) return Plotly;
        view.dimensions = size();
        const layout = {...data.figure.layout, ...view.dimensions, uirevision: false, selections: []};
        view.updating = true;
        try {
            await Plotly.react(graph, data.figure.data, layout, data.config);
        } finally {
            view.updating = false;
        }
        if (!view.resize && graph.isConnected) {
            graph.on("plotly_selected", event => {
                const box = event?.selections?.at(-1);
                const interval = box?.type === "rect" ? [box.x0, box.x1] : event?.range?.x;
                if (!view.updating && interval?.length === 2) view.emit("interval", interval);
            });
            const reset = () => {
                if (view.updating || !view.zoomed) return;
                view.zoomed = false;
                view.emit("reset", true);
            };
            // A click (no drag) on a line or the background: focus that game, or
            // show all games again. Each carries its AppID (or "background") as
            // customdata. Only sent for charts that set data.clickable.
            graph.on("plotly_click", event => {
                const point = event?.points?.[0];
                if (view.updating || !view.clickable || point?.customdata === undefined) return;
                view.emit("focus", point.customdata);
            });
            // Clicking a game's name in the legend focuses it too, instead of
            // Plotly's default of hiding the line (which read as "broken").
            // Lines carry their AppID as customdata (see add_game in app.py).
            graph.on("plotly_legendclick", event => {
                const tag = event?.data?.[event.curveNumber]?.customdata?.[0];
                if (!view.clickable || tag === undefined) return true;
                if (!view.updating) view.emit("focus", tag);
                return false;
            });
            graph.on("plotly_legenddoubleclick", () => !view.clickable);
            // Plotly emits deselect for a double-click in horizontal selection mode.
            graph.on("plotly_deselect", reset);
            graph.on("plotly_doubleclick", reset);
            view.resize = new ResizeObserver(() => {
                const {width, height} = size();
                if (width && height && (width !== view.dimensions.width || height !== view.dimensions.height)) {
                    view.dimensions = {width, height};
                    Plotly.relayout(graph, view.dimensions);
                }
            });
            view.resize.observe(graph);
        }
        return Plotly;
    });
    return () => queueMicrotask(() => {
        if (graph.isConnected) return;
        view.resize?.disconnect();
        view.pending.then(Plotly => Plotly.purge(graph));
    });
}
"""


def render_comparison_chart(figure, config, height, zoomed, *, on_interval=None, on_reset=None,
                            on_focus=None, key: str = "trend") -> None:
    """Draw `figure`. `height` is a CSS height. Callbacks: on_interval (a drag, in
    select mode), on_reset (a double-click while zoomed), on_focus (a click on a
    line, a legend name or the background; only sent when on_focus is given)."""
    chart = st.components.v2.component(
        "player_activity_comparison", html='<div class="op-comparison-plot"></div>',
        js=chart_script(), isolate_styles=False,
    )
    chart(
        key=key,
        data={"figure": json.loads(figure.to_json()), "config": config, "height": height,
              "zoomed": zoomed, "clickable": on_focus is not None},
        on_interval_change=on_interval or (lambda: None),
        on_reset_change=on_reset or (lambda: None),
        on_focus_change=on_focus or (lambda: None),
    )
