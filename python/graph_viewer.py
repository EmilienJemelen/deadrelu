"""Interactive notebook view of the annotated graph: pan, zoom, search, and a clickable strip of dead rates."""

import html
import json
import os
import uuid
from pathlib import Path

UID_PLACEHOLDER = "__DNV__"
TEMPLATE = Path(__file__).with_name("graph_viewer.html").read_text(encoding="utf-8")


class GraphView:
    """What visualization() returns: Jupyter displays its HTML; any other attribute (.pipe(), .render(),
    .source...) is the static graphviz graph's, except display methods."""

    def __init__(self, graph, page, nb_layers):
        self.graph = graph
        self.page = page
        self.nb_layers = nb_layers

    def __getattr__(self, name):
        graph = self.__dict__.get("graph")
        if graph is None or name.startswith(("_repr_", "_ipython_")):
            raise AttributeError(name)
        return getattr(graph, name)

    def __repr__(self):
        return f"<GraphView of {self.nb_layers} measured layers: .graph is the graphviz.Digraph>"

    def _repr_mimebundle_(self, include=None, exclude=None):
        return {"text/html": self.to_html(), "text/plain": repr(self)}

    def to_html(self, standalone=False):
        """The view's HTML with fresh element ids; standalone=True: a complete page, to open in a browser."""
        page = self.page.replace(UID_PLACEHOLDER, "dnv" + uuid.uuid4().hex[:10])
        if standalone:
            page = (
                '<!DOCTYPE html>\n<html><head><meta charset="utf-8">'
                "<title>Dead neurons</title></head>"
                f'<body style="margin:16px;background:#f9f9f9">{page}</body></html>'
            )
        return page


def interactive_html(svg, layers, clusters, header, height):
    """
    HTML of the view, element ids prefixed with UID_PLACEHOLDER. svg: the graph rendered with that prefix;
    layers: the measured layers (annotate_layers); clusters: [(module path, cluster id)] for the search;
    header: totals and legend (summarize), None without measurement; height: of the viewport, in pixels.
    """
    names = [name for name, _ in clusters] or [layer["label"] for layer in layers]
    placeholder = f"Find a layer, e.g. {names[len(names) // 2]}" if names else "Find a layer"
    options = [layer["label"] for layer in layers] + [name for name, _ in clusters]
    data = {
        "layers": [{"label": layer["label"], "node": f"{UID_PLACEHOLDER}-n{layer['dot_id']}"} for layer in layers],
        "clusters": [{"name": name, "id": f"{UID_PLACEHOLDER}-c{cid}"} for name, cid in clusters],
    }
    return (
        TEMPLATE.replace("__HEADER__", _header_html(header))
        .replace("__STRIP__", _strip_html(layers) if header is not None else "")
        .replace("__OPTIONS__", "".join(f'<option value="{html.escape(n)}">' for n in options))
        .replace("__PLACEHOLDER__", html.escape(placeholder))
        .replace("__HEIGHT__", str(int(height)))
        .replace("__SVG__", svg[svg.index("<svg") :])
        .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    )


def _header_html(header):
    """Title, totals (explained on hover) and color legend."""
    if header is None:
        return ""
    swatches = "".join(
        f'<span class="dnv-key"><i style="background:{color}"></i>{html.escape(text)}</span>'
        for color, text in header["legend"]
    )
    stats = " &middot; ".join(
        f'<span title="{html.escape(tip)}">{html.escape(text)}</span>' for text, tip in header["stats"]
    )
    return (
        '<div class="dnv-head">'
        f'<div class="dnv-title"><b>{html.escape(header["title"])}</b>'
        f' <span class="dnv-muted">{html.escape(header["subtitle"])}</span></div>'
        f'<div class="dnv-stat">{stats}</div>'
        f'<div class="dnv-legend">{swatches}</div>'
        "</div>"
    )


def _strip_html(layers):
    """Bar chart of the dead rate of each measured layer (0-100%), one clickable bar per layer, grouped by the first
    level of the module paths that splits the layers (layer1..layer4 for a ResNet), without their common prefix."""
    if not layers:
        return ""
    paths = [layer["label"].split("#")[0].split(".") for layer in layers]
    depth = 1
    while depth < max(map(len, paths)) and len({tuple(p[:depth]) for p in paths}) < 2:
        depth += 1
    groups = [p[:depth] for p in paths]
    common = len(os.path.commonprefix(groups))
    show_groups = len({tuple(g) for g in groups}) < len(groups)
    runs = []
    for layer, group in zip(layers, groups):
        name = ".".join(group[common:] or group)
        if not runs or runs[-1][0] != name:
            runs.append([name, []])
        runs[-1][1].append(layer)

    parts = []
    for group, members in runs:
        bars = []
        for layer in members:
            if layer["status"] == "dead":
                height = f'height:max(4px,{layer["pct"]:.2f}%);'
                bar = f'<i class="" style="{height}background:{layer["color"]}"></i>'
            else:
                bar = f'<i class="dnv-tick" style="background:{layer["color"]}"></i>'
            bars.append(
                f'<div class="dnv-bar" data-l="{html.escape(layer["label"])}" '
                f'data-t="{html.escape(layer["tooltip"])}">{bar}</div>'
            )
        label = f'<div class="dnv-glabel">{html.escape(group)}</div>' if show_groups else ""
        parts.append(
            f'<div class="dnv-group" style="flex:{len(members)} 1 0">'
            f'<div class="dnv-bars">{"".join(bars)}</div>{label}</div>'
        )
    width = 18 * len(layers) + 8 * len(runs)
    return (
        '<div class="dnv-strip"><div class="dnv-axis"><span>100%</span><span>0%</span></div>'
        f'<div class="dnv-groups" style="max-width:{width}px">{"".join(parts)}</div>'
        "</div>"
    )
