"""
Drawing of the annotated architecture: torchview's DOT is parsed into nodes,
submodule boxes and edges, then emitted as a new graphviz graph.
"""

import html
import re
from collections import defaultdict

import graphviz

DEAD_COLORS = [(10, "#fcbba1"), (25, "#fc9272"), (50, "#fb6a4a"), (75, "#ef3b2c"), (100, "#cb181d")]
CLEAN_COLOR = "#c7e9c0"
EXCLUDED_COLOR = "#e0e0e0"
KEPT_OPERATIONS = {"relu", "sigmoid", "tanh", "softmax", "add", "add_", "cat"}

FONT = "Arial"
INK = "#1f2328"
INK_MUTED = "#656d76"
UNMEASURED_FILL = "#ffffff"
UNMEASURED_BORDER = "#c9d1d9"
OPERATION_FILL = "#eef1f4"
TENSOR_FILL = "#3d4450"
EDGE_COLOR = "#8c959f"
CLUSTER_FILLS = ["#f6f8fa", "#eceff3", "#e2e7ec", "#d9dfe6"]
CLUSTER_BORDER = "#d0d7de"

NODE_LINE = re.compile(r"^\s*(\d+)\s*\[label=<(.*)>\s*fillcolor=(\w+)\]\s*$", re.S)
EDGE_LINE = re.compile(r'^\s*(\d+)\s*->\s*(\d+)\s*(?:\[label="?\s*([^"\]]*?)"?\])?\s*$')
CELL = re.compile(r"<TD[^>]*>(.*?)</TD>", re.S)
NODE_KINDS = {"lightyellow": "tensor", "darkseagreen1": "module", "aliceblue": "function"}


def dead_color(pct):
    """Fill color of a layer, binned on its percentage of dead units."""
    for upper, color in DEAD_COLORS:
        if pct <= upper:
            return color
    return DEAD_COLORS[-1][1]


def parse_torchview(g):
    """
    torchview's graph → {nodes, clusters, top, edges}:
        nodes    {id: {kind ("module", "function" or "tensor"), name, shape_in, shape_out, cluster}}
        clusters {id: {cls, name, parent, depth, items}}, one per submodule box
        top      top-level items in drawing order, ("node", id) or ("cluster", id)
        edges    [(tail, head, label)]
    """
    nodes, clusters, top, edges = {}, {}, [], []
    open_clusters = []
    for line in g.body:
        parent = open_clusters[-1] if open_clusters else None
        siblings = clusters[parent]["items"] if parent else top
        if "subgraph cluster_" in line:
            cid = re.search(r"cluster_(\d+)", line).group(1)
            clusters[cid] = {"cls": "", "name": None, "parent": parent, "depth": len(open_clusters), "items": []}
            siblings.append(("cluster", cid))
            open_clusters.append(cid)
        elif line.strip() == "}":
            if open_clusters:
                open_clusters.pop()
        elif node := NODE_LINE.match(line):
            nid, label, fill = node.groups()
            cells = [re.sub(r"\s+", " ", c).strip() for c in CELL.findall(label)]
            kind = NODE_KINDS.get(fill, "module")
            padded = cells + [""] * 5
            shape_in, shape_out = (padded[1], padded[1]) if kind == "tensor" else (padded[2], padded[4])
            nodes[nid] = {
                "kind": kind,
                "name": html.unescape(cells[0].split("<BR/>")[0]) if cells else nid,
                "shape_in": format_shape(shape_in),
                "shape_out": format_shape(shape_out),
                "cluster": parent,
            }
            siblings.append(("node", nid))
        elif edge := EDGE_LINE.match(line):
            edges.append(edge.groups())
        elif parent and not clusters[parent]["cls"]:
            label = re.search(r'label=("[^"]*"|\S+)', line)
            if label:
                clusters[parent]["cls"] = label.group(1).strip('"')
    return {"nodes": nodes, "clusters": clusters, "top": top, "edges": edges}


def format_shape(text):
    """'(1, 64, 128, 128)' → '64×128×128' (batch dim dropped), '2 x (1, 256, 64, 64)' → '2 × 256×64×64'."""
    text = html.unescape(text).strip().rstrip(",")
    for inside in re.findall(r"\(([^()]*)\)", text):
        dims = [d.strip() for d in inside.split(",") if d.strip()]
        if len(dims) > 1 and dims[0] == "1":
            dims = dims[1:]
        text = text.replace(f"({inside})", "×".join(dims) or "scalar", 1)
    return re.sub(r"(\d+) x ", r"\1 × ", text)


def name_clusters(tv, model, mapping):
    """Names each box after the submodule it draws ('layer1.0' rather than its class): the first submodule of the
    box's class, under the module of the enclosing named box, that contains every measured layer drawn inside."""
    named = dict(model.named_modules())
    measured = {str(n["dot_id"]): name for name, ns in mapping.items() for n in ns}
    clusters = tv["clusters"]

    contained = {}
    for cid in reversed(list(clusters)):
        contained[cid] = set()
        for kind, key in clusters[cid]["items"]:
            if kind == "cluster":
                contained[cid] |= contained[key]
            elif key in measured:
                contained[cid].add(measured[key])

    scope, used = {}, set()
    for cid, c in clusters.items():
        parent = c["parent"]
        if parent is None:
            scope[cid] = ""
        else:
            scope[cid] = clusters[parent]["name"] if clusters[parent]["name"] is not None else scope[parent]
        prefix = scope[cid] + "." if scope[cid] else ""
        candidates = sorted(
            (
                n
                for n in named
                if n
                and n.startswith(prefix)
                and type(named[n]).__name__ == c["cls"]
                and all(m == n or m.startswith(n + ".") for m in contained[cid])
            ),
            key=lambda n: n.count("."),
        )
        fresh = [n for n in candidates if n not in used]
        c["name"] = (fresh or candidates or [None])[0]
        used.add(c["name"])


def hide_operations(tv, kept=KEPT_OPERATIONS):
    """Removes the tensor operations not in kept (indexing, reshaping...) and links their predecessors to their
    successors."""
    hidden = {nid for nid, n in tv["nodes"].items() if n["kind"] == "function" and n["name"] not in kept}
    successors = defaultdict(list)
    for tail, head, _ in tv["edges"]:
        successors[tail].append(head)

    edges = [e for e in tv["edges"] if e[0] not in hidden and e[1] not in hidden]
    existing = {(t, h) for t, h, _ in edges}
    bridges = set()
    for tail, head, _ in tv["edges"]:
        if tail in hidden or head not in hidden:
            continue
        stack, seen = [head], set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for nxt in successors[node]:
                if nxt in hidden:
                    stack.append(nxt)
                elif (tail, nxt) not in existing:
                    bridges.add((tail, nxt))

    tv["edges"] = edges + [(t, h, None) for t, h in sorted(bridges, key=lambda e: (int(e[0]), int(e[1])))]
    for nid in hidden:
        del tv["nodes"][nid]
    tv["top"] = [i for i in tv["top"] if not (i[0] == "node" and i[1] in hidden)]
    for c in tv["clusters"].values():
        c["items"] = [i for i in c["items"] if not (i[0] == "node" and i[1] in hidden)]
    print(f"  {len(hidden)} operation nodes hidden")


def column_layout(tv, min_nodes=40):
    """
    Packs the top-level blocks of a large model (e.g. layer1..layer4), in order and never cut, into side-by-side
    columns, about as many as make the drawing square (a row is ~4.5 times shorter than a node is wide). A model
    wrapped in one container is unwrapped first. Returns {node id: column}, or None for a small model or one block.
    """
    inside = _nodes_inside(tv)
    items = list(tv["top"])
    total = sum(len(inside[i]) for i in items)
    if total < min_nodes:
        return None

    wrappers = []
    while big := [i for i in items if i[0] == "cluster" and len(inside[i]) >= 0.75 * total]:
        k = items.index(big[0])
        items[k : k + 1] = tv["clusters"][big[0][1]]["items"]
        wrappers.append(big[0][1])

    segments = []
    for item in items:
        if item[0] == "node" and segments and segments[-1][0] == "node":
            segments[-1][1].append(item)
        else:
            segments.append((item[0], [item]))
    if sum(kind == "cluster" for kind, _ in segments) < 2:
        return None

    nids = [[n for i in its for n in inside[i]] for _, its in segments]
    heights = [_height(tv, ids) for ids in nids]
    width = sum(map(len, nids)) / max(sum(heights), 1)
    target = max(round((sum(heights) / (4.5 * width)) ** 0.5), 1)

    low, high = max(heights), sum(heights)
    while low < high:
        mid = (low + high) // 2
        if _pack(heights, mid)[-1] < target:
            high = mid
        else:
            low = mid + 1
    segment_columns = _pack(heights, low)
    if segment_columns[-1] == 0:
        return None
    for cid in wrappers:
        tv["clusters"][cid]["unboxed"] = True
    return {nid: col for ids, col in zip(nids, segment_columns) for nid in ids}


def _nodes_inside(tv):
    """{item: ids of the nodes it draws, in drawing order}, item being ("node", id) or ("cluster", id)."""
    inside = {("node", nid): [nid] for nid in tv["nodes"]}
    for cid in reversed(list(tv["clusters"])):
        inside[("cluster", cid)] = [n for item in tv["clusters"][cid]["items"] for n in inside[item]]
    return inside


def _height(tv, nids):
    """Number of nodes on the longest path through these nodes: the rows they take in the drawing."""
    nids = set(nids)
    successors, indegree = defaultdict(list), dict.fromkeys(nids, 0)
    for tail, head, _ in tv["edges"]:
        if tail in nids and head in nids:
            successors[tail].append(head)
            indegree[head] += 1
    level = dict.fromkeys(nids, 1)
    queue = [n for n in nids if indegree[n] == 0]
    while queue:
        node = queue.pop()
        for nxt in successors[node]:
            level[nxt] = max(level[nxt], level[node] + 1)
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return max(level.values(), default=0)


def _pack(heights, capacity):
    """Column of each segment, filling columns of `capacity` rows in order."""
    columns, column, filled = [], 0, 0
    for size in heights:
        if filled and filled + size > capacity:
            column, filled = column + 1, 0
        filled += size
        columns.append(column)
    return columns


def annotate_layers(results, mapping, exclude, unit="neuron"):
    """Measured layers in forward order, as drawn: [{label, dot_id, color, lines, tooltip, pct, status}], status
    being "dead", "clean" or "excluded"."""
    layers = []
    for label, res in results.items():
        nodes = mapping.get(res["name"], [])
        if res["call"] >= len(nodes):
            print(f"  {label} not found in the mapping")
            continue
        if res["name"] in exclude:
            status, color, lines = "excluded", EXCLUDED_COLOR, ["not evaluated"]
        elif res["nb_dead"] == 0:
            status, color, lines = "clean", CLEAN_COLOR, [f"no dead {unit}"]
        else:
            status, color = "dead", dead_color(res["pct_dead"])
            lines = [f'{res["pct_dead"]:.1f}% dead {unit}s ({res["nb_dead"]:,}/{res["nb_total"]:,})']
            if res["nb_dead_channels"] is not None:
                lines.append(f'{res["nb_dead_channels"]}/{res["nb_channels"]} dead channels')
        layers.append(
            {
                "label": label,
                "dot_id": str(nodes[res["call"]]["dot_id"]),
                "color": color,
                "lines": lines,
                "tooltip": f"{label}\n" + "\n".join(lines),
                "pct": res["pct_dead"],
                "status": status,
            }
        )
    return layers


def summarize(results, exclude, channel_perc=None, weights=None):
    """Network-wide totals and color legend: {title, subtitle, stats: [(text, explanation)], legend: [(color,
    text)]}. weights: (nb_dead, nb_total) or None."""
    evaluated = [r for r in results.values() if r["name"] not in exclude]
    nb_dead = sum(r["nb_dead"] for r in evaluated)
    nb_total = sum(r["nb_total"] for r in evaluated)
    unit = "channel" if channel_perc is not None else "neuron"
    stats = [
        (
            f"{nb_dead:,}/{nb_total:,} ({100 * nb_dead / max(nb_total, 1):.1f}%)",
            f"dead {unit}s / {unit}s of the evaluated layers",
        )
    ]
    if weights is not None:
        stats.append(
            (
                f"dead weights {weights[0]:,}/{weights[1]:,} ({100 * weights[0] / max(weights[1], 1):.1f}%)",
                "parameters that no longer affect the output once the dead channels are "
                "zeroed (filters producing them, weights reading them...) / all parameters",
            )
        )
    stats.append(
        (
            f"{sum(r['nb_dead'] > 0 for r in evaluated)}/{len(evaluated)} layers affected",
            f"evaluated layers with at least one dead {unit}",
        )
    )
    bounds = [0] + [upper for upper, _ in DEAD_COLORS]
    legend = [(color, f"{lower}–{upper}%") for lower, (upper, color) in zip(bounds, DEAD_COLORS)]
    legend += [(CLEAN_COLOR, f"no dead {unit}"), (UNMEASURED_FILL, "not measured")]
    if len(evaluated) < len(results):
        legend.append((EXCLUDED_COLOR, "not evaluated"))
    return {
        "title": f"Dead {unit}s",
        "subtitle": (
            f"silent on ≥{100 * channel_perc:g}% of images"
            if channel_perc is not None
            else "never positive over the dataset"
        ),
        "stats": stats,
        "legend": legend,
    }


def node_labels(tv, layers):
    """{node id: {label, tooltip}}: measured layers filled with their dead-unit color, with their results; input
    and output tensors dark; operations grey; unmeasured layers white."""
    by_node = {layer["dot_id"]: layer for layer in layers}
    labels = {}
    for nid, node in tv["nodes"].items():
        kind, name, layer = node["kind"], node["name"], by_node.get(nid)
        if kind != "module" or node["shape_in"] == node["shape_out"]:
            shape = node["shape_out"]
        else:
            shape = f'{node["shape_in"]} → {node["shape_out"]}'
        path = _cluster_path(tv, node["cluster"])

        if layer is not None:
            ink = _ink_on(layer["color"])
            leaf = layer["label"]
            if path and leaf.startswith(path + "."):
                leaf = leaf[len(path) + 1 :]
            rows = (
                f'<TR><TD ALIGN="LEFT">{_font(name, ink, bold=True)}</TD>'
                f'<TD ALIGN="LEFT">{_font(leaf, ink, 9)}</TD>'
                f'<TD ALIGN="RIGHT">{_font(shape, ink, 9)}</TD></TR>'
                f'<TR><TD ALIGN="LEFT" COLSPAN="3">{"<BR/>".join(_font(t, ink) for t in layer["lines"])}</TD></TR>'
            )
            label = _box(rows, layer["color"], _darker(layer["color"]))
            tooltip = f"{layer['tooltip']}\n{name} · {shape}"
        elif kind == "tensor":
            title = "input" if name.startswith("input") else "output" if name.startswith("output") else name
            rows = (
                f'<TR><TD ALIGN="LEFT">{_font(title, "#ffffff", bold=True)}</TD>'
                f'<TD ALIGN="RIGHT">{_font(shape, "#ffffff", 9)}</TD></TR>'
            )
            label = _box(rows, TENSOR_FILL, TENSOR_FILL, padding=4)
            tooltip = f"{title} tensor · {shape}"
        else:
            if kind == "function":
                fill, border, what = OPERATION_FILL, _darker(OPERATION_FILL, 0.85), "operation"
            else:
                fill, border, what = UNMEASURED_FILL, UNMEASURED_BORDER, "not measured"
            rows = (
                f'<TR><TD ALIGN="LEFT">{_font(name, INK)}</TD>'
                f'<TD ALIGN="RIGHT">{_font(shape, INK_MUTED, 9)}</TD></TR>'
            )
            label = _box(rows, fill, border)
            where = f"{path} › " if path else ""
            tooltip = f"{where}{name} ({what})\n{shape}"
        labels[nid] = {"label": label, "tooltip": tooltip}
    return labels


def legend_label(summary):
    """Legend node of the static graph: totals and color scale."""
    bins = summary["legend"][: len(DEAD_COLORS)]
    others = summary["legend"][len(DEAD_COLORS) :]
    n = len(bins)
    rows = [
        f'<TR><TD ALIGN="LEFT" COLSPAN="{n}">{_font(summary["title"], INK, 12, bold=True)}</TD></TR>',
        f'<TR><TD ALIGN="LEFT" COLSPAN="{n}">{_font(summary["subtitle"], INK_MUTED)}</TD></TR>',
        *(f'<TR><TD ALIGN="LEFT" COLSPAN="{n}">{_font(text, INK)}</TD></TR>' for text, _ in summary["stats"]),
        "<TR>" + "".join(f'<TD BGCOLOR="{c}" HEIGHT="12" WIDTH="44"> </TD>' for c, _ in bins) + "</TR>",
        "<TR>" + "".join(f'<TD ALIGN="CENTER">{_font(t, INK_MUTED, 9)}</TD>' for _, t in bins) + "</TR>",
    ]
    for color, text in others:
        rows.append(
            f'<TR><TD BGCOLOR="{color}" BORDER="1" COLOR="{UNMEASURED_BORDER}" HEIGHT="12" WIDTH="44"> </TD>'
            f'<TD ALIGN="LEFT" COLSPAN="{n - 1}">{_font(text, INK_MUTED, 9)}</TD></TR>'
        )
    return (
        f'<<TABLE BORDER="1" COLOR="{UNMEASURED_BORDER}" BGCOLOR="white" STYLE="ROUNDED" '
        f'CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">{"".join(rows)}</TABLE>>'
    )


def build_graph(tv, labels, layers, columns=None, legend=None, dpi=None, uid="dn"):
    """
    The graphviz graph: nodes with their labels (node_labels), submodule boxes shaded by depth and named after
    their path, edges. With columns (column_layout), each column's blocks sit side by side and an edge between two
    columns becomes a pair of "next column" / "from" connectors. legend: a legend node (legend_label). Element ids
    are prefixed with uid.
    """
    g = graphviz.Digraph("model", encoding="utf-8")
    g.attr(
        rankdir="TB",
        ordering="in",
        nodesep="0.2",
        ranksep="0.22",
        bgcolor="white",
        pad="0.25",
        fontname=FONT,
        fontsize="10",
    )
    g.attr("node", shape="plaintext", margin="0", fontname=FONT, fontsize="10")
    g.attr(
        "edge",
        color=EDGE_COLOR,
        arrowsize="0.55",
        penwidth="0.9",
        fontname=FONT,
        fontsize="9",
        fontcolor=INK_MUTED,
    )
    if dpi is not None:
        g.attr(dpi=str(dpi))
    if legend is not None:
        g.node("legend", label=legend, id=f"{uid}-legend")

    nodes = {nid: {"id": f"{uid}-n{nid}", **labels[nid]} for nid in tv["nodes"]}
    boxes = {}
    for cid, c in tv["clusters"].items():
        title = (f"<B>{html.escape(c['name'])}</B>  " if c["name"] else "") + _font(c["cls"], INK_MUTED)
        boxes[cid] = {
            "label": f"<{title}>",
            "labeljust": "l",
            "style": "rounded,filled",
            "fillcolor": CLUSTER_FILLS[min(c["depth"], len(CLUSTER_FILLS) - 1)],
            "color": CLUSTER_BORDER,
            "penwidth": "1",
            "fontname": FONT,
            "fontsize": "10",
            "fontcolor": INK,
            "margin": "10",
            "id": f"{uid}-c{cid}",
            "tooltip": f"{c['name'] or ''} ({c['cls']})".strip(),
        }
    _emit(g, tv["top"], tv["clusters"], nodes, boxes, _nodes_inside(tv))

    jumps = defaultdict(list)
    for tail, head, label in tv["edges"]:
        if columns and columns.get(tail) != columns.get(head):
            jumps[(tail, columns.get(head))].append(head)
        else:
            g.edge(tail, head, **({"label": label} if label else {}))

    measured = {layer["dot_id"]: layer["label"] for layer in layers}
    for k, ((tail, _), heads) in enumerate(jumps.items()):
        tail_node, head_node = tv["nodes"][tail], tv["nodes"][heads[0]]
        if tail in measured:
            source = measured[tail]
        else:
            source = f"{_cluster_path(tv, tail_node['cluster'])} › {tail_node['name']}".lstrip(" ›")
        target = _cluster_path(tv, head_node["cluster"]) or head_node["name"]
        for end, text, tip in (
            ("out", f"next column → {target}", f"continues in the next column, at {target}"),
            ("in", f"from {source}", f"input coming from {source}, previous column"),
        ):
            g.node(
                f"jump{k}{end}",
                id=f"{uid}-j{k}-{end}",
                tooltip=f"{tip}\n(click to jump there)",
                label=(
                    f'<<TABLE BORDER="1" COLOR="{EDGE_COLOR}" STYLE="ROUNDED,DASHED" '
                    f'CELLBORDER="0" CELLPADDING="3"><TR><TD>{_font(text, INK_MUTED, 9)}</TD></TR></TABLE>>'
                ),
            )
        g.edge(tail, f"jump{k}out", style="dashed")
        for head in heads:
            g.edge(f"jump{k}in", head, style="dashed")

    if columns:
        nb_columns = max(columns.values()) + 1
        fed_inside = {h for t, h, _ in tv["edges"] if columns.get(t) == columns.get(h)}
        with g.subgraph() as top_row:
            top_row.attr(rank="same")
            for c in range(nb_columns):
                top_row.node(f"column{c}", label="", shape="point", width="0", height="0", style="invis")
        for c in range(nb_columns - 1):
            g.edge(f"column{c}", f"column{c + 1}", style="invis")
        for nid, c in columns.items():
            if nid not in fed_inside:
                g.edge(f"column{c}", nid, style="invis")
        for k, (_, c) in enumerate(jumps):
            g.edge(f"column{c}", f"jump{k}in", style="invis")
    return g


def _emit(container, items, clusters, nodes, boxes, inside):
    """Adds items to container: nodes, and non-empty boxes as subgraphs of their own items (an unboxed one: just its
    items)."""
    for kind, key in items:
        if kind == "node":
            container.node(key, **nodes[key])
        elif not inside[(kind, key)]:
            continue
        elif clusters[key].get("unboxed"):
            _emit(container, clusters[key]["items"], clusters, nodes, boxes, inside)
        else:
            with container.subgraph(name=f"cluster_{key}") as sg:
                sg.attr(**boxes[key])
                _emit(sg, clusters[key]["items"], clusters, nodes, boxes, inside)


def _cluster_path(tv, cid):
    """Module path of the innermost named box around a node ('' if none)."""
    while cid is not None:
        if tv["clusters"][cid]["name"]:
            return tv["clusters"][cid]["name"]
        cid = tv["clusters"][cid]["parent"]
    return ""


def _font(text, color=None, size=None, bold=False):
    """Escaped label text, followed by non-breaking spaces: browsers draw Arial wider than graphviz measures it."""
    out = html.escape(text, quote=False) + "&#160;" * (1 + len(text) // 14)
    if bold:
        out = f"<B>{out}</B>"
    attrs = (f' COLOR="{color}"' if color else "") + (f' POINT-SIZE="{size}"' if size else "")
    return f"<FONT{attrs}>{out}</FONT>" if attrs else out


def _box(rows, fill, border, padding=3):
    return (
        f'<<TABLE BORDER="1" COLOR="{border}" BGCOLOR="{fill}" STYLE="ROUNDED" '
        f'CELLBORDER="0" CELLSPACING="0" CELLPADDING="{padding}">{rows}</TABLE>>'
    )


def _ink_on(fill):
    """Black or white text, whichever contrasts more with the fill (WCAG ratio)."""
    rgb = [int(fill[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return "#ffffff" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else INK


def _darker(color, factor=0.72):
    return "#" + "".join(f"{int(int(color[i : i + 2], 16) * factor):02x}" for i in (1, 3, 5))
