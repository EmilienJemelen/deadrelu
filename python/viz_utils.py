"""
Shared utilities for visualizing PyTorch model architectures with torchview,
annotated with dead ReLU neurons (neurons whose activation never leaves zero
across an entire dataset).

Used by both case-study notebooks (SmallCNN and GMIC) so the logic only
lives in one place.
"""

import os
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchview import draw_graph

DEAD_COLORS = [  # (upper bound of the dead-neuron rate in %, fill color)
    (10, "#fee5d9"),
    (25, "#fcbba1"),
    (50, "#fc9272"),
    (75, "#fb6a4a"),
    (100, "#ef3b2c"),
]
CLEAN_COLOR = "#c1ffc1"  # = darkseagreen1, torchview's default module color
EXCLUDED_COLOR = "#e0e0e0"
KEPT_OPERATIONS = {"relu", "sigmoid", "tanh", "softmax", "add", "add_", "cat"}
FONT = "Arial"


def dead_color(pct):
    """Fill color of a layer, binned on its percentage of dead neurons."""
    for upper, color in DEAD_COLORS:
        if pct <= upper:
            return color
    return DEAD_COLORS[-1][1]


def collect_from_body(g, class_names=("Conv2d", "Linear")):
    """Extracts all target-layer blocks directly from the DOT,
    in the order of their identifier"""
    nodes = []
    pattern_id = re.compile(r"^\s*(\d+)\s*\[label=<")
    pattern_class = re.compile(r'ROWSPAN="2">(\w+)<BR')

    for i, block in enumerate(g.body):
        m_id = pattern_id.match(block)
        if not m_id:
            continue
        m_class = pattern_class.search(block)
        if m_class and m_class.group(1) in class_names:
            nodes.append(
                {
                    "dot_id": int(m_id.group(1)),
                    "class": m_class.group(1),
                    "idx_body": i,
                }
            )

    nodes.sort(key=lambda n: n["dot_id"])
    return nodes


def build_correspondence(model, input_size, target_layers):
    # Checking the actual order of forward calls
    call_order = []

    def order_hook(name):
        def h(module, input, output):
            call_order.append(name)

        return h

    handles = [
        m.register_forward_hook(order_hook(n))
        for n, m in model.named_modules()
        if isinstance(m, target_layers)
    ]

    # draw_graph moves the model to CPU: it is put back on its device afterwards
    model_device = next(model.parameters()).device
    model_graph = draw_graph(
        model,
        input_size=input_size,
        device="cpu",
        expand_nested=True,
        depth=10,
        graph_name="model",
    )
    model.to(model_device)

    for h in handles:
        h.remove()

    # Collect the targeted ModuleNodes, sorted by node_id = creation order
    class_names = tuple(t.__name__ for t in target_layers)
    ordered_nodes = collect_from_body(model_graph.visual_graph, class_names)

    # Error if the two lists are not the same length
    if len(ordered_nodes) != len(call_order):
        print(
            f" {len(call_order)} actual calls vs {len(ordered_nodes)} "
            f"torchview nodes: check depth/expand_nested before continuing"
        )

    # One-to-one correspondence by position, with class check
    named = dict(model.named_modules())
    mapping = defaultdict(list)
    for call_name, tv_node in zip(call_order, ordered_nodes):
        actual_class = type(named[call_name]).__name__
        if tv_node["class"] != actual_class:
            print(
                f" misalignment: expected {actual_class} ({call_name}), "
                f"found {tv_node['class']} (dot_id={tv_node['dot_id']})"
            )
        mapping[call_name].append(tv_node)

    return model_graph, mapping


def measure_dead_neurons(model, data, target_layers, device=None):
    """
    Passes the whole dataloader through the model and returns, for every call
    of every target layer, the number of neurons that never output a positive
    value. For convolutional outputs (C, H, W), a neuron is one position of one
    channel; channels dead at every position are counted as well, since a
    channel is the unit that can actually be pruned. A layer called several
    times in one forward pass (e.g. a shared nn.ReLU) gets one entry per call,
    labelled 'name#k'.
    """
    if device is None:
        device = next(model.parameters()).device

    alive = {}
    call_count = defaultdict(int)

    def make_hook(name):
        def hook(module, input, output):
            key = (name, call_count[name])
            call_count[name] += 1
            fired = (output.detach() > 0).any(dim=0).cpu()
            alive[key] = alive[key] | fired if key in alive else fired

        return hook

    hooks = [model.register_forward_pre_hook(lambda module, input: call_count.clear())]
    for name, module in model.named_modules():
        if isinstance(module, target_layers):
            hooks.append(module.register_forward_hook(make_hook(name)))
            print(f"  Hook placed on: {name} ({module.__class__.__name__})")

    model.to(device)
    model.eval()
    print("\nPassing the dataloader to measure activations...")
    with torch.no_grad():
        for images, _ in data:
            model(images.to(device))

    for h in hooks:
        h.remove()

    nb_calls = Counter(name for name, _ in alive)
    results = {}
    print("\nResults:")
    for (name, k), fired in alive.items():
        label = name if nb_calls[name] == 1 else f"{name}#{k + 1}"
        nb_total = fired.numel()
        nb_dead = nb_total - int(fired.sum().item())
        pct = 100 * nb_dead / nb_total
        nb_dead_channels = None
        if fired.dim() == 3:
            nb_dead_channels = int((~fired.flatten(1).any(dim=1)).sum().item())
        results[label] = {
            "name": name,
            "call": k,
            "nb_total": nb_total,
            "nb_dead": nb_dead,
            "pct_dead": pct,
            "nb_channels": fired.shape[0],
            "nb_dead_channels": nb_dead_channels,
        }
        status = f" {nb_dead} dead ({pct:.1f}%)" if nb_dead > 0 else " none dead"
        if nb_dead_channels is not None:
            status += f", {nb_dead_channels}/{fired.shape[0]} dead channels"
        print(f"  {label} → {status}")

    return results


def annotate_layers(g, results, mapping, exclude):
    """Adds a dead-neuron row to every measured layer, colors the node by its
    dead-neuron rate, and gives it an SVG id and a hover tooltip."""
    for label, res in results.items():
        nodes = mapping.get(res["name"], [])
        if res["call"] >= len(nodes):
            print(f"  {label} not found in the mapping")
            continue
        idx_body = nodes[res["call"]]["idx_body"]

        texts = []
        if res["name"] in exclude:
            texts.append("not evaluated")
            color = EXCLUDED_COLOR
        elif res["nb_dead"] == 0:
            texts.append("no dead neuron")
            color = CLEAN_COLOR
        else:
            texts.append(
                f'{res["pct_dead"]:.1f}% dead ({res["nb_dead"]:,}/{res["nb_total"]:,})'
            )
            if res["nb_dead_channels"] is not None:
                texts.append(
                    f'{res["nb_dead_channels"]}/{res["nb_channels"]} dead channels'
                )
            color = dead_color(res["pct_dead"])

        row = (
            f'<TR><TD COLSPAN="5" BGCOLOR="{color}">{"<BR/>".join(texts)}</TD></TR>'
            f"\n                    </TABLE>"
        )
        tooltip = f'{label}: {", ".join(texts)}'
        line = g.body[idx_body].replace("</TABLE>", row, 1)
        line = re.sub(
            r"fillcolor=(darkseagreen1|aliceblue)", f'fillcolor="{color}"', line
        )
        line = re.sub(r"\](\s*)$", f' id="{label}" tooltip="{tooltip}"]\\1', line)
        g.body[idx_body] = line


def add_legend(g, results, exclude):
    """Adds a legend node: color scale and network-wide totals."""
    evaluated = [r for r in results.values() if r["name"] not in exclude]
    nb_dead = sum(r["nb_dead"] for r in evaluated)
    nb_total = sum(r["nb_total"] for r in evaluated)
    nb_affected = sum(r["nb_dead"] > 0 for r in evaluated)

    rows = [
        f'<TR><TD COLSPAN="2"><B>Dead neurons</B><BR/>'
        f"{nb_dead:,}/{nb_total:,} ({100 * nb_dead / max(nb_total, 1):.1f}%)<BR/>"
        f"{nb_affected}/{len(evaluated)} layers affected</TD></TR>"
    ]
    lower = 0
    for upper, color in DEAD_COLORS:
        rows.append(
            f'<TR><TD BGCOLOR="{color}" WIDTH="24"> </TD>'
            f'<TD ALIGN="LEFT">{lower}-{upper}% dead</TD></TR>'
        )
        lower = upper
    rows.append(
        f'<TR><TD BGCOLOR="{CLEAN_COLOR}"> </TD>'
        f'<TD ALIGN="LEFT">no dead neuron</TD></TR>'
    )
    if any(r["name"] in exclude for r in results.values()):
        rows.append(
            f'<TR><TD BGCOLOR="{EXCLUDED_COLOR}"> </TD>'
            f'<TD ALIGN="LEFT">not evaluated</TD></TR>'
        )

    table = (
        '<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">'
        + "".join(rows)
        + "</TABLE>>"
    )
    g.node("legend", label=table, shape="plaintext", fillcolor="white")


def rename_clusters(g, mapping):
    """Replaces the generic label (e.g. 'Sequential') of the dashed boxes
    with the actual path of the submodule they contain."""
    idx_to_name = {}
    for name, nodes in mapping.items():
        for n in nodes:
            idx_to_name[n["idx_body"]] = name

    # Locating the "subgraph { ... }" blocks using a stack
    stack = []
    clusters = []
    for i, line in enumerate(g.body):
        if "subgraph cluster_" in line:
            stack.append(i)
        if line.strip() == "}":
            if stack:
                start = stack.pop()
                clusters.append((start, i))

    for start, end in clusters:
        label_idx = next(
            (i for i in range(start, end + 1) if "label=" in g.body[i]), None
        )
        if label_idx is None:
            continue

        contained_names = [
            idx_to_name[i] for i in range(start, end + 1) if i in idx_to_name
        ]
        if not contained_names:
            continue

        # Common prefix among all names contained in this dashed box
        segments = [n.split(".") for n in contained_names]
        prefix = []
        for tokens in zip(*segments):
            if len(set(tokens)) == 1:
                prefix.append(tokens[0])
            else:
                break
        path = ".".join(prefix) if prefix else contained_names[0]

        g.body[label_idx] = re.sub(r"label=\S+", f'label="{path}"', g.body[label_idx])


def hide_operations(g, kept=KEPT_OPERATIONS):
    """Removes the tensor operations (torchview's blue nodes) that are not in
    `kept` (indexing, reshaping, comparisons...) and reconnects their
    predecessors to their successors. Lines are blanked, not deleted, so the
    idx_body positions stay valid."""
    hidden = set()
    for i, line in enumerate(g.body):
        m_id = re.match(r"^\s*(\d+)\s*\[label=<", line)
        m_name = re.search(r'ROWSPAN="2">(\w+)<BR', line)
        if (
            m_id
            and m_name
            and "fillcolor=aliceblue" in line
            and m_name.group(1) not in kept
        ):
            hidden.add(m_id.group(1))
            g.body[i] = ""

    successors = defaultdict(list)
    kept_edges = set()
    entering_hidden = []
    for i, line in enumerate(g.body):
        m = re.match(r"^\s*(\d+)\s*->\s*(\d+)", line)
        if not m:
            continue
        tail, head = m.groups()
        successors[tail].append(head)
        if tail in hidden or head in hidden:
            g.body[i] = ""
            if tail not in hidden:
                entering_hidden.append((tail, head))
        else:
            kept_edges.add((tail, head))

    new_edges = set()
    for tail, head in entering_hidden:
        stack, seen = [head], set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for nxt in successors[node]:
                if nxt in hidden:
                    stack.append(nxt)
                elif (tail, nxt) not in kept_edges:
                    new_edges.add((tail, nxt))

    for tail, head in sorted(new_edges, key=lambda e: (int(e[0]), int(e[1]))):
        g.edge(tail, head)
    print(f"  {len(hidden)} operation nodes hidden")


def style_graph(g, dpi=None, compact=False):
    """Font, spacing and resolution of the rendered graph."""
    for attrs in (g.graph_attr, g.node_attr, g.edge_attr):
        attrs["fontname"] = FONT
    if compact:
        g.body[:] = [re.sub(r"<BR/>depth:\d+", "", line) for line in g.body]
        g.graph_attr.update(ranksep="0.2", nodesep="0.15")
    if dpi is not None:
        g.graph_attr["dpi"] = str(dpi)


def plot_dead_profile(results, exclude_from_dead_check=None):
    """
    Bar chart of the dead-neuron rate of every evaluated layer, in forward
    order, with the top-level submodules delimited: the network-wide overview
    that the graph alone does not give for large models.
    """
    exclude = set(exclude_from_dead_check or [])
    labels = [label for label, r in results.items() if r["name"] not in exclude]
    pcts = [results[label]["pct_dead"] for label in labels]
    colors = [dead_color(p) if p > 0 else CLEAN_COLOR for p in pcts]
    groups = [label.split(".")[0] for label in labels]

    fig, ax = plt.subplots(figsize=(max(6, 0.22 * len(labels)), 4))
    ax.bar(range(len(labels)), pcts, color=colors, edgecolor="grey", linewidth=0.5)

    if len(set(groups)) < len(groups):
        starts = [i for i in range(len(groups)) if i == 0 or groups[i] != groups[i - 1]]
        for start, end in zip(starts, starts[1:] + [len(groups)]):
            if start > 0:
                ax.axvline(start - 0.5, color="black", linestyle=":", linewidth=0.8)
            ax.text(
                (start + end - 1) / 2,
                105,
                groups[start],
                ha="center",
                va="center",
                fontsize=8,
            )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Dead neurons (%)")
    fig.tight_layout()
    plt.close(fig)
    return fig


def visualization(
    model,
    data,
    with_activation=False,
    device=None,
    dpi=None,
    exclude_from_dead_check=None,
    target_layers=(nn.Conv2d, nn.Linear),
    compact=False,
    save_path=None,
    return_results=False,
    channel_perc=1,
):
    """
    Visualizes the architecture of a PyTorch model with torchview.
    The resulting graph is displayed directly in the notebook cell.

    Arguments:
        model                    : any PyTorch model (nn.Module)
        data                     : a DataLoader (e.g. val_loader)
        with_activation          : False → normal torchview
                                    True  → torchview annotated with dead neurons,
                                    colored by dead-neuron rate, with a legend
        device                   : torch device used to run the model when measuring
                                    activations (defaults to the model's device)
        dpi                      : if set, overrides the graph's rendering resolution
                                    (e.g. dpi=300)
        exclude_from_dead_check  : layer names (as in model.named_modules()) to skip
                                    when coloring dead neurons — still measured and
                                    printed, but shown in grey as "not evaluated". Use
                                    this for layers where "dead" isn't meaningful
                                    (e.g. layers followed by a sigmoid instead of a ReLU).
        target_layers            : layer types whose outputs are measured. The default
                                    (Conv2d, Linear) is only valid when each of them is
                                    directly followed by a ReLU; use (nn.ReLU,) for
                                    models with BatchNorm between conv and ReLU.
        compact                  : True → hides tensor operations other than
                                    activations, additions and concatenations, and
                                    the depth labels (recommended for large models)
        save_path                : if set, also writes the graph to this file; the
                                    format follows the extension (.svg, .pdf, .png)
        return_results           : True → returns (graph, results) instead of graph,
                                    e.g. to call plot_dead_profile(results)
        channel_perc             : fraction of the DataLoader's images, in (0, 1], on
                                    which a channel must be silent (zero at every
                                    position) to be considered "dead". The colors, the
                                    annotations and the legend then count dead
                                    channels at this threshold (1.0 = silent on every
                                    image; a Linear unit counts as a channel).
                                    None → strict neuron-level display (a position of a
                                    channel is dead if it is never positive).
                                    Default is 0.5 (50%).

    Returns:
        the torchview graph (graphviz object), displayed inline by Jupyter.
        When channel_perc is set, each entry of results (return_results=True) also
        holds nb_images, silent_images (per channel, the number of images on which
        it is silent) and nb_dead_channels_perc. plot_dead_profile(results) still
        plots the strict neuron-level rates.
    """
    exclude_from_dead_check = set(exclude_from_dead_check or [])
    if channel_perc is not None and not 0 < channel_perc <= 1:
        raise ValueError(f"channel_perc must be in (0, 1], got {channel_perc}")

    # Input size inferred from the dataloader
    images, _ = next(iter(data))
    input_size = (1,) + tuple(images.shape[1:])
    print(f"input_size automatically detected: {input_size}")

    # Steps 1-3: propagation through the network, hooks, screening for dead neurons.
    # With channel_perc, extra hooks count during the same pass, per call of each
    # target layer, the images on which each channel is silent.
    results = {}
    if with_activation:
        silent, nb_images, calls = {}, Counter(), defaultdict(int)

        def count_silent(name):
            def hook(module, input, output):
                key = (name, calls[name])
                calls[name] += 1
                fired = output.detach() > 0
                if fired.dim() > 2:
                    fired = fired.flatten(2).any(dim=2)
                s = (~fired).sum(dim=0).cpu()
                silent[key] = silent[key] + s if key in silent else s
                nb_images[key] += output.shape[0]

            return hook

        handles = []
        if channel_perc is not None:
            handles.append(
                model.register_forward_pre_hook(lambda module, input: calls.clear())
            )
            handles += [
                m.register_forward_hook(count_silent(n))
                for n, m in model.named_modules()
                if isinstance(m, target_layers)
            ]
        try:
            results = measure_dead_neurons(model, data, target_layers, device)
        finally:
            for h in handles:
                h.remove()

    # Displayed counts: with channel_perc, the dead units of a layer are its
    # channels silent on at least channel_perc of the images
    shown = results
    if with_activation and channel_perc is not None:
        shown = {}
        for label, res in results.items():
            key = (res["name"], res["call"])
            n_dead = int((silent[key].double() / nb_images[key] >= channel_perc).sum())
            res.update(
                nb_images=nb_images[key],
                silent_images=silent[key].tolist(),
                nb_dead_channels_perc=n_dead,
            )
            shown[label] = {
                **res,
                "nb_dead": n_dead,
                "nb_total": silent[key].numel(),
                "pct_dead": 100 * n_dead / silent[key].numel(),
                "nb_dead_channels": None,
            }
        evaluated = [
            r for r in shown.values() if r["name"] not in exclude_from_dead_check
        ]
        print(
            f"\nChannels silent on ≥{100 * channel_perc:g}% of the images: "
            f"{sum(r['nb_dead'] for r in evaluated):,}/"
            f"{sum(r['nb_total'] for r in evaluated):,}"
        )

    # Step 4: mapping onto the architecture graph
    model_graph, mapping = build_correspondence(model, input_size, target_layers)
    g = model_graph.visual_graph

    if with_activation:
        annotate_layers(g, shown, mapping, exclude_from_dead_check)
        add_legend(g, shown, exclude_from_dead_check)
        if channel_perc is not None:
            # The annotation and legend texts speak of neurons: relabel as channels
            header = (
                f"<B>Dead channels</B><BR/>"
                f"silent on ≥{100 * channel_perc:g}% of images"
            )
            g.body[:] = [
                line.replace("% dead (", "% dead channels (")
                .replace("no dead neuron", "no dead channel")
                .replace("<B>Dead neurons</B>", header)
                for line in g.body
            ]
    rename_clusters(g, mapping)
    if compact:
        hide_operations(g)
    style_graph(g, dpi, compact)

    if save_path is not None:
        with open(save_path, "wb") as f:
            f.write(g.pipe(format=os.path.splitext(save_path)[1][1:]))
        print(f"\nGraph saved to {save_path}")

    return (g, results) if return_results else g
