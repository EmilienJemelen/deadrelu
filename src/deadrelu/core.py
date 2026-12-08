"""Dead ReLU neurons of any PyTorch model over a DataLoader, drawn on its architecture graph."""

import os
import re
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torchview import draw_graph

from .drawing import (
    annotate_layers,
    build_graph,
    column_layout,
    hide_operations,
    legend_label,
    name_clusters,
    node_labels,
    parse_torchview,
    summarize,
)
from .viewer import UID_PLACEHOLDER, GraphView, interactive_html

RELU_MODULES = (nn.ReLU, nn.ReLU6)
RELU_FUNCTIONS = {F.relu, F.relu_, F.relu6, torch.relu, torch.relu_, torch.Tensor.relu, torch.Tensor.relu_}


def visualization(
    model,
    data,
    with_activation=True,
    device=None,
    dpi=None,
    exclude_from_dead_check=None,
    target_layers=None,
    compact=False,
    save_path=None,
    return_results=False,
    channel_perc=1,
    interactive=True,
    wrap=True,
    height=600,
):
    """
    Draws the architecture of model (torchview) and the dead units of its ReLUs over the DataLoader data (batches of
    (inputs, labels)).

        with_activation         : False: only the architecture, no measurement
        device                  : device of the measurement (default: the model's)
        dpi                     : resolution of the static graph
        exclude_from_dead_check : names of layers measured but not evaluated (e.g. the logits), drawn grey
        target_layers           : None: the ReLUs of the model, found by find_relu_sites; else the types of the
                                  measured layers, each a ReLU or directly followed by one
        compact                 : hides tensor operations other than activations, additions, concatenations
        save_path               : also writes the graph there (.html: interactive view; .svg, .pdf, .png: static)
        return_results          : also returns the per-layer results
        channel_perc            : a channel is dead if silent (never positive) on at least this fraction of the
                                  images; None: neuron level (each output position), dead if never positive
        interactive             : the interactive view (pan, zoom, search, dead-rate strip), else the static graph
        wrap                    : draws a large model as side-by-side columns
        height                  : height of the interactive view, in pixels

    Returns the view (its .graph is the static graphviz graph), and the results if return_results.
    """
    exclude = set(exclude_from_dead_check or [])
    if channel_perc is not None and not 0 < channel_perc <= 1:
        raise ValueError(f"channel_perc must be in (0, 1], got {channel_perc}")
    images, _ = next(iter(data))
    input_size = (1,) + tuple(images.shape[1:])
    print(f"input_size automatically detected: {input_size}")
    if target_layers is None:
        targets = find_relu_sites(model, images)
    else:
        targets = {m: n for n, m in model.named_modules() if isinstance(m, target_layers)}

    results, shown = {}, {}
    if with_activation:
        results, silent, nb_images = measure_dead_neurons(model, data, targets, device)
        shown = results
        if channel_perc is not None:
            shown = dead_channels(results, silent, nb_images, channel_perc, exclude)

    model_graph, mapping = build_correspondence(model, input_size, targets)

    tv = parse_torchview(model_graph.visual_graph)
    name_clusters(tv, model, mapping)
    if compact:
        hide_operations(tv)
    layers, summary, legend = [], None, None
    if with_activation:
        unit = "channel" if channel_perc is not None else "neuron"
        layers = annotate_layers(shown, mapping, exclude, unit)
        summary = summarize(shown, exclude, channel_perc)
        legend = legend_label(summary)
    columns = column_layout(tv) if wrap else None
    labels = node_labels(tv, layers)
    g = build_graph(tv, labels, layers, columns, legend, dpi)

    extension = os.path.splitext(save_path)[1][1:].lower() if save_path else None
    view = None
    if interactive or extension in ("html", "htm"):
        svg = build_graph(tv, labels, layers, columns, uid=UID_PLACEHOLDER).pipe(format="svg", encoding="utf-8")
        clusters = [(c["name"], cid) for cid, c in tv["clusters"].items() if c["name"] and not c.get("unboxed")]
        view = GraphView(g, interactive_html(svg, layers, clusters, summary, height), len(layers))

    if save_path is not None:
        if extension in ("html", "htm"):
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(view.to_html(standalone=True))
        else:
            with open(save_path, "wb") as f:
                f.write(g.pipe(format=extension))
        print(f"\nGraph saved to {save_path}")

    out = view if interactive else g
    return (out, results) if return_results else out


def find_relu_sites(model, example):
    """
    The modules at whose output the ReLUs of model can be read, from one forward pass of the first input of the batch
    example: its ReLU modules (nn.ReLU, nn.ReLU6), and the layers (leaf modules) whose output goes straight into a
    functional ReLU (F.relu, F.relu6, torch.relu, Tensor.relu, in place or not) on every call. A layer output is a
    ReLU input only if it is the same tensor, unchanged since (version counter): `x = bn(x); x += y; F.relu(x)` does
    not read bn. Prints the ReLU calls that cannot be read at a layer output. Returns {module: name}, in model order.
    """
    names = {m: n for n, m in model.named_modules()}
    leaves = {m for m in names if not any(m.children())}
    produced, calls, fed, unread = {}, Counter(), defaultdict(set), set()
    depth_in_relu_module = 0

    def enter(module, input):
        nonlocal depth_in_relu_module
        depth_in_relu_module += isinstance(module, RELU_MODULES)

    def leave(module, input, output):
        nonlocal depth_in_relu_module
        depth_in_relu_module -= isinstance(module, RELU_MODULES)
        if module in leaves and isinstance(output, torch.Tensor):
            # the tensor itself is kept, so that its id is not reused by another tensor
            produced[id(output)] = (module, calls[module], output._version, output)
        calls[module] += 1

    class WatchRelu(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            # the F.relu inside an nn.ReLU module is read at the module's output
            if func in RELU_FUNCTIONS and depth_in_relu_module == 0:
                x = args[0] if args else kwargs.get("input")
                module, call, version, tensor = produced.get(id(x), (None, None, None, None))
                if tensor is x and version == x._version:
                    fed[module].add(call)
                else:
                    unread.add(id(x))
            return func(*args, **kwargs)

    handles = []
    for m in names:
        handles.append(m.register_forward_pre_hook(enter))
        handles.append(m.register_forward_hook(leave))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), WatchRelu():
            model(example[:1].to(next(model.parameters()).device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    sites = {m for m in names if isinstance(m, RELU_MODULES)}
    for module, fed_calls in fed.items():
        if len(fed_calls) == calls[module]:
            sites.add(module)
        else:
            print(f"  {names[module]}: only {len(fed_calls)} of its {calls[module]} calls go into a ReLU: not measured")
    if unread:
        print(f"  {len(unread)} functional ReLU call(s) fed by a tensor operation, not a layer: not measured")
    sites = {m: n for m, n in names.items() if m in sites}
    layers = [n for m, n in sites.items() if not isinstance(m, RELU_MODULES)]
    print(
        f"ReLUs found: {len(sites) - len(layers)} ReLU module(s), {len(layers)} layer(s) going into a functional ReLU"
        + (f": {', '.join(layers)}" if layers else "")
    )
    return sites


def measure_dead_neurons(model, data, targets, device=None):
    """
    Runs every batch of data through model with a hook on every call of the modules of targets ({module: name}).
    Returns:
        results    {label: {name, call, nb_total, nb_dead, pct_dead, nb_channels, nb_dead_channels}}: the neurons
                   (output positions) never positive, and for (C, H, W) outputs the channels never positive;
                   label is the layer name, 'name#k' for the k-th call of a layer called several times
        silent     {(name, call): per channel, the number of images on which it is never positive}
        nb_images  {(name, call): number of images}
    """
    if device is None:
        device = next(model.parameters()).device
    fired, silent, nb_images, calls = {}, {}, Counter(), Counter()

    def record(module, input, output):
        key = (targets[module], calls[targets[module]])
        calls[targets[module]] += 1
        positive = output.detach() > 0
        any_image = positive.any(dim=0).cpu()
        fired[key] = fired[key] | any_image if key in fired else any_image
        per_image = positive.flatten(2).any(dim=2) if positive.dim() > 2 else positive
        silent[key] = silent.get(key, 0) + (~per_image).sum(dim=0).cpu()
        nb_images[key] += output.shape[0]

    handles = [model.register_forward_pre_hook(lambda module, input: calls.clear())]
    for module, name in targets.items():
        handles.append(module.register_forward_hook(record))
        print(f"  Hook placed on: {name} ({module.__class__.__name__})")

    was_training = model.training
    model.to(device)
    model.eval()
    print("\nPassing the dataloader to measure activations...")
    try:
        with torch.no_grad():
            for images, _ in data:
                model(images.to(device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    nb_calls = Counter(name for name, _ in fired)
    results = {}
    print("\nResults:")
    for (name, k), alive in fired.items():
        label = name if nb_calls[name] == 1 else f"{name}#{k + 1}"
        nb_total = alive.numel()
        nb_dead = nb_total - int(alive.sum().item())
        pct = 100 * nb_dead / nb_total
        nb_dead_channels = None
        if alive.dim() == 3:
            nb_dead_channels = int((~alive.flatten(1).any(dim=1)).sum().item())
        results[label] = {
            "name": name,
            "call": k,
            "nb_total": nb_total,
            "nb_dead": nb_dead,
            "pct_dead": pct,
            "nb_channels": alive.shape[0],
            "nb_dead_channels": nb_dead_channels,
        }
        status = f" {nb_dead} dead ({pct:.1f}%)" if nb_dead > 0 else " none dead"
        if nb_dead_channels is not None:
            status += f", {nb_dead_channels}/{alive.shape[0]} dead channels"
        print(f"  {label} -> {status}")
    return results, silent, nb_images


def dead_channels(results, silent, nb_images, channel_perc, exclude):
    """
    A channel is dead if silent on at least channel_perc of the images. Adds nb_images, silent_images and
    nb_dead_channels_perc to each entry of results. Returns the results counted in dead channels.
    """
    shown = {}
    for label, res in results.items():
        key = (res["name"], res["call"])
        is_dead = silent[key].double() / nb_images[key] >= channel_perc
        nb_dead = int(is_dead.sum())
        res.update(nb_images=nb_images[key], silent_images=silent[key].tolist(), nb_dead_channels_perc=nb_dead)
        shown[label] = {
            **res,
            "nb_dead": nb_dead,
            "nb_total": silent[key].numel(),
            "pct_dead": 100 * nb_dead / silent[key].numel(),
            "nb_dead_channels": None,
        }
    evaluated = [r for r in shown.values() if r["name"] not in exclude]
    print(
        f"\nChannels silent on >={100 * channel_perc:g}% of the images: "
        f"{sum(r['nb_dead'] for r in evaluated):,}/{sum(r['nb_total'] for r in evaluated):,}"
    )
    return shown


def build_correspondence(model, input_size, targets):
    """Draws model with torchview and matches, in forward order, each call of a module of targets ({module: name})
    with its torchview node. Returns (torchview graph, {layer name: [node per call]})."""
    # every module of the classes of targets is matched, since torchview's nodes are found by class: targets may be
    # only some of them (fc1 but not fc2)
    classes = {type(m) for m in targets}
    same_class = {m: n for n, m in model.named_modules() if type(m) in classes}
    call_order = []
    handles = [
        m.register_forward_hook(lambda module, input, output: call_order.append(same_class[module]))
        for m in same_class
    ]
    model_device = next(model.parameters()).device
    model_graph = draw_graph(
        model, input_size=input_size, device="cpu", expand_nested=True, depth=10, graph_name="model"
    )
    model.to(model_device)
    for h in handles:
        h.remove()

    class_names = tuple(c.__name__ for c in classes)
    ordered_nodes = collect_from_body(model_graph.visual_graph, class_names)
    if len(ordered_nodes) != len(call_order):
        print(
            f" {len(call_order)} actual calls vs {len(ordered_nodes)} "
            f"torchview nodes: check depth/expand_nested before continuing"
        )

    named = dict(model.named_modules())
    mapping = defaultdict(list)
    for call_name, tv_node in zip(call_order, ordered_nodes):
        actual_class = type(named[call_name]).__name__
        if tv_node["class"] != actual_class:
            print(
                f" misalignment: expected {actual_class} ({call_name}), "
                f"found {tv_node['class']} (dot_id={tv_node['dot_id']})"
            )
        if named[call_name] in targets:
            mapping[call_name].append(tv_node)
    return model_graph, mapping


def collect_from_body(g, class_names=("Conv2d", "Linear")):
    """Nodes of the given classes in torchview's DOT, sorted by id (creation order): [{dot_id, class, idx_body}]."""
    nodes = []
    for i, block in enumerate(g.body):
        node_id = re.match(r"^\s*(\d+)\s*\[label=<", block)
        node_class = re.search(r'ROWSPAN="2">(\w+)<BR', block)
        if node_id and node_class and node_class.group(1) in class_names:
            nodes.append({"dot_id": int(node_id.group(1)), "class": node_class.group(1), "idx_body": i})
    return sorted(nodes, key=lambda n: n["dot_id"])
