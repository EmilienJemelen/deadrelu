"""
Shared utilities for visualizing PyTorch model architectures with torchview,
annotated with dead ReLU neurons (neurons whose activation never leaves zero
across an entire dataset).

Used by both case-study notebooks (SmallCNN and GMIC) so the logic only
lives in one place.
"""

import re
from collections import defaultdict

import torch
import torch.nn as nn
from torchview import draw_graph


def collect_from_body(g):
    """Extracts all Conv2d/Linear blocks directly from the DOT,
    in the order of their identifier"""
    nodes = []
    pattern_id = re.compile(r'^\s*(\d+)\s*\[label=<')
    pattern_class = re.compile(r'ROWSPAN="2">(\w+)<BR')

    for i, block in enumerate(g.body):
        m_id = pattern_id.match(block)
        if not m_id:
            continue
        m_class = pattern_class.search(block)
        if m_class and m_class.group(1) in ("Conv2d", "Linear"):
            nodes.append({
                "dot_id": int(m_id.group(1)),
                "class": m_class.group(1),
                "idx_body": i,
            })

    nodes.sort(key=lambda n: n["dot_id"])
    return nodes


def build_correspondence(model, input_size, target_layers):
    # Checking the actual order of forward calls
    call_order = []

    def order_hook(name):
        def h(module, input, output):
            call_order.append(name)
        return h

    handles = [m.register_forward_hook(order_hook(n))
               for n, m in model.named_modules() if isinstance(m, target_layers)]

    model_graph = draw_graph(model, input_size=input_size, device='cpu',
                              expand_nested=True, depth=10, graph_name="model")

    for h in handles:
        h.remove()

    # Collect the targeted ModuleNodes, sorted by node_id = creation order
    ordered_nodes = collect_from_body(model_graph.visual_graph)

    # Error if the two lists are not the same length
    if len(ordered_nodes) != len(call_order):
        print(f" {len(call_order)} actual calls vs {len(ordered_nodes)} "
              f"torchview nodes: check depth/expand_nested before continuing")

    # One-to-one correspondence by position, with class check
    named = dict(model.named_modules())
    mapping = defaultdict(list)
    for call_name, tv_node in zip(call_order, ordered_nodes):
        actual_class = type(named[call_name]).__name__
        if tv_node["class"] != actual_class:
            print(f" misalignment: expected {actual_class} ({call_name}), "
                  f"found {tv_node['class']} (dot_id={tv_node['dot_id']})")
        mapping[call_name].append(tv_node)

    return model_graph, mapping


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
        label_idx = next((i for i in range(start, end + 1) if "label=" in g.body[i]), None)
        if label_idx is None:
            continue

        contained_names = [idx_to_name[i] for i in range(start, end + 1) if i in idx_to_name]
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

        g.body[label_idx] = re.sub(r'label=\S+', f'label="{path}"', g.body[label_idx])


def visualization(model, data, with_activation=False, device=None, dpi=None,
                   exclude_from_dead_check=None):
    """
    Visualizes the architecture of a PyTorch model with torchview.
    The resulting graph is displayed directly in the notebook cell
    (no file is written to disk).

    Arguments:
        model                    : any PyTorch model (nn.Module)
        data                     : a DataLoader (e.g. val_loader)
        with_activation          : False → normal torchview
                                    True  → torchview annotated with dead neurons in red
        device                   : torch device used to run the model when measuring
                                    activations (defaults to CUDA if available, else CPU)
        dpi                      : if set, overrides the graph's rendering resolution
                                    (e.g. dpi=300)
        exclude_from_dead_check  : layer names (as in model.named_modules()) to skip
                                    when coloring dead neurons — still measured and
                                    printed, just not flagged red in the graph. Use
                                    this for layers where "dead" isn't meaningful
                                    (e.g. layers followed by a sigmoid instead of a ReLU).

    Returns:
        the torchview graph (graphviz object), displayed inline by Jupyter
    """
    exclude_from_dead_check = set(exclude_from_dead_check or [])
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: infer input_size from the dataloader
    images, _ = next(iter(data))
    input_size = (1,) + tuple(images.shape[1:])
    print(f"input_size automatically detected: {input_size}")

    TARGET_LAYERS = (nn.Conv2d, nn.Linear)

    # Step 2: with_activation=False → normal torchview
    if not with_activation:
        model_graph, mapping = build_correspondence(model, input_size, TARGET_LAYERS)
        g = model_graph.visual_graph
        rename_clusters(g, mapping)
        if dpi is not None:
            g.graph_attr.update(dpi=str(dpi))
        return model_graph.visual_graph

    # Step 3: hooks to measure dead neurons
    raw_activations = defaultdict(list)

    def make_hook(name):
        def hook(module, input, output):
            act = output.detach().cpu()
            raw_activations[name].append((act > 0).float())
        return hook

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, TARGET_LAYERS):
            hooks.append(module.register_forward_hook(make_hook(name)))
            print(f"  Hook placed on: {name} ({module.__class__.__name__})")

    # Step 4: passing the dataloader
    model.eval()
    print("\nPassing the dataloader to measure activations...")
    with torch.no_grad():
        for images, labels in data:
            images = images.to(device)
            _ = model(images)

    for h in hooks:
        h.remove()

    # Step 5: computing dead neurons
    results = {}
    print("\nResults:")
    for name, mask_list in raw_activations.items():
        all_masks = torch.cat(mask_list, dim=0)
        total    = all_masks.sum(dim=0)
        dead     = (total == 0).float()
        nb_total = dead.numel()
        nb_dead  = int(dead.sum().item())
        pct      = 100 * nb_dead / nb_total
        results[name] = {
            "nb_total": nb_total,
            "nb_dead":  nb_dead,
            "pct_dead": pct,
        }
        status = f" {nb_dead} dead ({pct:.1f}%)" if nb_dead > 0 else " none dead"
        print(f"  {name} → {status}")

    # Step 6: building the correspondence
    model_graph, mapping = build_correspondence(model, input_size, TARGET_LAYERS)
    g = model_graph.visual_graph

    # Step 7: annotation via idx_body
    for pytorch_name, res in results.items():
        if res["nb_dead"] == 0:
            continue
        if pytorch_name in exclude_from_dead_check:
            continue

        if pytorch_name not in mapping:
            print(f"  {pytorch_name} not found in the mapping")
            continue

        # The mapping returns a list of nodes (handles layers reused multiple times)
        for tv_node in mapping[pytorch_name]:
            idx_body = tv_node["idx_body"]

            if idx_body is None:
                print(f"  {pytorch_name} not found in id_dict")
                continue

            nb_dead  = res["nb_dead"]
            nb_total = res["nb_total"]
            pct      = res["pct_dead"]

            annotation = (
                f'<TR>'
                f'<TD COLSPAN="4" BGCOLOR="#ff4444">'
                f' {nb_dead}/{nb_total} dead neurons ({pct:.1f}%)'
                f'</TD>'
                f'</TR>\n                    </TABLE>'
            )
            g.body[idx_body] = g.body[idx_body].replace("</TABLE>", annotation, 1)
            g.body[idx_body] = g.body[idx_body].replace(
                "fillcolor=darkseagreen1", 'fillcolor="#ffe0e0"'
            ).replace(
                "fillcolor=aliceblue", 'fillcolor="#ffe0e0"'
            )
            print(f"  Annotated: {pytorch_name} → g.body[{idx_body}]")

    # Step 8: rename clusters for display
    rename_clusters(g, mapping)
    if dpi is not None:
        g.graph_attr.update(dpi=str(dpi))
    return model_graph.visual_graph
