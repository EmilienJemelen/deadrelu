"""
Parameters made useless by zeroed channels, for any architecture: the dead weights of the pruning study.
"""

import copy
from collections import Counter

import torch
import torch.nn as nn

def count_dead_weights(model, example, dead_channels):
    """
    Parameters of model that no longer affect its output once the channels in dead_channels ({(module name, call):
    channel indices}) are zeroed. On a copy of the model with positive weights and no biases, fed a small positive
    input, every activation is positive: a weight has a nonzero gradient iff it has a path to the output, and it is
    dead if that gradient becomes zero once the channels are zeroed. example: an input batch (its shape for a float
    input). Returns (nb_dead, nb_total, constant), constant: the output no longer depends on the input (None for a
    non-float input).
    """
    nb_total = sum(p.numel() for p in model.parameters())
    if nb_total == 0 or not any(len(ch) for ch in dead_channels.values()):
        return 0, nb_total, False

    probe = copy.deepcopy(model).float().eval()
    device = next(probe.parameters()).device
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in probe.named_parameters():
            p.requires_grad_(True)
            if name.rsplit(".", 1)[-1] == "bias":
                p.zero_()
            else:
                fan_in = p[0].numel() if p.dim() > 1 else 1
                p.copy_((torch.rand(p.shape, generator=gen) + 0.5) / fan_in)
        for m in probe.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats:
                m.running_mean.zero_()
                m.running_var.fill_(1 - m.eps)
    if example.is_floating_point():
        x = (torch.rand(example[:1].shape, generator=gen) + 0.5).to(device) * 1e-3
        x.requires_grad_(True)
    else:
        x = example[:1].to(device)

    wanted = {name for name, _ in dead_channels}
    targets = {m: n for n, m in probe.named_modules() if n in wanted}
    calls, zeroing = Counter(), False

    def zero_dead(module, input, output):
        name = targets[module]
        channels = dead_channels.get((name, calls[name]))
        calls[name] += 1
        if not zeroing or channels is None or len(channels) == 0:
            return None
        keep = torch.ones(output.shape[1], device=output.device, dtype=output.dtype)
        keep[channels.to(output.device)] = 0
        return output * keep.view(1, -1, *[1] * (output.dim() - 2))

    handles = [probe.register_forward_pre_hook(lambda module, input: calls.clear())]
    handles += [m.register_forward_hook(zero_dead) for m in targets]
    has_gradient = []
    try:
        for zeroing in (False, True):
            probe.zero_grad(set_to_none=True)
            x.grad = None
            outputs = [t for t in _tensors(probe(x.clone() if x.requires_grad else x)) if t.is_floating_point()]
            loss = sum((t * (torch.rand(t.shape, generator=gen) + 0.5).to(t.device)).sum() for t in outputs)
            if torch.is_tensor(loss) and loss.requires_grad:
                loss.backward()
            has_gradient.append(
                {
                    n: p.grad != 0 if p.grad is not None else torch.zeros_like(p, dtype=torch.bool)
                    for n, p in probe.named_parameters()
                }
            )
    finally:
        for h in handles:
            h.remove()

    intact, zeroed = has_gradient
    nb_dead = sum(int((intact[n] & ~zeroed[n]).sum()) for n in intact)
    if not x.requires_grad:
        return nb_dead, nb_total, None
    return nb_dead, nb_total, x.grad is None or not bool((x.grad != 0).any())


def _tensors(output):
    """All the tensors of a model output (tensor, tuple, list, dict, nested)."""
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (list, tuple)):
        return [t for o in output for t in _tensors(o)]
    return []
