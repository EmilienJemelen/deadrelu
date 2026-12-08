"""
Retrains a network with its (nearly) dead channels dropped, and with as many random channels dropped, to compare both
with the full network. Every run is saved as JSON, so that the experiment can be interrupted and resumed.
From the repo root: python python/pruning_experiment.py --task cifar
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

import cnn
import mammo
from dead_weights import count_dead_weights

device = mammo.device
N_RUNS = 10
CONSENSUS = 0.5
CIFAR_VAL_FRACTION = 0.2
CIFAR_INIT_SEED = 0
ARM_COLORS = {"baseline": "tab:grey", "dead": "tab:red", "random": "tab:blue"}
PAIRS = ("baseline - dead", "baseline - random", "dead - random")

TASKS = {
    "mammo": {
        "results_dir": "results/pruning",
        "site_types": (nn.ReLU,),
        "exclude": (),
        "input_shape": (1, 3, mammo.IMG_SIZE, mammo.IMG_SIZE),
        "num_epochs": 20,
        "lr": mammo.LR,
        "thresholds": (100, 50, 20),
        "loss_label": "Loss (weighted BCE)",
    },
    "cifar": {
        "results_dir": "results/pruning_cifar",
        # SmallCNN calls F.relu, which cannot be hooked: its sites are the layers before, except the logits (fc2)
        "site_types": (nn.Conv2d, nn.Linear),
        "exclude": ("fc2",),
        "input_shape": (1, 3, 32, 32),
        "num_epochs": 60,
        "lr": cnn.LR,
        "thresholds": (100, 50, 20, 10, 5, 1),
        "loss_label": "Loss (cross-entropy)",
    },
}


class TensorLoader:
    """Mini-batches of in-memory tensors, reshuffled at each pass with the global torch RNG if shuffle."""

    def __init__(self, images, labels, batch_size, shuffle):
        self.images, self.labels = images, labels
        self.batch_size, self.shuffle = batch_size, shuffle

    def __iter__(self):
        n = len(self.labels)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        order = order.to(self.labels.device)
        for i in range(0, n, self.batch_size):
            batch = order[i : i + self.batch_size]
            yield self.images[batch], self.labels[batch]


def cifar_tensors():
    """
    CIFAR-10 cats vs. dogs, transformed as in cnn.py, as (images, labels) tensors on the device: train and val (a
    fixed CIFAR_VAL_FRACTION of CIFAR-10's training split), test (its test split).
    """
    tensors = {}
    for split, train in (("train", True), ("test", False)):
        dataset = cnn.cifar_split(train)
        images, labels = zip(*(dataset[i] for i in range(len(dataset))))
        tensors[split] = torch.stack(images).to(device), torch.tensor(labels).to(device)

    images, labels = tensors["train"]
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))
    n_val = int(CIFAR_VAL_FRACTION * len(order))
    val, train = order[:n_val].to(device), order[n_val:].to(device)
    return {"train": (images[train], labels[train]), "val": (images[val], labels[val]), "test": tensors["test"]}


def cifar_epoch(model, loader, optimizer=None):
    """
    One pass over loader, training if an optimizer is given. Returns the cross-entropy, the accuracy and the ROC AUC
    (Mann-Whitney, ties not averaged) of the dog logit minus the cat logit.
    """
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = 0
    scores, targets = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum = loss_sum + loss.detach() * len(labels)
            correct = correct + (logits.argmax(1) == labels).sum()
            scores.append((logits[:, 1] - logits[:, 0]).detach().cpu())
            targets.append(labels.cpu())

    scores, targets = torch.cat(scores), torch.cat(targets)
    n, n_pos = len(targets), int(targets.sum().item())
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[scores.argsort()] = torch.arange(1, n + 1, dtype=torch.float64)
    auc = float("nan")
    if 0 < n_pos < n:
        auc = ((ranks[targets == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))).item()
    return {"loss": loss_sum.item() / n, "accuracy": correct.item() / n, "auc": auc}


def run_experiment(
    task, n_runs=N_RUNS, n_pruned_runs=N_RUNS, num_epochs=None, thresholds=None, consensus=CONSENSUS, results_dir=None
):
    """
    Trains n_runs baseline runs, then for each threshold x, from 100 down, n_pruned_runs runs of dead_x (the channels
    of consensus_dead dropped) and of random_x (as many random channels per site dropped). A threshold with nothing to
    drop or the channels of a higher one is skipped; the first one whose channels make the output constant stops the
    descent. Prints the test AUC of each arm and the paired differences.
    """
    config = TASKS[task]
    results_dir = results_dir or config["results_dir"]
    num_epochs = num_epochs or config["num_epochs"]
    data = mammo.load_rsna_table() if task == "mammo" else cifar_tensors()

    for seed in range(n_runs):
        run_once(task, data, "baseline", seed, {}, results_dir, num_epochs)

    baseline = load_runs(results_dir, "baseline")
    architecture, example = _architecture(task), torch.zeros(config["input_shape"])
    masks = {}
    for x in sorted(thresholds or config["thresholds"], reverse=True):
        dropped, n_channels = consensus_dead(baseline, x, consensus, verbose=True)
        if not dropped:
            print("  nothing to drop: skipped")
        elif any(dropped == other for other, _ in masks.values()):
            print("  same channels as a higher x: skipped")
        elif count_dead_weights(architecture, example, _probe_mask(dropped))[2]:
            print("  constant output: skipped, as is every lower x")
            break
        else:
            masks[x] = dropped, n_channels

    for seed in range(n_pruned_runs):
        for x, (dropped, n_channels) in masks.items():
            run_once(task, data, f"dead_{x}", seed, dropped, results_dir, num_epochs)
            random_dropped = random_channels(dropped, n_channels, seed, x)
            run_once(task, data, f"random_{x}", seed, random_dropped, results_dir, num_epochs)

    print(summarize(task, results_dir))
    print(paired_differences(task, results_dir))


def run_once(task, data, arm, seed, dropped, results_dir, num_epochs):
    """
    Trains one run of an arm, unless results_dir/arm/seed<seed>.json exists: the ImageNet ResNet, or SmallCNN from the
    same initial weights in every run (so that a channel index names the same channel in every run), the channels of
    dropped ({'name#k': [channels]}) zeroed at every forward pass, Adam, learning rate divided by 10 when the
    validation loss stalls for 2 epochs. Saves there the history, the test metrics at the best epoch (lowest
    validation loss) and, for the baseline, the number of validation images on which each channel is silent (<= 0 at
    every position).
    """
    path = Path(results_dir) / arm / f"seed{seed}.json"
    if path.exists():
        print(f"{arm} seed {seed}: already done")
        return
    print(f"\n===== {task}: {arm} — seed {seed} =====")

    if task == "mammo":
        loaders = {split: mammo.rsna_loader(data, split, train=split == "train") for split in ("train", "val", "test")}
        labels = torch.tensor(loaders["train"].dataset.labels, dtype=torch.float32)
        run_epoch = partial(mammo.run_epoch, pos_weight=((1 - labels).sum() / labels.sum()).item())
    else:
        loaders = {split: TensorLoader(*tensors, cnn.BATCH_SIZE, split == "train") for split, tensors in data.items()}
        run_epoch = cifar_epoch

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if task == "mammo":
        model = mammo.build_resnet().to(device)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(CIFAR_INIT_SEED)
            model = cnn.SmallCNN().to(device)

    keeps = {}

    def zero_dropped(key, output):
        if not dropped.get(key):
            return None
        if key not in keeps:
            keep = torch.ones(output.shape[1], device=output.device, dtype=output.dtype)
            keep[dropped[key]] = 0
            keeps[key] = keep.view(1, -1, *[1] * (output.dim() - 2))
        return output * keeps[key]

    handles = _hook_sites(task, model, zero_dropped) if dropped else []
    optimizer = torch.optim.Adam(model.parameters(), lr=TASKS[task]["lr"])
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)
    best_loss, best_epoch, best_state, history = float("inf"), None, None, []
    for epoch in range(num_epochs):
        train = run_epoch(model, loaders["train"], optimizer=optimizer)
        val = run_epoch(model, loaders["val"])
        scheduler.step(val["loss"])
        history.append({"epoch": epoch + 1, "train": train, "val": val})
        print(f"EPOCH {epoch + 1}/{num_epochs}")
        for name, metrics in (("Train", train), ("Val", val)):
            print(f"  {name:5s} " + " | ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test = run_epoch(model, loaders["test"])
    for handle in handles:
        handle.remove()
    print(f"Best epoch {best_epoch} (val loss {best_loss:.4f}) → test AUC {test['auc']:.4f}")
    result = {"seed": seed, "best_epoch": best_epoch, "history": history, "test": test, "dropped": dropped}

    if arm == "baseline":
        silent = {}

        def count_silent(key, output):
            s = output.detach() <= 0
            if s.dim() > 2:
                s = s.flatten(2).all(dim=2)
            s = s.sum(dim=0).cpu()
            silent[key] = silent[key] + s if key in silent else s

        handles = _hook_sites(task, model, count_silent)
        model.eval()
        print("Measuring silent channels on the validation split...")
        n_images = 0
        with torch.no_grad():
            for images, _ in loaders["val"]:
                model(images.to(device))
                n_images += len(images)
        for handle in handles:
            handle.remove()
        n_dead = sum(int((s == n_images).sum()) for s in silent.values())
        n_total = sum(s.numel() for s in silent.values())
        print(f"{n_dead} channels silent on all {n_images} images (out of {n_total})")
        result["silent_images"] = {key: s.tolist() for key, s in silent.items()}
        result["n_images"] = n_images

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)


def _hook_sites(task, model, fn):
    """
    Calls fn(key, output) at every call of the task's site modules, key 'name#k' for the k-th call of that module in
    the current forward pass (torchvision's Bottleneck calls one nn.ReLU three times); a tensor fn returns replaces
    the output. Returns the hook handles.
    """
    config = TASKS[task]
    names = {
        m: n for n, m in model.named_modules() if isinstance(m, config["site_types"]) and n not in config["exclude"]
    }
    calls = Counter()

    def hook(module, input, output):
        calls[names[module]] += 1
        return fn(f"{names[module]}#{calls[names[module]]}", output)

    handles = [model.register_forward_pre_hook(lambda module, input: calls.clear())]
    return handles + [module.register_forward_hook(hook) for module in names]


def consensus_dead(baseline, threshold, consensus=CONSENSUS, verbose=False):
    """
    Per site key, the channels silent on at least threshold% of the validation images in at least a consensus
    fraction of the baseline runs (sites without any omitted); and the number of channels of every site.
    """
    needed = int(np.ceil(consensus * len(baseline)))
    counts = defaultdict(Counter)
    for run in baseline:
        for key, silent in run["silent_images"].items():
            counts[key].update(c for c, k in enumerate(silent) if 100 * k >= threshold * run["n_images"])

    n_channels = {key: len(silent) for key, silent in baseline[0]["silent_images"].items()}
    dropped = {key: sorted(c for c, k in counts[key].items() if k >= needed) for key in n_channels}
    dropped = {key: channels for key, channels in dropped.items() if channels}
    if verbose:
        frequency = Counter(k for site in counts.values() for k in site.values())
        print(
            f"x = {threshold}%: channels dead in k of the {len(baseline)} baseline runs: "
            + ", ".join(f"k={k}: {frequency[k]}" for k in range(1, len(baseline) + 1))
        )
        print(f"  dropped (k >= {needed}): {sum(len(c) for c in dropped.values())} channels at {len(dropped)} sites")
    return dropped, n_channels


def random_channels(dropped, n_channels, seed, threshold):
    """As many channels as dropped at each site, drawn at random."""
    rng = np.random.default_rng([seed, threshold])
    return {
        key: sorted(rng.choice(n_channels[key], size=len(channels), replace=False).tolist())
        for key, channels in dropped.items()
    }


def _architecture(task):
    """An instance of the task's model, for count_dead_weights (its weights don't matter)."""
    model = mammo.build_resnet(pretrained=False) if task == "mammo" else cnn.SmallCNN()
    return model.to(device).eval()


def _probe_mask(dropped):
    """{'name#k': [channels]} as count_dead_weights takes it: {(name, k - 1): channel tensor}."""
    mask = {}
    for key, channels in dropped.items():
        name, call = key.rsplit("#", 1)
        mask[(name, int(call) - 1)] = torch.tensor(channels, dtype=torch.long)
    return mask


def load_runs(results_dir, arm):
    """The saved runs of one arm, by seed."""
    paths = sorted(Path(results_dir, arm).glob("seed*.json"), key=lambda p: int(p.stem[4:]))
    return [json.loads(p.read_text()) for p in paths]


def thresholds_done(task, results_dir=None):
    """The thresholds x with at least one saved run, from 100 down."""
    results_dir = results_dir or TASKS[task]["results_dir"]
    return sorted((int(p.name[5:]) for p in Path(results_dir).glob("dead_*")), reverse=True)


def _thresholds(task, thresholds, results_dir):
    """The thresholds given, else those trained, else the task's, from 100 down."""
    return sorted(thresholds or thresholds_done(task, results_dir) or TASKS[task]["thresholds"], reverse=True)


def _dropped(results_dir, baseline, threshold, consensus):
    """The channels dropped by dead_x, as saved by its runs, else from consensus_dead; and the channels of each site."""
    dropped, n_channels = consensus_dead(baseline, threshold, consensus)
    runs = load_runs(results_dir, f"dead_{threshold}")
    return (runs[0]["dropped"] if runs else dropped), n_channels


def threshold_table(task, thresholds=None, consensus=CONSENSUS, results_dir=None):
    """
    For each threshold x (default: those trained, else the task's): the channels dropped by dead_x, as a number and a %
    of the channels of the sites, and the weights they make dead, as a number and a % of all parameters.
    """
    config = TASKS[task]
    results_dir = results_dir or config["results_dir"]
    baseline = load_runs(results_dir, "baseline")
    architecture, example = _architecture(task), torch.zeros(config["input_shape"])
    rows = []
    for x in _thresholds(task, thresholds, results_dir):
        dropped, n_channels = _dropped(results_dir, baseline, x, consensus)
        n_dropped = sum(len(c) for c in dropped.values())
        dead, total, _ = count_dead_weights(architecture, example, _probe_mask(dropped))
        rows.append(
            {
                "x (%)": x,
                "channels dropped": n_dropped,
                "% of channels": 100 * n_dropped / sum(n_channels.values()),
                "dead weights": dead,
                "% of weights": 100 * dead / total,
            }
        )
    return pd.DataFrame(rows).set_index("x (%)").round(3)


def dropped_table(task, thresholds=None, consensus=CONSENSUS, results_dir=None, per_site=False):
    """
    The channels of each stage of the network (the first part of a site's name: layer4, fc1...; per_site: of each
    site) and, for each threshold x (default: those trained, else the task's), the number dropped by dead_x. Stages
    never dropped are omitted; the total is over all of them.
    """
    results_dir = results_dir or TASKS[task]["results_dir"]
    baseline = load_runs(results_dir, "baseline")
    group = (lambda key: key) if per_site else (lambda key: key.split("#")[0].split(".")[0])
    columns = {}
    for x in _thresholds(task, thresholds, results_dir):
        dropped, n_channels = _dropped(results_dir, baseline, x, consensus)
        columns[f"x={x}%"] = Counter()
        for key, channels in dropped.items():
            columns[f"x={x}%"][group(key)] += len(channels)
    channels = Counter()
    for key, n in n_channels.items():
        channels[group(key)] += n

    df = pd.DataFrame({"channels": channels, **columns}).reindex(list(channels)).fillna(0).astype(int)
    total = df.sum()
    df = df[df.drop(columns="channels").sum(axis=1) > 0]
    df.loc["total"] = total
    df.index.name = "site" if per_site else "stage"
    return df


def summarize(task, results_dir=None):
    """Test AUC of each arm over its runs."""
    results_dir = results_dir or TASKS[task]["results_dir"]
    arms = ["baseline"] + [f"{a}_{x}" for x in thresholds_done(task, results_dir) for a in ("dead", "random")]
    rows = []
    for arm in arms:
        runs = load_runs(results_dir, arm)
        if not runs:
            continue
        aucs = np.array([r["test"]["auc"] for r in runs])
        rows.append(
            {
                "arm": arm,
                "runs": len(aucs),
                "channels dropped": sum(len(c) for c in runs[0]["dropped"].values()),
                "test AUC mean": aucs.mean(),
                "test AUC std": aucs.std(ddof=1) if len(aucs) > 1 else np.nan,
                "min": aucs.min(),
                "max": aucs.max(),
                "best epoch (mean)": np.mean([r["best_epoch"] for r in runs]),
            }
        )
    return pd.DataFrame(rows).set_index("arm").round(4)


def paired_differences(task, results_dir=None):
    """
    Per threshold, the test AUC differences between two arms over the seeds they share (same seed, same test split):
    mean, std, and number of seeds on which the first arm is higher.
    """
    results_dir = results_dir or TASKS[task]["results_dir"]
    rows = []
    for x in thresholds_done(task, results_dir):
        arms = {
            kind: {r["seed"]: r["test"]["auc"] for r in load_runs(results_dir, arm)}
            for kind, arm in (("baseline", "baseline"), ("dead", f"dead_{x}"), ("random", f"random_{x}"))
        }
        row = {"x (%)": x}
        for pair in PAIRS:
            a, b = (arms[arm] for arm in pair.split(" - "))
            seeds = sorted(a.keys() & b.keys())
            diff = np.array([a[s] - b[s] for s in seeds])
            row[f"{pair} mean"] = diff.mean() if len(diff) else np.nan
            row[f"{pair} std"] = diff.std(ddof=1) if len(diff) > 1 else np.nan
            row[f"{pair} wins"] = f"{int((diff > 0).sum())}/{len(diff)}"
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("x (%)").round(4)


def plot_tradeoff(task, table, results_dir=None):
    """
    Test AUC (mean ± std over seeds) against the % of all weights removed, for each trained threshold x: dead_x at the
    dead weights of its channels (from table, threshold_table), random_x at the mean over its seeds of the dead weights
    of its own channels. Both curves start from the baseline, whose mean ± std is the grey band.
    """
    config = TASKS[task]
    results_dir = results_dir or config["results_dir"]
    architecture, example = _architecture(task), torch.zeros(config["input_shape"])
    baseline = np.array([r["test"]["auc"] for r in load_runs(results_dir, "baseline")])
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.axhspan(baseline.mean() - baseline.std(ddof=1), baseline.mean() + baseline.std(ddof=1), color="0.88", lw=0, zorder=0)
    ax.axhline(baseline.mean(), color=ARM_COLORS["baseline"], linewidth=1)
    for kind, shift in (("dead", -3), ("random", 3)):
        points = []
        for x in thresholds_done(task, results_dir):
            runs = load_runs(results_dir, f"{kind}_{x}")
            if kind == "dead":
                removed = table.loc[x, "% of weights"]
            else:
                removed = []
                for r in runs:
                    dead, total, _ = count_dead_weights(architecture, example, _probe_mask(r["dropped"]))
                    removed.append(100 * dead / total)
                removed = np.mean(removed)
            aucs = np.array([r["test"]["auc"] for r in runs])
            points.append((removed, aucs.mean(), aucs.std(ddof=1) if len(aucs) > 1 else 0))
        removed, mean, std = map(np.array, zip(*points))
        # the two arms side by side (shift, in points) so that their error bars don't overlap; a shifted transform
        # leaves the data limits unchanged, hence update_datalim
        shifted = ax.transData + ScaledTranslation(shift / 72, 0, fig.dpi_scale_trans)
        ax.update_datalim(np.c_[np.r_[0, removed, removed], np.r_[baseline.mean(), mean - std, mean + std]])
        ax.plot(np.r_[0, removed], np.r_[baseline.mean(), mean], color=ARM_COLORS[kind], transform=shifted)
        ax.errorbar(
            removed,
            mean,
            yerr=std,
            fmt="o",
            color=ARM_COLORS[kind],
            capsize=3,
            transform=shifted,
            label=f"{kind} channels dropped",
        )

    ax.autoscale_view()
    ax.margins(x=0.04, y=0.08)
    handles, labels = ax.get_legend_handles_labels()
    band = (Patch(color="0.88"), plt.Line2D([], [], color=ARM_COLORS["baseline"], linewidth=1))
    ax.legend([band, *handles], ["baseline: no channel dropped (mean ± std)", *labels], loc="lower left", frameon=False)
    ax.set_xlabel("Weights removed (% of all weights)")
    ax.set_ylabel("Test AUC at the best epoch\n(mean ± std over seeds)")
    ax.set_title("Test AUC against the weights removed: dead vs. random channels dropped")
    ax.grid(color="0.92")
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_learning_curves(task, table, threshold=None, results_dir=None):
    """
    For one threshold x of table (threshold_table; default: the one removing the most weights), mean ± std over runs
    of the baseline, dead_x and random_x arms: loss and AUC on the training (dashed) and validation (solid) splits.
    Below, the % of all weights that x removes.
    """
    results_dir = results_dir or TASKS[task]["results_dir"]
    threshold = table["% of weights"].idxmax() if threshold is None else threshold
    panels = [("loss", TASKS[task]["loss_label"]), ("auc", "AUC")]
    arms = {"baseline": "baseline", "dead": f"dead_{threshold}", "random": f"random_{threshold}"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for (metric, title), ax in zip(panels, axes):
        for kind, arm in arms.items():
            runs = load_runs(results_dir, arm)
            if not runs:
                continue
            for split, style in (("train", "--"), ("val", "-")):
                curves = np.array([[h[split][metric] for h in r["history"]] for r in runs])
                epochs = np.arange(1, curves.shape[1] + 1)
                mean, std = curves.mean(axis=0), curves.std(axis=0)
                ax.plot(epochs, mean, style, color=ARM_COLORS[kind], label=f"{kind} ({split})")
                ax.fill_between(epochs, mean - std, mean + std, color=ARM_COLORS[kind], alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("Epoch")

    axes[0].legend(fontsize=8)
    fig.supxlabel(f"Weights removed: {table.loc[threshold, '% of weights']:.3g}% of all weights")
    fig.tight_layout()
    plt.close(fig)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--runs", type=int, default=N_RUNS, help="baseline runs")
    parser.add_argument("--pruned-runs", type=int, default=None, help="runs per dead/random arm (default: --runs)")
    parser.add_argument("--epochs", type=int, default=None, help="default: the task's")
    parser.add_argument("--thresholds", type=int, nargs="+", default=None, help="default: the task's")
    parser.add_argument("--consensus", type=float, default=CONSENSUS)
    parser.add_argument("--results", default=None, help="default: the task's folder")
    args = parser.parse_args()
    run_experiment(
        args.task,
        args.runs,
        args.runs if args.pruned_runs is None else args.pruned_runs,
        args.epochs,
        args.thresholds,
        args.consensus,
        args.results,
    )
