"""
Retraining experiment on RSNA (ResNet): does dropping the channels found
(nearly) dead by the tool do better than dropping the same number of random
channels?

A channel is "silent" on an image if its ReLU output is zero at every
position for that image. Within a run, a channel is dead at threshold x if it
is silent on at least x% of the validation images: x = 100 is the strict
definition (zero on every image), lower x gives "nearly dead" channels.

Arms, all trained with the same seeds and the protocol of mammo.py (ImageNet
weights, BCE weighted on positives, best epoch on the validation loss, AUC on
the test split):
    baseline   : full network; after each run, the number of validation images
                 on which each channel is silent is saved
    dead_<x>   : channels dead at threshold x in at least CONSENSUS of the
                 baseline runs are dropped
    random_<x> : the same number of channels per ReLU call site, drawn at
                 random (hence the same number of weights removed)

A dropped channel is set to zero at the output of its ReLU, at every forward
pass: the filter that produces it and the weights that read it no longer have
any effect, which is equivalent to removing them.

Each run is saved as JSON in the results folder: the experiment can be
interrupted and resumed. From the repo root:
    python python/pruning_experiment.py
    python python/pruning_experiment.py --runs 2 --epochs 1 --thresholds 100 50 --results results/pruning_smoke
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from python.mammo import (
    BATCH_SIZE,
    EVAL_TRANSFORM,
    LR,
    NUM_EPOCHS,
    NUM_WORKERS,
    TRAIN_TRANSFORM,
    MammoDataset,
    _make_loader,
    _run_epoch,
    build_resnet,
    device,
    load_rsna_table,
)

N_RUNS = 10
THRESHOLDS = (
    100,
    90,
    80,
    70,
    60,
    50,
)  # x, in % of validation images on which a channel is silent
CONSENSUS = (
    0.5  # a channel is dropped if dead in at least this fraction of baseline runs
)
RESULTS_DIR = "results/pruning"
ARM_COLORS = {"baseline": "tab:grey", "dead": "tab:red", "random": "tab:blue"}


class ReluCalls:
    """Calls fn(key, output) at every nn.ReLU call, with key 'name#k' for the
    k-th call of that module in the current forward pass (torchvision's
    Bottleneck reuses one nn.ReLU three times). If fn returns a tensor, it
    replaces the ReLU output."""

    def __init__(self, model, fn):
        self.count = defaultdict(int)
        self.handles = [
            model.register_forward_pre_hook(lambda module, input: self.count.clear())
        ]
        for name, module in model.named_modules():
            if isinstance(module, nn.ReLU):
                self.handles.append(module.register_forward_hook(self._hook(name, fn)))

    def _hook(self, name, fn):
        def hook(module, input, output):
            self.count[name] += 1
            return fn(f"{name}#{self.count[name]}", output)

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def make_masker(dropped):
    """fn for ReluCalls that zeroes the dropped channels: {key: [channels]}."""
    masks = {}

    def mask(key, output):
        if not dropped.get(key):
            return None
        if key not in masks:
            m = torch.ones(output.shape[1], device=output.device, dtype=output.dtype)
            m[dropped[key]] = 0
            masks[key] = m.view(1, -1, *[1] * (output.dim() - 2))
        return output * masks[key]

    return mask


def silent_counts(model, loader):
    """Per ReLU call site, for each channel, the number of images of `loader`
    on which it outputs zero at every position; and the number of images."""
    silent = {}
    n_images = 0

    def record(key, output):
        s = output.detach() == 0
        if s.dim() > 2:
            s = s.flatten(2).all(dim=2)
        s = s.sum(dim=0).cpu()
        silent[key] = silent[key] + s if key in silent else s

    calls = ReluCalls(model, record)
    model.eval()
    print("Measuring silent channels on the validation split...")
    with torch.no_grad():
        for images, _ in tqdm(loader, leave=False):
            model(images.to(device))
            n_images += len(images)
    calls.remove()

    n_dead = sum(int((s == n_images).sum()) for s in silent.values())
    print(
        f"{n_dead} channels silent on all {n_images} images "
        f"(out of {sum(s.numel() for s in silent.values())})"
    )
    return {key: s.tolist() for key, s in silent.items()}, n_images


def build_loaders(df, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Loaders of one run, rebuilt for each run so that its seed fixes the data
    order and the augmentations."""

    def dataset(split, transform):
        part = df[df["split"] == split]
        return MammoDataset(part["path"], part["cancer"], transform)

    return {
        "train": _make_loader(
            dataset("train", TRAIN_TRANSFORM), batch_size, True, num_workers
        ),
        "val": _make_loader(
            dataset("val", EVAL_TRANSFORM), batch_size, False, num_workers
        ),
        "test": DataLoader(
            dataset("test", EVAL_TRANSFORM),
            batch_size=batch_size,
            num_workers=num_workers,
        ),
    }


def train_run(seed, loaders, dropped=None, num_epochs=NUM_EPOCHS, lr=LR):
    """
    One run with the mammo.py protocol, optionally with channels dropped.
    Returns the model at its best epoch (lowest validation loss) and a dict
    with the per-epoch history and the test metrics of that model.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = build_resnet().to(device)
    calls = ReluCalls(model, make_masker(dropped)) if dropped else None

    labels = torch.tensor(loaders["train"].dataset.labels, dtype=torch.float32)
    pos_weight = ((1 - labels).sum() / labels.sum()).item()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=2
    )

    best_loss, best_epoch, best_state, history = float("inf"), None, None, []
    for epoch in range(num_epochs):
        print(f"\nEPOCH {epoch + 1}/{num_epochs}")
        train = _run_epoch(model, loaders["train"], pos_weight, optimizer)
        val = _run_epoch(model, loaders["val"], pos_weight)
        scheduler.step(val["loss"])
        history.append({"epoch": epoch + 1, "train": train, "val": val})

        for name, m in (("Train", train), ("Val", val)):
            print(
                f"{name:5s} loss {m['loss']:.4f} | positives {m['loss_pos']:.4f} "
                f"| negatives {m['loss_neg']:.4f} | AUC {m['auc']:.3f}"
            )

        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch + 1
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    test = _run_epoch(model, loaders["test"], pos_weight)
    if calls is not None:
        calls.remove()
    print(
        f"\nBest epoch {best_epoch} (val loss {best_loss:.4f}) → test AUC {test['auc']:.4f}"
    )
    return model, {
        "seed": seed,
        "best_epoch": best_epoch,
        "history": history,
        "test": test,
    }


def run_once(arm, seed, df, dropped, results_dir, num_epochs, measure_silent=False):
    """Trains one (arm, seed) run unless its JSON already exists."""
    path = Path(results_dir) / arm / f"seed{seed}.json"
    if path.exists():
        print(f"{arm} seed {seed}: already done")
        return

    print(f"\n===== {arm} — seed {seed} =====")
    loaders = build_loaders(df)
    model, result = train_run(seed, loaders, dropped, num_epochs)
    result["dropped"] = dropped or {}
    if measure_silent:
        result["silent_images"], result["n_images"] = silent_counts(
            model, loaders["val"]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)


def load_results(arm, results_dir=RESULTS_DIR):
    """Saved runs of one arm, sorted by seed."""
    paths = sorted(
        Path(results_dir, arm).glob("seed*.json"), key=lambda p: int(p.stem[4:])
    )
    runs = []
    for path in paths:
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def consensus_dead(baseline, threshold=100, consensus=CONSENSUS, verbose=True):
    """Per ReLU call site, the channels silent on at least `threshold`% of the
    validation images in at least `consensus` of the baseline runs."""
    if "silent_images" not in baseline[0]:
        raise ValueError(
            "Baseline runs from a previous version of this script: "
            "delete the results folder and rerun."
        )
    needed = int(np.ceil(consensus * len(baseline)))
    counts = defaultdict(Counter)
    for run in baseline:
        n = run["n_images"]
        for key, silent in run["silent_images"].items():
            counts[key].update(
                c for c, k in enumerate(silent) if 100 * k >= threshold * n
            )

    n_channels = {
        key: len(silent) for key, silent in baseline[0]["silent_images"].items()
    }
    dropped = {
        key: sorted(c for c, k in counts[key].items() if k >= needed)
        for key in n_channels
    }
    dropped = {key: channels for key, channels in dropped.items() if channels}

    if verbose:
        frequency = Counter(k for site in counts.values() for k in site.values())
        print(
            f"x = {threshold}%: channels dead in k of the {len(baseline)} baseline runs: "
            + ", ".join(f"k={k}: {frequency[k]}" for k in range(1, len(baseline) + 1))
        )
        print(
            f"  dropped (k >= {needed}): {sum(len(c) for c in dropped.values())} channels "
            f"at {len(dropped)} ReLU call sites"
        )
    return dropped, n_channels


def random_channels(dropped, n_channels, seed, threshold):
    """As many channels as `dropped` at each ReLU call site, drawn at random."""
    rng = np.random.default_rng([seed, threshold])
    return {
        key: sorted(
            rng.choice(n_channels[key], size=len(channels), replace=False).tolist()
        )
        for key, channels in dropped.items()
    }


def run_experiment(
    n_runs=N_RUNS,
    n_pruned_runs=N_RUNS,
    num_epochs=NUM_EPOCHS,
    thresholds=THRESHOLDS,
    consensus=CONSENSUS,
    results_dir=RESULTS_DIR,
):
    df = load_rsna_table()

    for seed in range(n_runs):
        run_once(
            "baseline", seed, df, None, results_dir, num_epochs, measure_silent=True
        )

    baseline = load_results("baseline", results_dir)
    masks = {}
    for x in thresholds:
        dropped, n_channels = consensus_dead(baseline, x, consensus)
        if not dropped:
            print("  nothing to drop: skipped")
        elif any(dropped == other for other, _ in masks.values()):
            print("  same channels as a higher threshold: skipped")
        else:
            masks[x] = (dropped, n_channels)

    # Seeds in the outer loop: after k seeds, every threshold has k runs
    for seed in range(n_pruned_runs):
        for x, (dropped, n_channels) in masks.items():
            run_once(f"dead_{x}", seed, df, dropped, results_dir, num_epochs)
            run_once(
                f"random_{x}",
                seed,
                df,
                random_channels(dropped, n_channels, seed, x),
                results_dir,
                num_epochs,
            )

    print(summarize(results_dir))
    print(paired_differences(results_dir))


def thresholds_done(results_dir=RESULTS_DIR):
    """Thresholds x with at least one saved run, from 100 down."""
    return sorted(
        (int(p.name[5:]) for p in Path(results_dir).glob("dead_*")), reverse=True
    )


def summarize(results_dir=RESULTS_DIR):
    """Test AUC of each arm over its runs."""
    arms = ["baseline"] + [
        f"{a}_{x}" for x in thresholds_done(results_dir) for a in ("dead", "random")
    ]
    rows = []
    for arm in arms:
        runs = load_results(arm, results_dir)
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


def paired_differences(results_dir=RESULTS_DIR):
    """Per threshold, test AUC differences between arms over the seeds they
    share (same seed, same test split): mean, std, and number of seeds where
    the first arm is higher."""
    baseline = {
        r["seed"]: r["test"]["auc"] for r in load_results("baseline", results_dir)
    }
    rows = []
    for x in thresholds_done(results_dir):
        dead = {
            r["seed"]: r["test"]["auc"] for r in load_results(f"dead_{x}", results_dir)
        }
        rand = {
            r["seed"]: r["test"]["auc"]
            for r in load_results(f"random_{x}", results_dir)
        }
        row = {"x (%)": x}
        for name, a, b in (
            ("dead - baseline", dead, baseline),
            ("random - baseline", rand, baseline),
            ("dead - random", dead, rand),
        ):
            seeds = sorted(a.keys() & b.keys())
            diff = np.array([a[s] - b[s] for s in seeds])
            row[f"{name} mean"] = diff.mean() if len(diff) else np.nan
            row[f"{name} std"] = diff.std(ddof=1) if len(diff) > 1 else np.nan
            row[f"{name} wins"] = f"{int((diff > 0).sum())}/{len(diff)}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("x (%)").round(4)


def dropped_table(thresholds=THRESHOLDS, consensus=CONSENSUS, results_dir=RESULTS_DIR):
    """Number of channels dropped at each ReLU call site, for each threshold."""
    baseline = load_results("baseline", results_dir)
    table = {}
    for x in thresholds:
        dropped, n_channels = consensus_dead(baseline, x, consensus, verbose=False)
        table[f"x={x}%"] = {key: len(c) for key, c in dropped.items()}
    df = (
        pd.DataFrame(table)
        .reindex(list(n_channels))
        .dropna(how="all")
        .fillna(0)
        .astype(int)
    )
    df.insert(0, "channels", [n_channels[key] for key in df.index])
    df.loc["total"] = df.sum()
    return df


def plot_auc_vs_threshold(results_dir=RESULTS_DIR):
    """Test AUC (mean ± std over runs) of the dead and random arms against x,
    with the baseline as a band; and the paired difference dead - random."""
    xs = thresholds_done(results_dir)
    baseline = np.array(
        [r["test"]["auc"] for r in load_results("baseline", results_dir)]
    )
    diffs = paired_differences(results_dir)
    labels = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].axhspan(
        baseline.mean() - baseline.std(),
        baseline.mean() + baseline.std(),
        color=ARM_COLORS["baseline"],
        alpha=0.2,
    )
    axes[0].axhline(baseline.mean(), color=ARM_COLORS["baseline"], label="baseline")
    for arm, offset in (("dead", -0.15), ("random", 0.15)):
        means, stds = [], []
        for x in xs:
            aucs = np.array(
                [r["test"]["auc"] for r in load_results(f"{arm}_{x}", results_dir)]
            )
            means.append(aucs.mean())
            stds.append(aucs.std())
        axes[0].errorbar(
            np.arange(len(xs)) + offset,
            means,
            yerr=stds,
            fmt="o",
            color=ARM_COLORS[arm],
            capsize=3,
            label=arm,
        )
    axes[0].set_ylabel("Test AUC")
    axes[0].legend()

    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].errorbar(
        np.arange(len(xs)),
        diffs["dead - random mean"],
        yerr=diffs["dead - random std"],
        fmt="o",
        color="black",
        capsize=3,
    )
    axes[1].set_ylabel("Test AUC, dead - random (paired)")

    for x in xs:
        n = sum(
            len(c)
            for c in load_results(f"dead_{x}", results_dir)[0]["dropped"].values()
        )
        labels.append(f"{x}%\n({n} ch.)")
    for ax in axes:
        ax.set_xticks(np.arange(len(xs)))
        ax.set_xticklabels(labels)
        ax.set_xlabel(
            "x: silent on at least x% of validation images (channels dropped)"
        )
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_learning_curves(threshold, results_dir=RESULTS_DIR):
    """For one threshold x, mean ± std over runs of the baseline, dead_x and
    random_x arms: weighted loss, loss on positives and AUC, on the training
    (dashed) and validation (solid) splits."""
    panels = [
        ("loss", "Loss (weighted BCE)"),
        ("loss_pos", "Loss on positives"),
        ("auc", "AUC"),
    ]
    arms = {
        "baseline": "baseline",
        "dead": f"dead_{threshold}",
        "random": f"random_{threshold}",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for (metric, title), ax in zip(panels, axes):
        for kind, arm in arms.items():
            runs = load_results(arm, results_dir)
            if not runs:
                continue
            for split, style in (("train", "--"), ("val", "-")):
                curves = np.array(
                    [[h[split][metric] for h in r["history"]] for r in runs]
                )
                epochs = np.arange(1, curves.shape[1] + 1)
                mean, std = curves.mean(axis=0), curves.std(axis=0)
                ax.plot(
                    epochs,
                    mean,
                    style,
                    color=ARM_COLORS[kind],
                    label=f"{arm} ({split})",
                )
                ax.fill_between(
                    epochs, mean - std, mean + std, color=ARM_COLORS[kind], alpha=0.15
                )
        ax.set_title(title)
        ax.set_xlabel("Epoch")

    axes[0].legend(fontsize=8)
    fig.suptitle(f"x = {threshold}%")
    fig.tight_layout()
    plt.close(fig)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=N_RUNS, help="baseline runs")
    parser.add_argument(
        "--pruned-runs",
        type=int,
        default=None,
        help="runs per dead/random arm (default: --runs)",
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--thresholds", type=int, nargs="+", default=list(THRESHOLDS))
    parser.add_argument("--consensus", type=float, default=CONSENSUS)
    parser.add_argument("--results", default=RESULTS_DIR)
    args = parser.parse_args()
    run_experiment(
        args.runs,
        args.pruned_runs or args.runs,
        args.epochs,
        args.thresholds,
        args.consensus,
        args.results,
    )


def dead_weights(model, dropped):
    """Parameters of a torchvision ResNet that no longer affect the output when
    the channels in `dropped` ({ReLU key: [channels]}) are zeroed, each counted
    once. Returns (n_dead, n_total)."""
    dead = {
        n: torch.zeros_like(p, dtype=torch.bool) for n, p in model.named_parameters()
    }
    fc = next(
        f"fc.{n}".rstrip(".")
        for n, m in model.fc.named_modules()
        if isinstance(m, nn.Linear)
    )
    blocks = [
        f"layer{i}.{j}"
        for i in range(1, 5)
        for j in range(len(getattr(model, f"layer{i}")))
    ]
    has_ds = {b: model.get_submodule(b).downsample is not None for b in blocks}

    def outputs(layer, ch):  # filter / BN entries producing channel ch
        for p in ("weight", "bias"):
            if f"{layer}.{p}" in dead:
                dead[f"{layer}.{p}"][ch] = True

    def inputs(layer, ch):  # weights reading channel ch
        dead[f"{layer}.weight"][:, ch] = True

    def readers(k, ch):  # consumers of residual-stream channel ch entering block k
        if k == len(blocks):
            inputs(fc, ch)
        else:
            inputs(f"{blocks[k]}.conv1", ch)
            if has_ds[blocks[k]]:
                inputs(f"{blocks[k]}.downsample.0", ch)

    for key, channels in dropped.items():
        site, call = key.split("#")
        ch = torch.as_tensor(channels, dtype=torch.long)
        if site == "relu":  # stem
            outputs("conv1", ch)
            outputs("bn1", ch)
            readers(0, ch)
            continue
        b = site.removesuffix(".relu")
        if call == "1":
            outputs(f"{b}.conv1", ch)
            outputs(f"{b}.bn1", ch)
            inputs(f"{b}.conv2", ch)
        elif call == "2":
            outputs(f"{b}.conv2", ch)
            outputs(f"{b}.bn2", ch)
            inputs(f"{b}.conv3", ch)
        else:  # block output, after the add
            outputs(f"{b}.conv3", ch)
            outputs(f"{b}.bn3", ch)
            if has_ds[b]:
                outputs(f"{b}.downsample.0", ch)
                outputs(f"{b}.downsample.1", ch)
            readers(blocks.index(b) + 1, ch)

    return sum(int(m.sum()) for m in dead.values()), sum(
        m.numel() for m in dead.values()
    )
