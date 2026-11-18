"""
ResNet on the RSNA Screening Mammography Breast Cancer Detection data
(cancer vs. no cancer, ~2% positive images): Kaggle download, patient-level
train/val/test split, fine-tuning with best-weight selection on the
validation loss, and loading utilities.
"""

import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

COMPETITION = "rsna-breast-cancer-detection"
PNG_DATASETS = {
    256: "theoviel/rsna-breast-cancer-256-pngs",
    512: "theoviel/rsna-breast-cancer-512-pngs",
}
IMG_SIZE = 256
DATA_ROOT = "./data/rsna"

ARCH = "resnet50"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 1e-4
NUM_WORKERS = 2
VAL_FRACTION = 0.20
TEST_FRACTION = 0.20
NEG_FRACTION = 1.0  # fraction of cancer-free patients kept (lower it to train faster)
SEED = 0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Grayscale(
            num_output_channels=3
        ),  # ImageNet-pretrained ResNets expect 3 channels
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


class MammoDataset(Dataset):
    """Mammograms (PNG files) with their breast-level cancer label (0/1).
    Defined at module level so DataLoader workers can pickle it on Windows."""

    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            image = self.transform(img)
        return image, torch.tensor(self.labels[idx], dtype=torch.float32)


def _kaggle_api():
    # Importing kaggle authenticates with ~/.kaggle/kaggle.json (or the
    # KAGGLE_USERNAME / KAGGLE_KEY environment variables)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def download_rsna(img_size=IMG_SIZE, root=DATA_ROOT):
    """Downloads (once) the resized RSNA PNGs and the competition's train.csv
    into `root`, and returns (image_root, csv_path)."""
    root = Path(root)
    image_root = root / f"pngs_{img_size}"
    csv_path = root / "train.csv"

    if not (image_root / ".complete").exists():
        print(f"Downloading {PNG_DATASETS[img_size]} to {image_root} ...")
        _kaggle_api().dataset_download_files(
            PNG_DATASETS[img_size], path=str(image_root), unzip=True, quiet=False
        )
        (image_root / ".complete").touch()

    if not csv_path.exists():
        bundled = next(image_root.rglob("train.csv"), None)
        if bundled is not None:
            shutil.copy(bundled, csv_path)
        else:
            print(f"Downloading train.csv from the {COMPETITION} competition ...")
            _kaggle_api().competition_download_file(
                COMPETITION, "train.csv", path=str(root), quiet=False
            )
            zipped = root / "train.csv.zip"
            if zipped.exists():
                with zipfile.ZipFile(zipped) as z:
                    z.extractall(root)
                zipped.unlink()

    return image_root, csv_path


def _split_patients(df, seed=SEED):
    """Patient-level split, stratified on whether the patient has a cancer:
    all images of a patient fall in the same split."""
    rng = np.random.default_rng(seed)
    has_cancer = df.groupby("patient_id")["cancer"].max()
    split = {}
    for label in (0, 1):
        ids = has_cancer.index[has_cancer == label].to_numpy(copy=True)
        rng.shuffle(ids)
        n_test = round(len(ids) * TEST_FRACTION)
        n_val = round(len(ids) * VAL_FRACTION)
        split.update({pid: "test" for pid in ids[:n_test]})
        split.update({pid: "val" for pid in ids[n_test : n_test + n_val]})
        split.update({pid: "train" for pid in ids[n_test + n_val :]})
    return df["patient_id"].map(split)


def _subsample_negatives(df, fraction, seed=SEED):
    """Keeps all patients with a cancer and a fraction of the others.
    Applied after the split, so it never moves a patient between splits."""
    if fraction >= 1:
        return df
    has_cancer = df.groupby("patient_id")["cancer"].transform("max")
    negative_ids = np.sort(df.loc[has_cancer == 0, "patient_id"].unique())
    rng = np.random.default_rng(seed + 1)
    kept = rng.choice(
        negative_ids, size=round(len(negative_ids) * fraction), replace=False
    )
    return df[(has_cancer == 1) | df["patient_id"].isin(kept)]


def load_rsna_table(img_size=IMG_SIZE, neg_fraction=NEG_FRACTION):
    """One row per image: path, cancer label, split (train/val/test)."""
    image_root, csv_path = download_rsna(img_size)
    df = pd.read_csv(csv_path)
    df["split"] = _split_patients(df)

    paths = {p.stem: str(p) for p in image_root.rglob("*.png")}
    df["path"] = (df["patient_id"].astype(str) + "_" + df["image_id"].astype(str)).map(
        paths
    )
    missing = int(df["path"].isna().sum())
    if missing:
        print(f"{missing} images of train.csv not found among the PNGs: dropped")
        df = df.dropna(subset=["path"])

    df = _subsample_negatives(df, neg_fraction)

    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        print(
            f"{split:5s}: {len(part):6d} images, {int(part['cancer'].sum()):4d} positives "
            f"({100 * part['cancer'].mean():.2f}%), {part['patient_id'].nunique()} patients"
        )
    return df


def _make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )


def _build_loaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Returns (train_loader, val_loader)."""
    df = load_rsna_table()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    train_loader = _make_loader(
        MammoDataset(train["path"], train["cancer"], TRAIN_TRANSFORM),
        batch_size,
        True,
        num_workers,
    )
    val_loader = _make_loader(
        MammoDataset(val["path"], val["cancer"], EVAL_TRANSFORM),
        batch_size,
        False,
        num_workers,
    )
    return train_loader, val_loader


def get_rsna(split="test", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Returns the DataLoader of one split (no augmentation, not shuffled),
    e.g. the test split used for visualization."""
    df = load_rsna_table()
    part = df[df["split"] == split]
    return _make_loader(
        MammoDataset(part["path"], part["cancer"], EVAL_TRANSFORM),
        batch_size,
        False,
        num_workers,
    )


def build_resnet(arch=ARCH, pretrained=True):
    """ImageNet-pretrained torchvision ResNet with a single-logit head."""
    model = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def roc_auc(scores, labels):
    """ROC AUC from the Mann-Whitney statistic (ties are not averaged)."""
    n_pos = int(labels.sum().item())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = torch.empty(len(scores), dtype=torch.float64)
    ranks[scores.argsort()] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    return (
        (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    ).item()


def _run_epoch(model, loader, pos_weight, optimizer=None):
    """One pass over `loader`, training if an optimizer is given. Returns the
    weighted loss (the training objective), the unweighted loss of each
    class, and the ROC AUC."""
    training = optimizer is not None
    model.train(training)
    loss_sum = loss_pos_sum = loss_neg_sum = 0.0
    n = n_pos = 0
    scores, targets = [], []

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            logits = model(images).squeeze(1)
            raw = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            weighted = raw * (1 + (pos_weight - 1) * labels)  # = BCE with pos_weight
            if training:
                optimizer.zero_grad()
                weighted.mean().backward()
                optimizer.step()

            loss_sum += weighted.sum().item()
            loss_pos_sum += raw[labels == 1].sum().item()
            loss_neg_sum += raw[labels == 0].sum().item()
            n += len(labels)
            n_pos += int(labels.sum().item())
            scores.append(logits.detach().cpu())
            targets.append(labels.cpu())

    return {
        "loss": loss_sum / n,
        "loss_pos": loss_pos_sum / max(n_pos, 1),
        "loss_neg": loss_neg_sum / max(n - n_pos, 1),
        "auc": roc_auc(torch.cat(scores), torch.cat(targets)),
    }


def train_resnet(
    train_loader, val_loader, weights, num_epochs=NUM_EPOCHS, lr=LR, balance=True
):
    """
    Fine-tunes an ImageNet-pretrained ResNet. With balance=True, positives are
    weighted by the negative/positive ratio of the training split. The weights
    with the lowest validation loss are saved to `weights` (the per-epoch
    history next to them, as JSON) and returned.
    """
    model = build_resnet().to(device)

    labels = torch.tensor(train_loader.dataset.labels, dtype=torch.float32)
    pos_weight = ((1 - labels).sum() / labels.sum()).item() if balance else 1.0
    print(f"pos_weight = {pos_weight:.1f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=2
    )

    weights_dir = os.path.dirname(weights)
    if weights_dir:
        os.makedirs(weights_dir, exist_ok=True)
    partial = (
        weights + ".partial"
    )  # renamed at the end: an interrupted run is not mistaken for a final one

    best_loss, best_epoch, history = float("inf"), None, []
    for epoch in range(num_epochs):
        print(f"\nEPOCH {epoch + 1}/{num_epochs}")
        train = _run_epoch(model, train_loader, pos_weight, optimizer)
        val = _run_epoch(model, val_loader, pos_weight)
        scheduler.step(val["loss"])
        history.append({"epoch": epoch + 1, "train": train, "val": val})

        for name, m in (("Train", train), ("Val", val)):
            print(
                f"{name:5s} loss {m['loss']:.4f} | positives {m['loss_pos']:.4f} "
                f"| negatives {m['loss_neg']:.4f} | AUC {m['auc']:.3f}"
            )

        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch + 1
            torch.save(model.state_dict(), partial)
            print("New best validation loss: weights saved")

    os.replace(partial, weights)
    with open(os.path.splitext(weights)[0] + "_history.json", "w") as f:
        json.dump(history, f, indent=2)

    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    print(
        f"\nTraining complete: best epoch {best_epoch} (val loss {best_loss:.4f}), "
        f"weights saved to {weights}"
    )
    return model


def load_resnet(weights, train_loader=None, val_loader=None):
    """
    Loads the ResNet from `weights` if that file already exists. Otherwise,
    downloads the data if needed, trains a new one and saves the best
    weights (lowest validation loss) to `weights`.
    """
    if os.path.exists(weights):
        model = build_resnet(pretrained=False).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        model.eval()
        print(f"Loaded weights from {weights}")
        return model

    if train_loader is None or val_loader is None:
        train_loader, val_loader = _build_loaders()

    return train_resnet(train_loader, val_loader, weights)


if __name__ == "__main__":
    # From the repo root: python python/mammo.py
    # (the guard is required on Windows, where DataLoader workers re-import this file)
    load_resnet(weights="models_weights/resnet50_rsna.pth")
