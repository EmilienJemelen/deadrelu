"""ResNet on RSNA screening mammography (cancer vs. no cancer): data, fine-tuning and loading."""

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
PNG_DATASETS = {256: "theoviel/rsna-breast-cancer-256-pngs", 512: "theoviel/rsna-breast-cancer-512-pngs"}
IMG_SIZE = 256
DATA_ROOT = "./data/rsna"

ARCH = "resnet50"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 1e-4
NUM_WORKERS = 2
VAL_FRACTION = 0.20
TEST_FRACTION = 0.20
NEG_FRACTION = 1.0
SEED = 0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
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
    """Mammograms (PNG files) with their cancer label (0/1)."""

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


def download_rsna(img_size=IMG_SIZE, root=DATA_ROOT):
    """Downloads once, with the Kaggle API, the resized RSNA PNGs and the competition's train.csv into root.
    Returns (image_root, csv_path)."""
    root = Path(root)
    image_root = root / f"pngs_{img_size}"
    csv_path = root / "train.csv"

    if not (image_root / ".complete").exists():
        print(f"Downloading {PNG_DATASETS[img_size]} to {image_root} ...")
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(PNG_DATASETS[img_size], path=str(image_root), unzip=True, quiet=False)
        (image_root / ".complete").touch()

    if not csv_path.exists():
        bundled = next(image_root.rglob("train.csv"), None)
        if bundled is not None:
            shutil.copy(bundled, csv_path)
        else:
            print(f"Downloading train.csv from the {COMPETITION} competition ...")
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            api.competition_download_file(COMPETITION, "train.csv", path=str(root), quiet=False)
            zipped = root / "train.csv.zip"
            if zipped.exists():
                with zipfile.ZipFile(zipped) as z:
                    z.extractall(root)
                zipped.unlink()
    return image_root, csv_path


def load_rsna_table(img_size=IMG_SIZE, neg_fraction=NEG_FRACTION):
    """One row per image: path, cancer label, split (train/val/test, by patient)."""
    image_root, csv_path = download_rsna(img_size)
    df = pd.read_csv(csv_path)
    df["split"] = _split_patients(df)

    paths = {p.stem: str(p) for p in image_root.rglob("*.png")}
    df["path"] = (df["patient_id"].astype(str) + "_" + df["image_id"].astype(str)).map(paths)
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


def _split_patients(df, seed=SEED):
    """Split of each image: patients are shuffled, separately with and without a cancer, and the first
    TEST_FRACTION go to test, the next VAL_FRACTION to val, the rest to train."""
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
    """Keeps every patient with a cancer and a random fraction of the others."""
    if fraction >= 1:
        return df
    has_cancer = df.groupby("patient_id")["cancer"].transform("max")
    negative_ids = np.sort(df.loc[has_cancer == 0, "patient_id"].unique())
    rng = np.random.default_rng(seed + 1)
    kept = rng.choice(negative_ids, size=round(len(negative_ids) * fraction), replace=False)
    return df[(has_cancer == 1) | df["patient_id"].isin(kept)]


def rsna_loader(df, split, train=False, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """DataLoader of one split of the table: augmented and shuffled if train, else in order."""
    part = df[df["split"] == split]
    dataset = MammoDataset(part["path"], part["cancer"], TRAIN_TRANSFORM if train else EVAL_TRANSFORM)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers, persistent_workers=num_workers > 0
    )


def get_rsna(split="test", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """DataLoader of one split, in order (e.g. the test split of the visualization)."""
    return rsna_loader(load_rsna_table(), split, False, batch_size, num_workers)


def build_resnet(arch=ARCH, pretrained=True):
    """torchvision ResNet (ImageNet weights if pretrained) with a single-logit head."""
    model = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def run_epoch(model, loader, pos_weight, optimizer=None):
    """
    One pass over loader, training if an optimizer is given, with the binary cross-entropy of positives weighted by
    pos_weight. Returns the weighted loss, the unweighted loss of the positives and of the negatives, and the ROC AUC
    (Mann-Whitney, ties not averaged).
    """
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
            weighted = raw * (1 + (pos_weight - 1) * labels)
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

    scores, targets = torch.cat(scores), torch.cat(targets)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[scores.argsort()] = torch.arange(1, n + 1, dtype=torch.float64)
    auc = float("nan")
    if 0 < n_pos < n:
        auc = ((ranks[targets == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))).item()
    return {
        "loss": loss_sum / n,
        "loss_pos": loss_pos_sum / max(n_pos, 1),
        "loss_neg": loss_neg_sum / max(n - n_pos, 1),
        "auc": auc,
    }


def train_resnet(train_loader, val_loader, weights, num_epochs=NUM_EPOCHS, lr=LR, balance=True):
    """
    Fine-tunes an ImageNet-pretrained ResNet (Adam, learning rate divided by 10 when the validation loss stalls for 2
    epochs), positives weighted by the negative/positive ratio of the training split if balance. Saves the weights
    of the lowest validation loss to weights, the per-epoch history next to them, and returns that model.
    """
    model = build_resnet().to(device)
    labels = torch.tensor(train_loader.dataset.labels, dtype=torch.float32)
    pos_weight = ((1 - labels).sum() / labels.sum()).item() if balance else 1.0
    print(f"pos_weight = {pos_weight:.1f}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)

    if os.path.dirname(weights):
        os.makedirs(os.path.dirname(weights), exist_ok=True)
    partial = weights + ".partial"
    best_loss, best_epoch, history = float("inf"), None, []
    for epoch in range(num_epochs):
        print(f"\nEPOCH {epoch + 1}/{num_epochs}")
        train = run_epoch(model, train_loader, pos_weight, optimizer)
        val = run_epoch(model, val_loader, pos_weight)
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
    print(f"\nTraining complete: best epoch {best_epoch} (val loss {best_loss:.4f}), " f"weights saved to {weights}")
    return model


def load_resnet(weights, train_loader=None, val_loader=None):
    """Loads the ResNet from the weights file if it exists, else downloads the data if needed, fine-tunes one and
    saves it there."""
    if os.path.exists(weights):
        model = build_resnet(pretrained=False).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        model.eval()
        print(f"Loaded weights from {weights}")
        return model

    if train_loader is None or val_loader is None:
        df = load_rsna_table()
        train_loader, val_loader = rsna_loader(df, "train", train=True), rsna_loader(df, "val")
    return train_resnet(train_loader, val_loader, weights)


if __name__ == "__main__":
    load_resnet(weights="models_weights/resnet50_rsna.pth")
