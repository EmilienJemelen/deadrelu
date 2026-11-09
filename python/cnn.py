"""
SmallCNN model definition, CIFAR-10 binary data loading, and
training/loading utilities.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from torch.optim import lr_scheduler
from tqdm import tqdm

CLASS_A = 3   # cat
CLASS_B = 5   # dog

BATCH_SIZE = 64
NUM_EPOCHS = 10
LR = 1e-4
N_test = 1000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, 4, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(20, 32, 4, padding=1)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(32 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def filter_two_classes(dataset, class_a, class_b):
    """
    Keep only the examples belonging to class_a or class_b,
    and relabel: class_a → 0, class_b → 1
    """
    indices = [i for i, (_, label) in enumerate(dataset)
               if label == class_a or label == class_b]
    subset = Subset(dataset, indices)

    class ThreeSubset(torch.utils.data.Dataset):
        def __init__(self, subset, ca, cb):
            self.subset = subset
            self.ca = ca
            self.cb = cb

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img, label = self.subset[idx]
            new_label = 0 if label == self.ca else 1
            return img, new_label

    return ThreeSubset(subset, class_a, class_b)


def _build_loaders(batch_size=BATCH_SIZE):
    """Downloads CIFAR-10 (if needed) and returns (train_loader, val_loader)
    filtered to the two binary classes (cats vs. dogs)."""
    transform = transforms.Compose([
        transforms.ToTensor(),  # Convert image (= pixel array [0:255]) to tensor [0:1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Center values around 0, i.e. [-1:1], for more stable training
    ])

    train_full = torchvision.datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform)
    test_full  = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    train_dataset = filter_two_classes(train_full, CLASS_A, CLASS_B)
    test_dataset  = filter_two_classes(test_full,  CLASS_A, CLASS_B)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Training examples: {len(train_dataset)}")
    print(f"Test examples    : {len(test_dataset)}")

    return train_loader, val_loader


def get_cifar_10(batch_size=BATCH_SIZE):
    """Returns the DataLoader used for visualization (test split,
    filtered to cats vs. dogs)."""
    _, val_loader = _build_loaders(batch_size)
    return val_loader


def train_cnn(train_loader, val_loader, num_epochs=NUM_EPOCHS, lr=LR):
    """Trains a SmallCNN from scratch and returns it."""
    cnn = SmallCNN().to(device)
    print(cnn)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(cnn.parameters(), lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2)

    for epoch in range(num_epochs):
        cnn.train()
        running_loss = 0
        correct = 0
        total   = 0

        print(f"\nTRAINING EPOCH", epoch)
        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = cnn(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
        print(f"Train Accuracy: {100 * correct / total:.2f}%")

        cnn.eval()
        correct = 0
        total   = 0
        print("TESTING")
        c = 0
        with torch.no_grad():
            for images, labels in val_loader:
                if c == N_test:
                    break
                images, labels = images.to(device), labels.to(device)
                outputs = cnn(images)
                _, predicted = torch.max(outputs, 1)
                total   += labels.size(0)
                correct += (predicted == labels).sum().item()
                c += 1

        print(f"Test Accuracy: {100 * correct / total:.2f}%")
        scheduler.step(100 * correct / total)

    print("\nTraining complete")
    return cnn


def load_cnn(weights, train_loader=None, val_loader=None):
    """
    Loads a SmallCNN from `weights` if that file already exists.
    Otherwise, trains a new one from scratch (downloading CIFAR-10 if
    needed) and saves the result to `weights`.
    """
    if os.path.exists(weights):
        cnn = SmallCNN().to(device)
        cnn.load_state_dict(torch.load(weights, map_location=device))
        cnn.eval()
        print(f"Loaded weights from {weights}")
        return cnn

    if train_loader is None or val_loader is None:
        train_loader, val_loader = _build_loaders()

    cnn = train_cnn(train_loader, val_loader)

    weights_dir = os.path.dirname(weights)
    if weights_dir:
        os.makedirs(weights_dir, exist_ok=True)
    torch.save(cnn.state_dict(), weights)
    print(f"Weights saved to {weights}")

    return cnn
