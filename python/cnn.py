"""SmallCNN on CIFAR-10 cats vs. dogs: model, data, training and loading."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

CLASS_A = 3  # cat, label 0
CLASS_B = 5  # dog, label 1
LABELS = {CLASS_A: 0, CLASS_B: 1}
BATCH_SIZE = 64
NUM_EPOCHS = 10
LR = 1e-4
N_test = 1000
NUM_WORKERS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, 4, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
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


def cifar_split(train):
    """The CIFAR-10 training or test split (downloaded if needed), restricted to CLASS_A and CLASS_B relabelled 0 and 1."""
    full = torchvision.datasets.CIFAR10(
        root="./data", train=train, download=True, transform=TRANSFORM, target_transform=LABELS.get
    )
    return Subset(full, [i for i, label in enumerate(full.targets) if label in LABELS])


def make_loader(dataset, shuffle, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, persistent_workers=num_workers > 0
    )


def get_cifar_10(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """DataLoader of the test split, in order: the data of the visualization."""
    test_dataset = cifar_split(train=False)
    print(f"Test examples    : {len(test_dataset)}")
    return make_loader(test_dataset, False, batch_size, num_workers)


def train_cnn(train_loader, val_loader, num_epochs=NUM_EPOCHS, lr=LR):
    """Trains a SmallCNN from scratch (cross-entropy, Adam, learning rate divided by 10 when the accuracy on
    val_loader stalls for 2 epochs) and returns it."""
    cnn = SmallCNN().to(device)
    print(cnn)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(cnn.parameters(), lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=2)

    for epoch in range(num_epochs):
        cnn.train()
        running_loss = correct = total = 0
        print("\nTRAINING EPOCH", epoch)
        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = cnn(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            total += labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
        print(f"Train Accuracy: {100 * correct / total:.2f}%")

        cnn.eval()
        correct = total = 0
        print("TESTING")
        with torch.no_grad():
            for batch, (images, labels) in enumerate(val_loader):
                if batch == N_test:
                    break
                images, labels = images.to(device), labels.to(device)
                total += labels.size(0)
                correct += (cnn(images).argmax(1) == labels).sum().item()
        print(f"Test Accuracy: {100 * correct / total:.2f}%")
        scheduler.step(100 * correct / total)

    print("\nTraining complete")
    return cnn


def load_cnn(weights, train_loader=None, val_loader=None):
    """Loads a SmallCNN from the weights file if it exists, else trains one (on the training split, the test split
    as validation) and saves it there."""
    if os.path.exists(weights):
        cnn = SmallCNN().to(device)
        cnn.load_state_dict(torch.load(weights, map_location=device))
        cnn.eval()
        print(f"Loaded weights from {weights}")
        return cnn

    if train_loader is None or val_loader is None:
        train_dataset, test_dataset = cifar_split(train=True), cifar_split(train=False)
        train_loader = make_loader(train_dataset, True)
        val_loader = make_loader(test_dataset, False)
        print(f"Training examples: {len(train_dataset)}")
        print(f"Test examples    : {len(test_dataset)}")

    cnn = train_cnn(train_loader, val_loader)
    if os.path.dirname(weights):
        os.makedirs(os.path.dirname(weights), exist_ok=True)
    torch.save(cnn.state_dict(), weights)
    print(f"Weights saved to {weights}")
    return cnn
