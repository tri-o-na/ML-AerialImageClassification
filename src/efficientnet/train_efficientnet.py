from pathlib import Path
import sys
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataset import AerialDataset, TRAIN_DIR, get_transforms, CLASSES
from src.model import EfficientNetB0Classifier


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps") 
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_history_csv(history, history_path):
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(history)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def main():
    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {CLASSES}")

    # Use set 27 only.
    # Do not use val 27 here because it is reserved for final evaluation.
    train_full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(train=True, image_size=224)
    )

    val_full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(train=False, image_size=224)
    )

    print(f"Total images found: {len(train_full_dataset)}")

    train_size = int(0.8 * len(train_full_dataset))

    indices = torch.randperm(
        len(train_full_dataset),
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(train_full_dataset, train_indices)
    internal_val_dataset = Subset(val_full_dataset, val_indices)

    print(f"Training images: {len(train_dataset)}")
    print(f"Internal validation images: {len(internal_val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )

    internal_val_loader = DataLoader(
        internal_val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    model = EfficientNetB0Classifier(num_classes=4).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 10
    best_val_acc = 0.0

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    best_model_path = models_dir / "efficientnet_b0_best.pt"

    reports_dir = PROJECT_ROOT / "reports" / "efficientnet"
    reports_dir.mkdir(parents=True, exist_ok=True)

    history_path = reports_dir / "training_history.csv"

    history = []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = evaluate(
            model, internal_val_loader, criterion, device
        )

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        save_history_csv(history, history_path)
        print(f"Updated training history: {history_path}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved new best model to {best_model_path}")

    print("Training complete.")
    print(f"Best internal validation accuracy: {best_val_acc:.4f}")
    print(f"Final training history saved to: {history_path}")


if __name__ == "__main__":
    main()