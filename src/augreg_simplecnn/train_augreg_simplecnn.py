"""Training script for an augmentation/regularization-focused SimpleCNN variant.

Usage:
    python src/augreg_simplecnn/train_augreg_simplecnn.py
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dataset import AerialDataset, CLASSES, TRAIN_DIR, get_transforms
from model import RegularizedSimpleCNN


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_dataloaders(batch_size: int, val_split: float = 0.2, image_size: int = 224):
    full_dataset = AerialDataset(TRAIN_DIR, transform=None)
    n_total = len(full_dataset)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val

    train_subset, val_subset = random_split(
        full_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_dataset = AerialDataset(TRAIN_DIR, transform=get_transforms(train=True, image_size=image_size))
    val_dataset = AerialDataset(TRAIN_DIR, transform=get_transforms(train=False, image_size=image_size))

    train_loader = DataLoader(
        torch.utils.data.Subset(train_dataset, train_subset.indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(val_dataset, val_subset.indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, leave=False, desc="  train"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return running_loss / total, correct / total, all_preds, all_labels


def plot_curves(history, model_name, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title(f"{model_name} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Val")
    axes[1].set_title(f"{model_name} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    out_path = out_dir / f"{model_name}_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved training curves → {out_path}")


def plot_confusion_matrix(labels, preds, model_name, out_dir):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} — Confusion Matrix")
    fig.tight_layout()
    out_path = out_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion matrix  → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train an augmentation/regularization-focused CNN")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Model  : RegularizedSimpleCNN")

    models_dir = PROJECT_ROOT / "models" / "augreg_simplecnn"
    reports_dir = PROJECT_ROOT / "reports" / "augreg_simplecnn"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size,
        val_split=args.val_split,
        image_size=args.image_size,
    )
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = RegularizedSimpleCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    csv_path = reports_dir / "training_history.csv"

    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        print(f"  Created training history CSV → {csv_path}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])

        print(f"Epoch {epoch:>3}/{args.epochs} | train loss {train_loss:.4f}  acc {train_acc:.4f} | val loss {val_loss:.4f}  acc {val_acc:.4f}")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_without_improvement = 0
            print(f"  ✓ New best val loss {best_val_loss:.4f} / val acc {best_val_acc:.4f}")
        else:
            epochs_without_improvement += 1
            print(f"  • No improvement for {epochs_without_improvement} epoch(s); patience={args.patience}")

        if epochs_without_improvement >= args.patience:
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")

    print("\n--- Final evaluation on internal val split ---")
    _, final_acc, all_preds, all_labels = evaluate(model, val_loader, criterion, device)

    print(f"Val accuracy : {final_acc:.4f}\n")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    metrics_path = reports_dir / "metrics.txt"
    with open(metrics_path, "w") as f:
        f.write("RegularizedSimpleCNN — Final Validation Results\n")
        f.write(f"{'=' * 40}\n")
        f.write(f"Best Val Accuracy: {final_acc:.4f}\n\n")
        f.write(classification_report(all_labels, all_preds, target_names=CLASSES))

    print(f"  Saved metrics TXT       → {metrics_path}")
    plot_curves(history, "augreg_simplecnn", reports_dir)
    plot_confusion_matrix(all_labels, all_preds, "augreg_simplecnn", reports_dir)


if __name__ == "__main__":
    main()
