"""Training script for SimpleCNN (Approach 1 - Custom CNN from scratch).

Usage:
    python src/simplecnn/train_simplecnn.py
    python src/simplecnn/train_simplecnn.py --epochs 50 --lr 1e-3 --batch_size 32
"""

import argparse
import random
import sys
from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dataset import AerialDataset, CLASSES, TRAIN_DIR, HELDOUT_DIR, get_transforms
from model import SimpleCNN


# Seed for reproducibility (42)
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Load data
def get_dataloaders(batch_size: int, val_split: float = 0.2, image_size: int = 224):
    """80/20 stratified-like split of set 27 into train / internal-val."""
    full_dataset = AerialDataset(TRAIN_DIR, transform=None)

    n_total = len(full_dataset)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val

    train_subset, val_subset = random_split(
        full_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_subset.dataset = AerialDataset(TRAIN_DIR, transform=get_transforms(train=True, image_size=image_size))
    val_dataset = AerialDataset(TRAIN_DIR, transform=get_transforms(train=False, image_size=image_size))

    train_loader = DataLoader(
        torch.utils.data.Subset(train_subset.dataset, train_subset.indices),
        batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(val_dataset, val_subset.indices),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True,
    )
    return train_loader, val_loader


# One epoch of training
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


# Evaluation (loss + accuracy)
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


# Plotting helpers
def plot_curves(history: dict, model_name: str, out_dir: Path):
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


def plot_confusion_matrix(labels, preds, model_name: str, out_dir: Path):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} — Confusion Matrix")
    fig.tight_layout()
    out_path = out_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion matrix  → {out_path}")


# Main training loop
def main():
    parser = argparse.ArgumentParser(description="Train SimpleCNN (Approach 1).")
    parser.add_argument("--epochs",     type=int,   default=40)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--image_size", type=int,   default=224)
    parser.add_argument("--val_split",  type=float, default=0.2)
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Model  : SimpleCNN")

    # Directories
    models_dir  = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports" / "simplecnn"
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Data
    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size,
        val_split=args.val_split,
        image_size=args.image_size,
    )
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # Model, loss, optimizer, scheduler
    model = SimpleCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    checkpoint_path = models_dir / "simplecnn_best.pt"
    csv_path = reports_dir / "training_history.csv"

    # Create CSV with header if it doesn't exist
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

        # Append row to CSV
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])

        print(f"Epoch {epoch:>3}/{args.epochs} | "
              f"train loss {train_loss:.4f}  acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f}  acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ New best val acc {best_val_acc:.4f} — saved to {checkpoint_path}")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")

    # Final evaluation on best checkpoint
    print("\n--- Final evaluation on internal val split ---")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    _, final_acc, all_preds, all_labels = evaluate(model, val_loader, criterion, device)

    print(f"Val accuracy : {final_acc:.4f}\n")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    # Save metrics to TXT
    report_str = classification_report(all_labels, all_preds, target_names=CLASSES)
    metrics_path = reports_dir / "metrics.txt"
    with open(metrics_path, "w") as f:
        f.write(f"SimpleCNN — Final Validation Results\n")
        f.write(f"{'='*40}\n")
        f.write(f"Best Val Accuracy: {final_acc:.4f}\n\n")
        f.write(report_str)
    print(f"  Saved metrics TXT       → {metrics_path}")

    # Plots
    plot_curves(history, "simplecnn", reports_dir)
    plot_confusion_matrix(all_labels, all_preds, "simplecnn", reports_dir)


if __name__ == "__main__":
    main()
