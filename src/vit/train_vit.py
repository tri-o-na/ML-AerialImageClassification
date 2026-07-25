"""Training script for ViT-B/16 (Approach 4 - Vision Transformer).

Fine-tunes a pretrained ViT-B/16 on set 27 using the SAME 80/20 internal
split (torch.randperm, seed=42) as the EfficientNet approach, so the internal
validation numbers are directly comparable across approaches.

val 27 is NOT touched here - it is reserved for final evaluation.

Usage:
    python src/vit/train_vit.py
"""

from pathlib import Path
import sys
import csv

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Subset

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataset import AerialDataset, TRAIN_DIR, get_transforms, CLASSES
from src.model import ViTClassifier

# ---- Config (edit here to tune) ----
IMAGE_SIZE = 224          # ViT-B/16 expects 224x224
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4      # AdamW; ViT fine-tuning is sensitive, keep it low
WEIGHT_DECAY = 1e-4
SEED = 42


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
    all_preds = []
    all_labels = []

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

            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy, all_preds, all_labels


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
    print(f"  Saved training curves -> {out_path}")


def plot_confusion_matrix(labels, preds, model_name, out_dir):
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
    print(f"  Saved confusion matrix  -> {out_path}")


def main():
    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {CLASSES}")

    # Use set 27 only.
    # Do not use val 27 here because it is reserved for final evaluation.
    train_full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(train=True, image_size=IMAGE_SIZE)
    )

    val_full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(train=False, image_size=IMAGE_SIZE)
    )

    print(f"Total images found: {len(train_full_dataset)}")

    train_size = int(0.8 * len(train_full_dataset))

    # Identical split to src/efficientnet/train_efficientnet.py (seed=42).
    indices = torch.randperm(
        len(train_full_dataset),
        generator=torch.Generator().manual_seed(SEED)
    ).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(train_full_dataset, train_indices)
    internal_val_dataset = Subset(val_full_dataset, val_indices)

    print(f"Training images: {len(train_dataset)}")
    print(f"Internal validation images: {len(internal_val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    internal_val_loader = DataLoader(
        internal_val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = ViTClassifier(num_classes=4).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_acc = 0.0

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    best_model_path = models_dir / "vit_b16_best.pt"

    reports_dir = PROJECT_ROOT / "reports" / "vit"
    reports_dir.mkdir(parents=True, exist_ok=True)

    history_path = reports_dir / "training_history.csv"

    history = []

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, _, _ = evaluate(
            model, internal_val_loader, criterion, device
        )

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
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

    # Final evaluation on the best checkpoint, for the report figures.
    print("\n--- Final evaluation on internal val split ---")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    _, final_acc, all_preds, all_labels = evaluate(
        model, internal_val_loader, criterion, device
    )
    print(f"Val accuracy : {final_acc:.4f}")

    history_dict = {
        "train_loss": [row["train_loss"] for row in history],
        "train_acc": [row["train_acc"] for row in history],
        "val_loss": [row["val_loss"] for row in history],
        "val_acc": [row["val_acc"] for row in history],
    }
    plot_curves(history_dict, "vit", reports_dir)
    plot_confusion_matrix(all_labels, all_preds, "vit", reports_dir)


if __name__ == "__main__":
    main()
