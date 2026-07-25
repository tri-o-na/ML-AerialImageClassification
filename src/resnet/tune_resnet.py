"""Hyper-parameter tuning sweep for the ResNet-18 transfer learning approach.

Compares full fine-tuning vs. frozen-backbone (linear probe) training, and
learning rate sensitivity, on the same internal train/val split used by
train_resnet.py. Writes a per-config training history and a summary
comparison table to reports/resnet/tuning/.
"""

from pathlib import Path
import sys
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataset import AerialDataset, TRAIN_DIR, get_transforms, CLASSES


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(freeze_backbone: bool, num_classes: int = 4):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)  # fc is always trainable

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device, freeze_backbone=False):
    # When the backbone is frozen, keep the whole model in eval() mode so
    # BatchNorm running stats stop updating too (requires_grad=False alone
    # only stops gradient updates to BN's affine weight/bias, not the
    # running_mean/running_var buffers, which update from forward-pass
    # batch statistics whenever the module is in train() mode). fc is a
    # plain nn.Linear with no train/eval-dependent behavior, so this is safe.
    model.eval() if freeze_backbone else model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def run_config(name, freeze_backbone, lr, num_epochs, train_loader, val_loader, device, tuning_dir):
    print(f"\n=== Config: {name} (freeze_backbone={freeze_backbone}, lr={lr}) ===")

    model = build_model(freeze_backbone=freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)

    history = []
    best_val_acc = 0.0
    epoch_reached_99 = None

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, freeze_backbone=freeze_backbone
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"[{name}] Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        if epoch_reached_99 is None and val_acc >= 0.99:
            epoch_reached_99 = epoch + 1

    history_path = tuning_dir / f"{name}_history.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(history)

    return {
        "config": name,
        "freeze_backbone": freeze_backbone,
        "lr": lr,
        "epochs": num_epochs,
        "trainable_params": sum(p.numel() for p in trainable_params),
        "final_train_loss": history[-1]["train_loss"],
        "final_train_acc": history[-1]["train_acc"],
        "best_val_acc": best_val_acc,
        "final_val_loss": history[-1]["val_loss"],
        "epoch_val_acc_reached_99pct": epoch_reached_99 if epoch_reached_99 else "never",
    }


def main():
    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {CLASSES}")

    train_full_dataset = AerialDataset(TRAIN_DIR, transform=get_transforms(train=True, image_size=224))
    val_full_dataset = AerialDataset(TRAIN_DIR, transform=get_transforms(train=False, image_size=224))

    train_size = int(0.8 * len(train_full_dataset))
    indices = torch.randperm(len(train_full_dataset), generator=torch.Generator().manual_seed(42)).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(train_full_dataset, train_indices)
    internal_val_dataset = Subset(val_full_dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    internal_val_loader = DataLoader(internal_val_dataset, batch_size=16, shuffle=False, num_workers=0)

    tuning_dir = PROJECT_ROOT / "reports" / "resnet" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        {"name": "finetune_lr1e-4", "freeze_backbone": False, "lr": 1e-4, "num_epochs": 10},
        {"name": "finetune_lr1e-3", "freeze_backbone": False, "lr": 1e-3, "num_epochs": 10},
        {"name": "frozen_backbone_lr1e-3", "freeze_backbone": True, "lr": 1e-3, "num_epochs": 10},
    ]

    results = []
    for cfg in configs:
        result = run_config(
            name=cfg["name"],
            freeze_backbone=cfg["freeze_backbone"],
            lr=cfg["lr"],
            num_epochs=cfg["num_epochs"],
            train_loader=train_loader,
            val_loader=internal_val_loader,
            device=device,
            tuning_dir=tuning_dir,
        )
        results.append(result)

    summary_path = tuning_dir / "tuning_comparison.csv"
    fieldnames = [
        "config", "freeze_backbone", "lr", "epochs", "trainable_params",
        "final_train_loss", "final_train_acc", "best_val_acc", "final_val_loss",
        "epoch_val_acc_reached_99pct",
    ]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n=== Tuning sweep complete ===")
    for r in results:
        print(r)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
