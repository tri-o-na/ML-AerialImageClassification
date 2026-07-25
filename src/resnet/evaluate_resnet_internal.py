from pathlib import Path
import sys

import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataset import AerialDataset, TRAIN_DIR, get_transforms, CLASSES
from src.model import ResNet18Classifier


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple Silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def plot_training_curves(history_path, reports_dir):
    history = pd.read_csv(history_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["val_loss"], label="Val")
    axes[0].set_title("resnet — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_acc"], label="Train")
    axes[1].plot(history["epoch"], history["val_acc"], label="Val")
    axes[1].set_title("resnet — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()

    output_path = reports_dir / "resnet_curves.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved training curves to: {output_path}")


def plot_confusion_matrix(y_true, y_pred, reports_dir):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("resnet — Confusion Matrix")

    fig.tight_layout()

    output_path = reports_dir / "resnet_confusion_matrix.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved confusion matrix to: {output_path}")


def main():
    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {CLASSES}")

    reports_dir = PROJECT_ROOT / "reports" / "resnet"
    reports_dir.mkdir(parents=True, exist_ok=True)

    history_path = reports_dir / "training_history.csv"

    if not history_path.exists():
        raise FileNotFoundError(f"Training history not found: {history_path}")

    plot_training_curves(history_path, reports_dir)

    # Use set 27 only.
    # This recreates the same 80/20 internal validation split used during training.
    full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(train=False, image_size=224)
    )

    print(f"Total images found: {len(full_dataset)}")

    train_size = int(0.8 * len(full_dataset))

    indices = torch.randperm(
        len(full_dataset),
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    val_indices = indices[train_size:]
    internal_val_dataset = Subset(full_dataset, val_indices)

    print(f"Internal validation images: {len(internal_val_dataset)}")

    internal_val_loader = DataLoader(
        internal_val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    model_path = PROJECT_ROOT / "models" / "resnet18_best.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run python src/resnet/train_resnet.py first."
        )

    model = ResNet18Classifier(num_classes=4).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in internal_val_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1).cpu().tolist()

            y_pred.extend(predictions)
            y_true.extend(labels.tolist())

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        digits=4
    )

    print(report)

    metrics_path = reports_dir / "internal_metrics.txt"

    with open(metrics_path, "w") as f:
        f.write("ResNet-18 Internal Validation Results\n")
        f.write("======================================\n\n")
        f.write(report)

    print(f"Saved metrics to: {metrics_path}")

    plot_confusion_matrix(y_true, y_pred, reports_dir)


if __name__ == "__main__":
    main()
