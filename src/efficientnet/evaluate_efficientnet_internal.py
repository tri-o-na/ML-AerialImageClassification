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
from src.model import EfficientNetB0Classifier


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def plot_training_curves(history_path, reports_dir):
    history = pd.read_csv(history_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss graph
    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        label="Train"
    )

    axes[0].plot(
        history["epoch"],
        history["val_loss"],
        label="Val"
    )

    axes[0].set_title("efficientnet — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Accuracy graph
    axes[1].plot(
        history["epoch"],
        history["train_acc"],
        label="Train"
    )

    axes[1].plot(
        history["epoch"],
        history["val_acc"],
        label="Val"
    )

    axes[1].set_title("efficientnet — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()

    output_path = reports_dir / "efficientnet_curves.png"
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
        cbar=True,
        ax=ax
    )

    ax.set_title("efficientnet — Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    # Keep labels horizontal like SimpleCNN
    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=0,
        ha="center"
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=90,
        va="center"
    )

    fig.tight_layout()

    output_path = reports_dir / "efficientnet_confusion_matrix.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved confusion matrix to: {output_path}")

def main():
    device = get_device()

    print(f"Using device: {device}")
    print(f"Classes: {CLASSES}")

    reports_dir = PROJECT_ROOT / "reports" / "efficientnet"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Generate the loss and accuracy graphs
    history_path = reports_dir / "training_history.csv"

    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_path}"
        )

    plot_training_curves(history_path, reports_dir)

    # Recreate the same internal validation split
    full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(
            train=False,
            image_size=224
        )
    )

    train_size = int(0.8 * len(full_dataset))

    indices = torch.randperm(
        len(full_dataset),
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    val_indices = indices[train_size:]

    internal_val_dataset = Subset(
        full_dataset,
        val_indices
    )

    internal_val_loader = DataLoader(
        internal_val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    # Load EfficientNet model
    model_path = PROJECT_ROOT / "models" / "efficientnet_best.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = EfficientNetB0Classifier(
        num_classes=len(CLASSES)
    ).to(device)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for images, labels in internal_val_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            y_pred.extend(predictions.cpu().tolist())
            y_true.extend(labels.tolist())

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        digits=4
    )

    print(report)

    metrics_path = reports_dir / "internal_metrics.txt"

    with open(metrics_path, "w") as file:
        file.write(
            "EfficientNet-B0 Internal Validation Results\n"
        )
        file.write(
            "==========================================\n\n"
        )
        file.write(report)

    print(f"Saved metrics to: {metrics_path}")

    plot_confusion_matrix(
        y_true,
        y_pred,
        reports_dir
    )


if __name__ == "__main__":
    main()