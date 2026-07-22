"""Internal-validation evaluation for the ViT-B/16 approach (Approach 4).

Recreates the SAME 80/20 internal split (torch.randperm, seed=42) used during
training and in the EfficientNet approach, loads the best saved checkpoint,
and writes a classification report + confusion matrix to reports/vit/.

This evaluates on the internal split of set 27 only. val 27 stays untouched
until the final evaluation stage.

Usage:
    python src/vit/evaluate_vit_internal.py
"""

from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataset import AerialDataset, TRAIN_DIR, get_transforms, CLASSES
from src.model import ViTClassifier

IMAGE_SIZE = 224
BATCH_SIZE = 16
SEED = 42


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {CLASSES}")

    # Use set 27 only.
    # This recreates the same 80/20 internal validation split used during training.
    full_dataset = AerialDataset(
        TRAIN_DIR,
        transform=get_transforms(train=False, image_size=IMAGE_SIZE)
    )

    print(f"Total images found: {len(full_dataset)}")

    train_size = int(0.8 * len(full_dataset))

    indices = torch.randperm(
        len(full_dataset),
        generator=torch.Generator().manual_seed(SEED)
    ).tolist()

    val_indices = indices[train_size:]
    internal_val_dataset = Subset(full_dataset, val_indices)

    print(f"Internal validation images: {len(internal_val_dataset)}")

    internal_val_loader = DataLoader(
        internal_val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model_path = PROJECT_ROOT / "models" / "vit_b16_best.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run python src/vit/train_vit.py first."
        )

    model = ViTClassifier(num_classes=4).to(device)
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

    reports_dir = PROJECT_ROOT / "reports" / "vit"
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = reports_dir / "internal_metrics.txt"

    with open(metrics_path, "w") as f:
        f.write("ViT-B/16 Internal Validation Results\n")
        f.write("==========================================\n\n")
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    display.plot(xticks_rotation=45)
    plt.title("ViT-B/16 Internal Validation Confusion Matrix")
    plt.tight_layout()

    cm_path = reports_dir / "internal_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
