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
from src.model import EfficientNetB0Classifier


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple Silicon GPU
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

    model_path = PROJECT_ROOT / "models" / "efficientnet_b0_best.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run python src/efficientnet/train_efficientnet.py first."
        )

    model = EfficientNetB0Classifier(num_classes=4).to(device)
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

    reports_dir = PROJECT_ROOT / "reports" / "efficientnet"
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = reports_dir / "internal_metrics.txt"

    with open(metrics_path, "w") as f:
        f.write("EfficientNet-B0 Internal Validation Results\n")
        f.write("==========================================\n\n")
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    display.plot(xticks_rotation=45)
    plt.title("EfficientNet-B0 Internal Validation Confusion Matrix")
    plt.tight_layout()

    cm_path = reports_dir / "internal_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()