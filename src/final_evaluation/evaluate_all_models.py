from pathlib import Path
import csv
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    AerialDataset,
    CLASSES,
    HELDOUT_DIR,
    get_transforms,
)
from src.model import (
    SimpleCNN,
    RegularizedSimpleCNN,
    ResNet18Classifier,
    EfficientNetB0Classifier,
    ViTClassifier,
)


MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "final_comparison"

IMAGE_SIZE = 224
BATCH_SIZE = 16


MODEL_CONFIGS = {
    "SimpleCNN": {
        "constructor": lambda: SimpleCNN(num_classes=len(CLASSES)),
        "checkpoint": MODELS_DIR / "simplecnn_best.pt",
    },
    "RegularizedSimpleCNN": {
        "constructor": lambda: RegularizedSimpleCNN(
            num_classes=len(CLASSES),
            dropout=0.35,
        ),
        "checkpoint": MODELS_DIR / "augreg_best.pt",
    },
    "ResNet18": {
        "constructor": lambda: ResNet18Classifier(
            num_classes=len(CLASSES)
        ),
        "checkpoint": MODELS_DIR / "resnet18_best.pt",
    },
    "EfficientNetB0": {
        "constructor": lambda: EfficientNetB0Classifier(
            num_classes=len(CLASSES)
        ),
        "checkpoint": MODELS_DIR / "efficientnet_best.pt",
    },
    "ViT-B16": {
        "constructor": lambda: ViTClassifier(
            num_classes=len(CLASSES)
        ),
        "checkpoint": MODELS_DIR / "vit_b16_best.pt",
    },
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_model(config: dict, device: torch.device) -> torch.nn.Module:
    checkpoint_path = config["checkpoint"]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = config["constructor"]()

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
):
    all_labels = []
    all_predictions = []
    all_probabilities = []

    start_time = time.perf_counter()

    for images, labels in loader:
        images = images.to(device)

        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        predictions = probabilities.argmax(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())
        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )

    elapsed_seconds = time.perf_counter() - start_time

    return (
        np.asarray(all_labels),
        np.asarray(all_predictions),
        np.asarray(all_probabilities),
        elapsed_seconds,
    )


def save_confusion_matrix(
    labels,
    predictions,
    model_name: str,
):
    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(CLASSES))),
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES,
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title(f"{model_name} – Held-Out Confusion Matrix")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "confusion_matrices"
        / f"{model_name.lower().replace('-', '_')}.png"
    )
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_classification_report(
    labels,
    predictions,
    model_name: str,
):
    report = classification_report(
        labels,
        predictions,
        target_names=CLASSES,
        digits=4,
        zero_division=0,
    )

    output_path = (
        OUTPUT_DIR
        / "classification_reports"
        / f"{model_name.lower().replace('-', '_')}.txt"
    )

    output_path.write_text(report)

    report_dict = classification_report(
        labels,
        predictions,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    return report_dict

def save_model_comparison_chart(comparison_rows):
    model_names = [row["model"] for row in comparison_rows]

    accuracy = [row["accuracy"] for row in comparison_rows]
    macro_f1 = [row["macro_f1"] for row in comparison_rows]
    checkpoint_size = [row["checkpoint_size_mb"] for row in comparison_rows]
    inference_time = [row["milliseconds_per_image"] for row in comparison_rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Accuracy
    axes[0, 0].bar(model_names, accuracy)
    axes[0, 0].set_title("Accuracy")
    axes[0, 0].set_ylim(0.98, 1.01)

    # Macro F1
    axes[0, 1].bar(model_names, macro_f1)
    axes[0, 1].set_title("Macro F1-score")
    axes[0, 1].set_ylim(0.98, 1.01)

    # Checkpoint Size
    axes[1, 0].bar(model_names, checkpoint_size)
    axes[1, 0].set_title("Checkpoint Size (MB)")

    # Inference Time
    axes[1, 1].bar(model_names, inference_time)
    axes[1, 1].set_title("Inference Time (ms/image)")

    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Held-out Model Comparison", fontsize=14)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300,
    )

    plt.close(fig)

def main():
    device = get_device()

    print(f"Device: {device}")
    print(f"Held-out directory: {HELDOUT_DIR}")
    print(f"Classes: {CLASSES}")

    if not HELDOUT_DIR.exists():
        raise FileNotFoundError(
            f"Could not find held-out dataset at {HELDOUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "confusion_matrices").mkdir(exist_ok=True)
    (OUTPUT_DIR / "classification_reports").mkdir(exist_ok=True)

    dataset = AerialDataset(
        HELDOUT_DIR,
        transform=get_transforms(
            train=False,
            image_size=IMAGE_SIZE,
        ),
    )

    if len(dataset) == 0:
        raise RuntimeError(
            "No images were found in val 27. "
            "Check folder names and image extensions."
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print(f"Held-out images found: {len(dataset)}")

    expected_images = 400
    if len(dataset) != expected_images:
        print(
            f"Warning: expected {expected_images} images, "
            f"but found {len(dataset)}."
        )

    comparison_rows = []

    for model_name, config in MODEL_CONFIGS.items():
        print(f"\n{'=' * 60}")
        print(f"Evaluating {model_name}")
        print(f"Checkpoint: {config['checkpoint']}")
        print(f"{'=' * 60}")

        try:
            model = load_model(config, device)

            labels, predictions, probabilities, elapsed = predict(
                model,
                loader,
                device,
            )

            accuracy = accuracy_score(labels, predictions)

            macro_precision, macro_recall, macro_f1, _ = (
                precision_recall_fscore_support(
                    labels,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            )

            weighted_precision, weighted_recall, weighted_f1, _ = (
                precision_recall_fscore_support(
                    labels,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            )

            model_size_mb = (
                config["checkpoint"].stat().st_size / (1024 ** 2)
            )

            average_confidence = float(
                probabilities.max(axis=1).mean()
            )

            milliseconds_per_image = (
                elapsed / len(dataset)
            ) * 1000

            save_confusion_matrix(
                labels,
                predictions,
                model_name,
            )

            report_dict = save_classification_report(
                labels,
                predictions,
                model_name,
            )

            prediction_output = {
                "model": model_name,
                "classes": CLASSES,
                "labels": labels.tolist(),
                "predictions": predictions.tolist(),
                "probabilities": probabilities.tolist(),
            }

            prediction_path = (
                OUTPUT_DIR
                / f"{model_name.lower().replace('-', '_')}_predictions.json"
            )

            prediction_path.write_text(
                json.dumps(prediction_output, indent=2)
            )

            row = {
                "model": model_name,
                "accuracy": accuracy,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "weighted_precision": weighted_precision,
                "weighted_recall": weighted_recall,
                "weighted_f1": weighted_f1,
                "average_confidence": average_confidence,
                "inference_seconds": elapsed,
                "milliseconds_per_image": milliseconds_per_image,
                "checkpoint_size_mb": model_size_mb,
            }

            for class_name in CLASSES:
                row[f"{class_name}_f1"] = report_dict[class_name][
                    "f1-score"
                ]

            comparison_rows.append(row)

            print(f"Accuracy:        {accuracy:.4f}")
            print(f"Macro precision: {macro_precision:.4f}")
            print(f"Macro recall:    {macro_recall:.4f}")
            print(f"Macro F1:        {macro_f1:.4f}")
            print(f"Time/image:      {milliseconds_per_image:.2f} ms")
            print(f"Checkpoint size: {model_size_mb:.2f} MB")

            del model

            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

        except Exception as exc:
            print(f"Evaluation failed for {model_name}: {exc}")

    if not comparison_rows:
        raise RuntimeError("No models were evaluated successfully.")

    comparison_rows.sort(
        key=lambda row: (
            row["macro_f1"],
            row["accuracy"],
        ),
        reverse=True,
    )

    comparison_path = OUTPUT_DIR / "model_comparison.csv"

    fieldnames = list(comparison_rows[0].keys())

    with comparison_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)

    save_model_comparison_chart(comparison_rows)
    
    print("\nFinal ranking")
    print("=" * 90)

    for rank, result in enumerate(comparison_rows, start=1):
        print(
            f"{rank}. {result['model']:<24} "
            f"Accuracy={result['accuracy']:.4f} "
            f"Macro-F1={result['macro_f1']:.4f} "
            f"Size={result['checkpoint_size_mb']:.2f} MB"
        )

    top_macro_f1 = comparison_rows[0]["macro_f1"]
    top_accuracy = comparison_rows[0]["accuracy"]

    top_models = [
        row
        for row in comparison_rows
        if np.isclose(row["macro_f1"], top_macro_f1)
        and np.isclose(row["accuracy"], top_accuracy)
    ]

    winner_path = OUTPUT_DIR / "winner.txt"

    if len(top_models) == 1:
        selected = top_models[0]

        winner_text = (
            "Top-performing model\n"
            "====================\n\n"
            f"{selected['model']}\n"
            f"Accuracy: {selected['accuracy']:.4f}\n"
            f"Macro F1-score: {selected['macro_f1']:.4f}\n"
        )

        print(f"\nTop-performing model: {selected['model']}")

    else:
        model_lines = "\n\n".join(
            (
                f"{row['model']}\n"
                f"Accuracy: {row['accuracy']:.4f}\n"
                f"Macro F1-score: {row['macro_f1']:.4f}"
            )
            for row in top_models
        )

        winner_text = (
            "Top-performing models\n"
            "=====================\n\n"
            f"{model_lines}\n"
        )

        print("\nMultiple top-performing models found:")

        for row in top_models:
            print(
                f"- {row['model']}: "
                f"Accuracy={row['accuracy']:.4f}, "
                f"Macro F1={row['macro_f1']:.4f}"
            )

    winner_path.write_text(winner_text)

    print(f"Saved comparison to: {comparison_path}")
    print(f"Saved top model results to: {winner_path}")

if __name__ == "__main__":
    main()