from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import (
    SimpleCNN,
    RegularizedSimpleCNN,
    ResNet18Classifier,
    EfficientNetB0Classifier,
    ViTClassifier,
)


MODEL_CONFIGS = {
    "SimpleCNN": {
        "constructor": lambda: SimpleCNN(num_classes=4),
        "checkpoint": PROJECT_ROOT / "models" / "simplecnn_best.pt",
    },
    "RegularizedSimpleCNN": {
        "constructor": lambda: RegularizedSimpleCNN(
            num_classes=4,
            dropout=0.35,
        ),
        "checkpoint": PROJECT_ROOT / "models" / "augreg_best.pt",
    },
    "ResNet18": {
        "constructor": lambda: ResNet18Classifier(num_classes=4),
        "checkpoint": PROJECT_ROOT / "models" / "resnet18_best.pt",
    },
    "EfficientNetB0": {
        "constructor": lambda: EfficientNetB0Classifier(num_classes=4),
        "checkpoint": PROJECT_ROOT / "models" / "efficientnet_best.pt",
    },
    "ViT-B16": {
        "constructor": lambda: ViTClassifier(num_classes=4),
        "checkpoint": PROJECT_ROOT / "models" / "vit_b16_best.pt",
    },
}


def main():
    for model_name, config in MODEL_CONFIGS.items():
        print(f"\nChecking {model_name}...")

        checkpoint_path = config["checkpoint"]

        if not checkpoint_path.exists():
            print(f"FAILED: checkpoint not found: {checkpoint_path}")
            continue

        try:
            model = config["constructor"]()
            state_dict = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.eval()

            print(f"SUCCESS: {checkpoint_path.name}")
            print(f"Number of state_dict entries: {len(state_dict)}")

        except Exception as exc:
            print(f"FAILED: {exc}")


if __name__ == "__main__":
    main()