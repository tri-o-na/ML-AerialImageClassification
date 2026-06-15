"""Dataset utilities for the aerial-imagery classification project.

Classes: oil_gas_field, oil_well, solar_panel, storage_tank
Source: "set 27" (700 imgs/class, used for train + internal val split)
Held-out: "val 27" (100 imgs/class, untouched until final evaluation)
"""

from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "set 27"
HELDOUT_DIR = PROJECT_ROOT / "val 27"

CLASSES = ["oil_gas_field", "oil_well", "solar_panel", "storage_tank"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool, image_size: int = 224):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class AerialDataset(Dataset):
    """Loads images from a directory laid out as <root>/<class_name>/*.jpg"""

    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []
        for class_name in CLASSES:
            class_dir = self.root / class_name
            for img_path in sorted(class_dir.glob("*.jpg")):
                self.samples.append((img_path, CLASS_TO_IDX[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
