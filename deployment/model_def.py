"""Model definition copied from src/model.py.

Kept in sync manually: whichever architecture is chosen as the
best-performing model must have its class definition here, matching
the training script exactly (same layers, same names), so that
load_state_dict() works.
"""

import torch.nn as nn
from torchvision import models

class EfficientNetB0Classifier(nn.Module):
    """EfficientNet-B0 architecture used for deployment."""

    def __init__(self, num_classes: int = 4):
        super().__init__()

        self.model = models.efficientnet_b0(weights=None)

        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(
            in_features,
            num_classes,
        )

    def forward(self, x):
        return self.model(x)
