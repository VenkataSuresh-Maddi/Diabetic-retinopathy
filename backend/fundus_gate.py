"""Binary input validation shared by gate training and inference."""

import math
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

IMAGE_SIZE = (160, 160)
FUNDUS_TRANSFORM = transforms.Compose([
    transforms.Resize(IMAGE_SIZE, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def build_fundus_model(weights=None) -> nn.Module:
    """Create a small CPU-friendly model with one fundus logit."""
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


class FundusGate:
    """Load a calibrated threshold and validate the decoded image."""

    def __init__(self, checkpoint: Path, device: torch.device):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Fundus gate checkpoint not found: {checkpoint}")
        config = torch.load(checkpoint, map_location="cpu", weights_only=True)
        threshold = float(config["threshold"])
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("The fundus gate requires a threshold between 0 and 1.")
        self.threshold = threshold
        self.device = device
        self.model = build_fundus_model()
        self.model.load_state_dict(config["state_dict"], strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def accepts(self, rgb: Image.Image) -> bool:
        image = FUNDUS_TRANSFORM(rgb).unsqueeze(0).to(self.device)
        score = self.model(image).sigmoid().item()
        return math.isfinite(score) and score >= self.threshold
