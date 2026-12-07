"""Load a trusted local checkpoint and grade a notebook-compatible fundus image."""

from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.nn import functional as F
from torchvision import transforms

from .fundus_gate import FundusGate
from .model import RetinaFusion

# The indices must match the target column used by APTOS training.
GRADE_LABELS = ("No DR", "Mild", "Moderate", "Severe", "Proliferative DR")
IMAGE_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 32_000_000
GAUSSIAN_SIZE = 21
GAUSSIAN_SIGMA = 5.0
BACKGROUND_LEVEL = 128.0
ImageKind = Literal["raw", "enhanced"]
EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


class InvalidImage(ValueError):
    """An upload cannot be converted into a valid inference tensor."""


def enhance_raw_image(rgb: Image.Image, device: torch.device | str = "cpu") -> Image.Image:
    """Reproduce the APTOS section of ben-graham-preprocessing.ipynb."""
    resized = rgb.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    pixels = np.array(resized, dtype=np.float32)
    batch = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

    # Build the notebook's normalized 2D Gaussian kernel for each RGB channel.
    pad = GAUSSIAN_SIZE // 2
    coords = torch.arange(GAUSSIAN_SIZE, dtype=torch.float32, device=device) - pad
    gaussian_1d = torch.exp(-(coords ** 2) / (2 * GAUSSIAN_SIGMA ** 2))
    gaussian_1d /= gaussian_1d.sum()
    gaussian_2d = torch.outer(gaussian_1d, gaussian_1d)
    gaussian_2d /= gaussian_2d.sum()
    kernel = gaussian_2d.view(1, 1, GAUSSIAN_SIZE, GAUSSIAN_SIZE).repeat(3, 1, 1, 1)

    padded = F.pad(batch, (pad, pad, pad, pad), mode="reflect")
    blurred = F.conv2d(padded, kernel, groups=3)
    enhanced = (batch - blurred + (BACKGROUND_LEVEL / 255.0)).clamp(0.0, 1.0)

    # Match the uint8 pixels saved by the APTOS notebook before normalization.
    pixels = enhanced.mul(255.0).round().to(torch.uint8).cpu()[0].permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


def preprocess_image(
    contents: bytes,
    image_kind: ImageKind = "enhanced",
    device: torch.device | str = "cpu",
    fundus_gate: FundusGate | None = None,
) -> torch.Tensor:
    """Decode the upload, enhance raw images, and apply evaluation normalization."""
    try:
        with Image.open(BytesIO(contents), formats=("PNG", "JPEG")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("Use an image with at most 32 megapixels.")
            if image_kind == "enhanced" and image.size != IMAGE_SIZE:
                raise InvalidImage("Already-enhanced images must be 224 × 224 pixels.")
            if getattr(image, "is_animated", False):
                raise InvalidImage("Use a single-frame fundus image.")
            # Convert to RGB just like the notebook and skip all training augmentation.
            rgb = image.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("The file must be a readable PNG or JPEG image.") from exc
    # Validate the decoded pixels before the Ben Graham step or the DR model.
    if fundus_gate is not None and not fundus_gate.accepts(rgb):
        raise InvalidImage("Upload a valid fundus image.")
    # Explicit input type prevents enhancement from being applied twice.
    if image_kind == "raw":
        rgb = enhance_raw_image(rgb, device)
    return EVAL_TRANSFORM(rgb).unsqueeze(0)


class Predictor:
    """Own the model and device for one FastAPI process."""

    def __init__(self, checkpoint: Path, device_name: str, fundus_checkpoint: Path):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        self.fundus_gate = FundusGate(fundus_checkpoint, self.device)

        # Notebook checkpoints are plain state dicts saved with torch.save.
        # Strict loading catches key or shape differences before accepting uploads.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = RetinaFusion()
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, contents: bytes, image_kind: ImageKind = "enhanced") -> dict:
        """Run one forward pass and return the winning grade plus all softmax scores."""
        image_batch = preprocess_image(
            contents, image_kind, self.device, self.fundus_gate
        ).to(self.device)
        scores = self.model(image_batch).softmax(dim=1)[0].cpu()
        if not torch.isfinite(scores).all():
            raise RuntimeError("The checkpoint produced non-finite scores.")
        grade = int(scores.argmax().item())
        return {
            "grade": grade,
            "label": GRADE_LABELS[grade],
            "scores": [
                {"grade": index, "label": label, "score": float(scores[index])}
                for index, label in enumerate(GRADE_LABELS)
            ],
        }
