"""Image I/O and preprocessing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (H, W, 3). Works with non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode image: {path}")
    # Colour-space conversion: OpenCV stores BGR; the project uses RGB everywhere
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image(path: str | Path, rgb: np.ndarray) -> None:
    """Write a uint8 RGB (or single-channel) image; creates parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    buf.tofile(str(path))


def list_images(folder: str | Path) -> list[Path]:
    """All image files directly or recursively inside `folder`, sorted."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


@dataclass
class WorkingImage:
    """An image prepared for inspection.

    original: untouched RGB (used for resolution checks)
    rgb: working copy resized so its longest side is at most `working_longest_side`
    scale: working size / original size (1.0 if no resize)
    """

    original: np.ndarray
    rgb: np.ndarray
    scale: float

    @property
    def lab(self) -> np.ndarray:
        """CIE L*a*b* float32 (L in 0..100, a/b roughly -128..127): perceptual colour distances."""
        return cv2.cvtColor(self.rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    @property
    def hsv(self) -> np.ndarray:
        """HSV uint8: separates hue/saturation from brightness."""
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)

    @property
    def gray(self) -> np.ndarray:
        """Grayscale uint8: used for sharpness, noise and text checks."""
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)


def make_working_copy(rgb: np.ndarray, working_longest_side: int = 1024) -> WorkingImage:
    """Downscale (never upscale) to the working size and remember the scale factor."""
    h, w = rgb.shape[:2]
    scale = min(1.0, working_longest_side / max(h, w))
    if scale < 1.0:
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        # Interpolation: INTER_AREA averages source pixels, avoiding aliasing when shrinking
        work = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
    else:
        work = rgb.copy()
    return WorkingImage(original=rgb, rgb=work, scale=scale)
