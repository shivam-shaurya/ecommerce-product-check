"""Unsharp masking: out = in + amount · (in − blurred(in)). Adds back high-frequency detail."""

from __future__ import annotations

import cv2
import numpy as np


def unsharp_mask(rgb: np.ndarray, amount: float = 1.0, sigma: float = 1.5, threshold: int = 2) -> np.ndarray:
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
    detail = rgb.astype(np.float32) - blurred.astype(np.float32)  # high-pass = image − low-pass
    # Threshold: ignore tiny differences (mostly noise) so sharpening does not amplify grain
    detail[np.abs(detail) < threshold] = 0
    return np.clip(rgb.astype(np.float32) + amount * detail, 0, 255).astype(np.uint8)


def amount_from_deficit(measured: float, target: float, max_amount: float = 2.5) -> float:
    """Sharpening strength from the measured sharpness deficit (log ratio to the clean target)."""
    if measured <= 0 or measured >= target:
        return 0.0
    return float(np.clip(0.8 * np.log(target / measured), 0.3, max_amount))
