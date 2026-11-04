"""Background whitening: keep the product, replace everything else with pure white."""

from __future__ import annotations

import cv2
import numpy as np


def whiten_background(rgb: np.ndarray, mask: np.ndarray, erode_px: int = 2, feather_sigma: float = 1.5) -> np.ndarray:
    """Slight erosion (drop the contaminated edge) → feathered alpha → composite onto white."""
    m = (mask > 0).astype(np.uint8)
    if erode_px > 0:
        # Erosion removes the outermost ring of the mask, where background colour bleeds into the product
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)))
    # Feathering: Gaussian-blurred alpha gives a soft, natural edge instead of a jagged cut-out
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), feather_sigma)[..., None]
    out = rgb.astype(np.float32) * alpha + 255.0 * (1 - alpha)  # alpha compositing
    return np.clip(out, 0, 255).astype(np.uint8)
