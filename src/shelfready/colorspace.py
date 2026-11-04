"""Colour-space helpers shared by data curation, segmentation and measurement."""

from __future__ import annotations

import cv2
import numpy as np


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB → float32 CIE L*a*b* (L 0..100, a/b about -128..127)."""
    # Colour-space conversion: Lab separates lightness (L*) from colour (a*, b*)
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def delta_e_from_white(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel CIE76 colour difference ΔE from pure white (L*=100, a*=b*=0).

    ΔE76 is the Euclidean distance in Lab; about 2.3 is a "just noticeable" difference.
    """
    lab = rgb_to_lab(rgb)
    # Perceptual distance: Euclidean distance to white in Lab space
    return np.sqrt((lab[..., 0] - 100.0) ** 2 + lab[..., 1] ** 2 + lab[..., 2] ** 2)


def border_strip(mask_shape: tuple[int, int], fraction: float) -> np.ndarray:
    """Boolean mask of the outer strip of an image, `fraction` of the shorter side wide (≥1 px)."""
    h, w = mask_shape
    k = max(1, int(round(min(h, w) * fraction)))
    strip = np.zeros((h, w), bool)
    strip[:k, :] = strip[-k:, :] = True
    strip[:, :k] = strip[:, -k:] = True
    return strip
