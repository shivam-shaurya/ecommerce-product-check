"""Denoising filters (compared in C4)."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian(rgb: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    # Gaussian low-pass: averages neighbours → less noise, but also softer edges
    return cv2.GaussianBlur(rgb, (0, 0), sigma)


def median(rgb: np.ndarray, k: int = 3) -> np.ndarray:
    # Median filter: non-linear; ideal for impulse (salt-and-pepper) noise, keeps edges
    return cv2.medianBlur(rgb, k)


def bilateral(rgb: np.ndarray, sigma_noise: float) -> np.ndarray:
    # Bilateral filter: averages only neighbours that are close in space AND in colour → edge-preserving
    return cv2.bilateralFilter(rgb, 9, max(10.0, 2.5 * sigma_noise), 5)


def nlm(rgb: np.ndarray, sigma_noise: float) -> np.ndarray:
    # Non-local means: averages pixels whose surrounding PATCHES look alike, wherever they are in the image
    h = float(np.clip(0.9 * sigma_noise, 3, 25))
    return cv2.fastNlMeansDenoisingColored(rgb, None, h, h, 7, 21)


def auto_denoise(rgb: np.ndarray, sigma_noise: float, impulse_fraction: float) -> tuple[np.ndarray, str]:
    """Median for impulse noise, non-local means for Gaussian-like noise."""
    if impulse_fraction > 0.005:
        return median(rgb, 3), "median"
    return nlm(rgb, sigma_noise), "nlm"
