"""Noise level estimation.

Immerkær's method: convolve with a mask that cancels smooth image structure (a difference of
two Laplacians) so what remains is mostly noise; σ ≈ sqrt(π/2)/(6(W−2)(H−2)) · Σ|response|.
Product-aware: estimate on the flat background (pure noise there) and on the product.
"""

from __future__ import annotations

import cv2
import numpy as np

IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def immerkaer_sigma(gray: np.ndarray, region: np.ndarray) -> float:
    """Noise σ (0–255 scale) from Immerkær's operator, averaged over `region`."""
    # Linear filtering with the Immerkær kernel: zero response on locally planar intensity
    r = np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, IMMERKAER))
    v = r[region]
    return float(np.sqrt(np.pi / 2) * v.mean() / 6.0) if v.size else 0.0


def impulse_fraction(gray: np.ndarray, region: np.ndarray) -> float:
    """Share of pixels that differ strongly from their 3×3 median (salt-and-pepper indicator)."""
    # Median filter: replaces each pixel by its neighbourhood median — impulses stand out against it
    med = cv2.medianBlur(gray, 3)
    d = np.abs(gray.astype(np.int16) - med.astype(np.int16))[region]
    return float((d > 60).mean()) if d.size else 0.0


def noise_map(gray: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-wise Immerkær σ (evidence map)."""
    r = np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, IMMERKAER)) * np.sqrt(np.pi / 2) / 6.0
    h, w = gray.shape
    hb, wb = h // block, w // block
    m = r[:hb * block, :wb * block].reshape(hb, block, wb, block).mean(axis=(1, 3))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def measure_noise(gray: np.ndarray, regions) -> dict:
    """Noise σ and impulse share — global, background-only and product-only."""
    out = {}
    for name, reg in (("global", regions.whole), ("bg", regions.background), ("product", regions.product)):
        out[f"noise_sigma_{name}"] = immerkaer_sigma(gray, reg)
        out[f"noise_impulse_{name}"] = impulse_fraction(gray, reg)
    return out
