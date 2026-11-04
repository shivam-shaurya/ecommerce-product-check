"""Tone correction for exposure and contrast, applied to the product (the white background stays white).

gamma:   out = in^γ on L*, γ chosen so a product statistic hits the clean-catalogue target
CLAHE:   contrast-limited adaptive histogram equalisation on L* (local, automatic)
stretch: linear contrast stretch of the product's L* around its mean to the target spread
"""

from __future__ import annotations

import cv2
import numpy as np

from shelfready.colorspace import rgb_to_lab


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)


def _blend(new: np.ndarray, old: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply the change only inside the (feathered) product mask."""
    a = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.5)[..., None]
    return np.clip(new.astype(np.float32) * a + old.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)


def gamma_correct(rgb: np.ndarray, mask: np.ndarray, target_p95: float, target_p5: float) -> np.ndarray:
    """Gamma on L* (0..1). Too dark (low highlights) → lift p95 to target; too bright → lower p5 to target."""
    lab = rgb_to_lab(rgb)
    L = lab[..., 0] / 100.0
    v = L[mask > 0]
    if v.size < 50:
        return rgb.copy()
    p95, p5 = np.percentile(v, 95), np.percentile(v, 5)
    if p95 < target_p95 / 100.0:  # under-exposed: choose γ with p95^γ = target
        g = np.log(target_p95 / 100.0) / np.log(max(p95, 1e-3))
    else:                         # over-exposed: choose γ with p5^γ = target
        g = np.log(max(target_p5, 1) / 100.0) / np.log(max(min(p5, 0.999), 1e-3))
    g = float(np.clip(g, 0.3, 3.5))
    # Power-law (gamma) transform of lightness; a*, b* kept
    lab[..., 0] = 100.0 * np.power(np.clip(L, 0, 1), g)
    return _blend(_lab_to_rgb(lab), rgb, mask)


def clahe(rgb: np.ndarray, mask: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """CLAHE on L* only: equalises the histogram in local tiles, with a clip limit against noise boost."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)  # uint8 Lab (L 0..255)
    eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    lab[..., 0] = eq.apply(lab[..., 0])
    return _blend(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), rgb, mask)


def contrast_stretch(rgb: np.ndarray, mask: np.ndarray, target_spread: float) -> np.ndarray:
    """Linear stretch of product L* around its mean so the 5–95 percentile spread = target."""
    lab = rgb_to_lab(rgb)
    L = lab[..., 0]
    v = L[mask > 0]
    if v.size < 50:
        return rgb.copy()
    spread = np.percentile(v, 95) - np.percentile(v, 5)
    k = float(np.clip(target_spread / max(spread, 1.0), 1.0, 5.0))
    m = v.mean()
    # Linear point operation: out = mean + k·(in − mean)  (also scales a*, b* to restore colourfulness)
    lab[..., 0] = np.clip(m + k * (L - m), 0, 100)
    lab[..., 1:] = lab[..., 1:] * min(k, 2.5)
    return _blend(_lab_to_rgb(lab), rgb, mask)
