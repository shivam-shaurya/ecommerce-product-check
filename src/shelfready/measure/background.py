"""Background compliance: is the background pure white, uniform and texture-free?"""

from __future__ import annotations

import cv2
import numpy as np

from shelfready.colorspace import border_strip


def measure_background(de_white: np.ndarray, lab: np.ndarray, regions, de_tol: float = 3.0) -> dict:
    """White fractions (global baseline and background-only), border whiteness, texture and level.

    de_white: per-pixel ΔE76 from pure white.
    Baseline: share of ALL pixels that are white — it falls just because the product is large.
    Product-aware: share of BACKGROUND pixels that are white — independent of product size.
    """
    bg = regions.background
    strip = border_strip(de_white.shape, 0.02)
    L = lab[..., 0].astype(np.float32)
    # Local standard deviation (texture): sqrt(E[x²] − E[x]²) over a 9×9 box filter
    mean = cv2.blur(L, (9, 9))
    sq = cv2.blur(L * L, (9, 9))
    local_std = np.sqrt(np.maximum(sq - mean * mean, 0))
    out = {
        "bg_white_frac_global": float((de_white <= de_tol).mean()),
        "bg_white_frac_bg": float((de_white[bg] <= de_tol).mean()) if bg.any() else 0.0,
        "bg_white_frac_border": float((de_white[strip] <= de_tol).mean()),
        "bg_mean_de_bg": float(de_white[bg].mean()) if bg.any() else float(de_white.mean()),
        "bg_texture_bg": float(local_std[bg].mean()) if bg.any() else float(local_std.mean()),
        "bg_texture_global": float(local_std.mean()),
        "bg_meanL_bg": float(L[bg].mean()) if bg.any() else float(L.mean()),
        "bg_area_frac": float(bg.mean()),
    }
    return out


def non_white_overlay(rgb: np.ndarray, de_white: np.ndarray, background: np.ndarray, de_tol: float = 3.0) -> np.ndarray:
    """Evidence image: background pixels that are not white are tinted red."""
    out = rgb.copy()
    bad = background & (de_white > de_tol)
    out[bad] = (0.45 * out[bad] + 0.55 * np.array([227, 73, 72])).astype(np.uint8)
    return out
