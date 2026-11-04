"""Exposure and contrast on the L* (lightness) channel.

Global histograms of white-background photos are dominated by the white canvas (a huge peak at
L*=100), which hides how the product itself is exposed. Product-aware = product pixels only.
"""

from __future__ import annotations

import numpy as np


def _stats(L: np.ndarray, rgb: np.ndarray, region: np.ndarray, name: str) -> dict:
    v = L[region]
    if v.size == 0:
        return {f"exp_p5_{name}": 0.0, f"exp_p95_{name}": 0.0, f"exp_sat_{name}": 0.0, f"exp_meanL_{name}": 0.0, f"exp_clip_high_{name}": 0.0, f"exp_clip_low_{name}": 0.0,
                f"con_rms_{name}": 0.0, f"con_p5_95_{name}": 0.0}
    px = rgb[region]
    mx, mn = px.max(axis=1).astype(np.float32), px.min(axis=1).astype(np.float32)
    # HSV-style saturation (max−min)/max: over-exposure washes colours out towards white
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    # Clipping: a channel stuck at 255 (or ≤ 5) has lost detail that no correction can recover
    return {
        f"exp_p5_{name}": float(np.percentile(v, 5)),    # histogram shape: where the shadows sit
        f"exp_p95_{name}": float(np.percentile(v, 95)),  # … and where the highlights sit
        f"exp_sat_{name}": float(sat.mean()),
        f"exp_meanL_{name}": float(v.mean()),
        f"exp_clip_high_{name}": float((px.max(axis=1) >= 254).mean()),
        f"exp_clip_low_{name}": float((px.max(axis=1) <= 5).mean()),
        f"con_rms_{name}": float(v.std()),  # RMS contrast = standard deviation of lightness
        f"con_p5_95_{name}": float(np.percentile(v, 95) - np.percentile(v, 5)),  # robust spread
    }


def measure_exposure(lab: np.ndarray, rgb: np.ndarray, regions) -> dict:
    """Mean L*, clipped highlights/shadows, RMS contrast and 5–95 percentile spread."""
    L = lab[..., 0]
    out = _stats(L, rgb, regions.whole, "global")
    out.update(_stats(L, rgb, regions.product, "product"))
    return out


def lightness_histograms(lab: np.ndarray, regions, bins: int = 50) -> dict:
    """Normalised L* histograms of the whole image and the product (for the evidence plot)."""
    L = lab[..., 0]
    edges = np.linspace(0, 100, bins + 1)
    return {"edges": edges,
            "global": np.histogram(L[regions.whole], edges, density=True)[0],
            "product": np.histogram(L[regions.product], edges, density=True)[0] if regions.product.any() else None}
