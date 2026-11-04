"""Colour cast: mean chroma (a*, b*) of pixels that should be neutral.

Baseline (global): mean a*, b* of the whole image — the gray-world assumption (average colour of
a scene is grey). Product colours dominate it (a red product reads as a "red cast").
Product-aware: mean a*, b* of the BACKGROUND, which should be pure white, i.e. a* = b* = 0.
"""

from __future__ import annotations

import numpy as np


def measure_color(lab: np.ndarray, regions) -> dict:
    out = {}
    for name, reg in (("global", regions.whole), ("bg", regions.background)):
        ab = lab[..., 1:][reg]
        a, b = (float(ab[:, 0].mean()), float(ab[:, 1].mean())) if ab.size else (0.0, 0.0)
        out[f"cast_a_{name}"] = a
        out[f"cast_b_{name}"] = b
        out[f"cast_chroma_{name}"] = float(np.hypot(a, b))  # distance from neutral in the a*b* plane
    return out
