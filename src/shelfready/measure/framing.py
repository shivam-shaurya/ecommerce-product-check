"""Framing: how large, how centred and whether the product is cut off at the image edge."""

from __future__ import annotations

import numpy as np


def _bbox_features(m: np.ndarray, name: str) -> dict:
    h, w = m.shape
    if not m.any():
        return {f"frame_fill_{name}": 0.0, f"frame_offset_{name}": 1.0, f"frame_edge_{name}": 0.0,
                f"frame_area_{name}": 0.0}
    ys, xs = np.nonzero(m)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    # Image moments: the centroid is the mean position of the product pixels
    cy, cx = ys.mean() / h - 0.5, xs.mean() / w - 0.5
    edge = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    return {
        f"frame_fill_{name}": float(max(bw, bh) / max(h, w)),  # longest product side / longest image side
        f"frame_offset_{name}": float(np.hypot(cx, cy)),       # centroid distance from the centre (fraction)
        f"frame_edge_{name}": float(edge.mean()),               # share of edge pixels covered → cut-off
        f"frame_area_{name}": float(m.mean()),
    }


def measure_framing(mask: np.ndarray, de_white: np.ndarray, de_tol: float = 5.0) -> dict:
    """Baseline: bounding box of every non-white pixel. Product-aware: bounding box of the product mask.

    The baseline breaks as soon as the background is not white (its box becomes the whole image).
    """
    out = _bbox_features(de_white > de_tol, "global")
    out.update(_bbox_features(mask > 0, "product"))
    return out


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) inclusive bounding box of the mask, or None if empty."""
    if not (mask > 0).any():
        return None
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
