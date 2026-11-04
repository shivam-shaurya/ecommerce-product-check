"""S2 — GrabCut, initialised from a rectangle around S1's mask.

GrabCut models foreground and background colours with Gaussian mixture models (GMMs) and
finds the cheapest cut through a pixel graph (graph cut), iterating a few times.
"""

from __future__ import annotations

import cv2
import numpy as np

from shelfready.segment.postprocess import fill_holes, keep_large_components


def init_rect(init_mask: np.ndarray | None, shape: tuple[int, int], margin: float) -> tuple[int, int, int, int]:
    """(x, y, w, h) rectangle: S1's bounding box grown by `margin`, else an inset rectangle; never the full image."""
    h, w = shape
    if init_mask is not None and (init_mask > 0).any():
        ys, xs = np.nonzero(init_mask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        mx, my = int(margin * w), int(margin * h)
        x0, y0, x1, y1 = x0 - mx, y0 - my, x1 + mx, y1 + my
    else:
        x0, y0, x1, y1 = int(margin * w), int(margin * h), int((1 - margin) * w), int((1 - margin) * h)
    # GrabCut needs some pixels outside the rectangle to learn the background model
    x0, y0 = max(2, x0), max(2, y0)
    x1, y1 = min(w - 3, x1), min(h - 3, y1)
    return int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0))


def segment_grabcut(rgb: np.ndarray, init_mask: np.ndarray | None, p: dict, seed: int = 0) -> np.ndarray:
    """Run GrabCut at `work_side` resolution and return a full-size mask (uint8 0/255)."""
    h, w = rgb.shape[:2]
    s = min(1.0, p["work_side"] / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    init_small = None
    if init_mask is not None:
        init_small = cv2.resize(init_mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    rect = init_rect(init_small, small.shape[:2], p["rect_margin"])
    gc = np.zeros(small.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(seed)  # GMM initialisation uses k-means → seed it for reproducibility
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, gc, rect, bgd, fgd, p["iterations"], cv2.GC_INIT_WITH_RECT)
    fg = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    if s < 1:
        # Bilinear upsampling + re-threshold gives a smoother edge than nearest neighbour
        fg = (cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    return fill_holes(keep_large_components(fg, 0.05, 0.002))
