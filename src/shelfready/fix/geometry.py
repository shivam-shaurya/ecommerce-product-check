"""Geometric fixes: border crop, reframing, upscaling (interpolation compared in C6)."""

from __future__ import annotations

import cv2
import numpy as np

INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC,
          "lanczos": cv2.INTER_LANCZOS4}


def crop_border(rgb: np.ndarray, mask: np.ndarray, width: float, pad: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Remove a detected frame of `width` px (+ a small safety pad) from every side."""
    w = int(round(width)) + pad if width > 0 else 0
    if w <= 0 or 2 * w >= min(rgb.shape[:2]):
        return rgb, mask
    return rgb[w:-w, w:-w].copy(), mask[w:-w, w:-w].copy()


def reframe(rgb: np.ndarray, mask: np.ndarray, size: int, fill: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """Crop to the product box, scale so its longest side = fill × size, centre on a white square canvas."""
    if not (mask > 0).any():
        return rgb, mask
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop, mcrop = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    s = fill * size / max(crop.shape[:2])
    nw, nh = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
    # Interpolation: area averaging when shrinking, bicubic when enlarging
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    mcrop = cv2.resize(mcrop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((size, size, 3), 255, np.uint8)
    mout = np.zeros((size, size), np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    # Paste only product pixels (feathered) so background bits inside the box stay white
    a = cv2.GaussianBlur((mcrop > 0).astype(np.float32), (0, 0), 1.0)[..., None]
    region = canvas[oy:oy + nh, ox:ox + nw].astype(np.float32)
    canvas[oy:oy + nh, ox:ox + nw] = np.clip(crop * a + region * (1 - a), 0, 255).astype(np.uint8)
    mout[oy:oy + nh, ox:ox + nw] = mcrop
    return canvas, mout


def upscale(rgb: np.ndarray, longest: int, method: str = "lanczos") -> np.ndarray:
    """Enlarge so the longest side = `longest` (never shrinks)."""
    h, w = rgb.shape[:2]
    s = longest / max(h, w)
    if s <= 1:
        return rgb
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=INTERP[method])
