"""D11 fix: mild JPEG deblocking (only mild blocking is auto-fixed; heavy blocking has lost the detail).

Alternatives compared in scripts/eval_jpeg.py (chosen on val by PSNR vs the pre-JPEG image):
  gaussian   — 3×3 Gaussian low-pass on the whole image (removes block steps and real detail alike)
  bilateral  — edge-preserving smoothing (range kernel keeps strong edges)
  grid       — grid-aware deblocking filter, in the spirit of the H.264 in-loop filter: only the two pixels
               on each side of a detected 8×8 grid line are changed, and only where the step across the
               line is small (|p0 − q0| < alpha) and both sides are locally smooth (|p1 − p0|, |q1 − q0| < beta).
               A large step is a real edge and is left alone.
  nlm        — non-local means (strong, slow)
"""

from __future__ import annotations

import cv2
import numpy as np


def _grid_filter_axis(x: np.ndarray, phase: int, alpha: float, beta: float) -> np.ndarray:
    """Deblock vertical grid lines (between columns phase+8k and phase+8k+1) of float image x (H, W, C)."""
    w = x.shape[1]
    c0 = np.arange(phase, w - 2, 8)
    c0 = c0[c0 >= 1]  # need p1 = c0-1, p0 = c0, q0 = c0+1, q1 = c0+2
    if c0.size == 0:
        return x
    p1, p0, q0, q1 = x[:, c0 - 1], x[:, c0], x[:, c0 + 1], x[:, c0 + 2]
    smooth = (np.abs(p0 - q0) < alpha) & (np.abs(p1 - p0) < beta) & (np.abs(q1 - q0) < beta)
    # weak filter: Δ = ((q0 − p0)·4 + (p1 − q1)) / 8, applied symmetrically; neighbours get half of it
    d = np.where(smooth, ((q0 - p0) * 4 + (p1 - q1)) / 8.0, 0.0)
    y = x.copy()
    y[:, c0] = p0 + d
    y[:, c0 + 1] = q0 - d
    y[:, c0 - 1] = p1 + d / 2
    y[:, c0 + 2] = q1 - d / 2
    return y


def grid_deblock(rgb: np.ndarray, phase_x: int, phase_y: int, alpha: float = 20.0, beta: float = 6.0) -> np.ndarray:
    """Grid-aware deblocking of an RGB uint8 image whose 8×8 grid lines sit after column phase_x / row phase_y."""
    x = rgb.astype(np.float32)
    x = _grid_filter_axis(x, phase_x, alpha, beta)
    x = _grid_filter_axis(x.transpose(1, 0, 2), phase_y, alpha, beta).transpose(1, 0, 2)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def deblock(rgb: np.ndarray, method: str, phase_x: int = 7, phase_y: int = 7) -> np.ndarray:
    if method == "gaussian":
        return cv2.GaussianBlur(rgb, (3, 3), 0.8)
    if method == "bilateral":
        return cv2.bilateralFilter(rgb, 5, 20, 3)
    if method == "grid":
        return grid_deblock(rgb, phase_x, phase_y)
    if method == "grid+bilateral":
        return cv2.bilateralFilter(grid_deblock(rgb, phase_x, phase_y), 5, 12, 2)
    if method == "nlm":
        return cv2.fastNlMeansDenoisingColored(rgb, None, 4, 4, 7, 21)
    raise ValueError(f"unknown deblocking method: {method}")


METHODS = ["gaussian", "bilateral", "grid", "grid+bilateral", "nlm"]
