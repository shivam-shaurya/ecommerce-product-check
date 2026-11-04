"""Sharpness (focus) measures: variance of Laplacian, Tenengrad, FFT high-frequency energy ratio.

Each is computed on a region; product-aware = edge band / product, baseline = whole image.
On a white canvas most of the image is flat, so whole-image scores are diluted by the background.
"""

from __future__ import annotations

import cv2
import numpy as np


def laplacian_variance(gray: np.ndarray, region: np.ndarray) -> float:
    """Variance of the Laplacian (second derivative) inside `region`; blur lowers it."""
    # Laplacian: responds to rapid intensity change (edges, texture) — removed by blur
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    v = lap[region]
    return float(v.var()) if v.size else 0.0


def tenengrad(gray: np.ndarray, region: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude inside `region` (gradient energy)."""
    g = gray.astype(np.float32)
    # Sobel operators: first-derivative estimates in x and y
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    e = (gx * gx + gy * gy)[region]
    return float(e.mean()) if e.size else 0.0


def fft_highfreq_ratio(gray: np.ndarray, region: np.ndarray, cutoff: float = 0.25) -> float:
    """Share of spectral energy above `cutoff` × Nyquist, inside the region's bounding box.

    The box is windowed (Hann) and pixels outside the region are set to the region mean,
    so the background contributes no artificial edges.
    """
    ys, xs = np.nonzero(region)
    if ys.size < 64:
        return 0.0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    r = region[y0:y1, x0:x1]
    patch = np.where(r, patch, patch[r].mean()) - patch[r].mean()
    # Hann window: tapers the patch edges so the box border does not look like high frequency
    win = np.outer(np.hanning(patch.shape[0]), np.hanning(patch.shape[1]))
    # 2-D Fourier transform: decomposes the patch into spatial frequencies
    power = np.abs(np.fft.fftshift(np.fft.fft2(patch * win))) ** 2
    h, w = power.shape
    fy = (np.arange(h) - h // 2) / (h / 2)
    fx = (np.arange(w) - w // 2) / (w / 2)
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    total = power.sum()
    return float(power[radius > cutoff].sum() / total) if total > 0 else 0.0


def sharpness_heatmap(gray: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-wise variance of Laplacian (evidence map): low values = soft/blurred blocks."""
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    h, w = gray.shape
    hb, wb = h // block, w // block
    v = lap[:hb * block, :wb * block].reshape(hb, block, wb, block).var(axis=(1, 3))
    return cv2.resize(v, (w, h), interpolation=cv2.INTER_NEAREST)


def measure_sharpness(gray: np.ndarray, regions) -> dict:
    """Global (whole image) and product-aware (edge band + product) sharpness features."""
    out = {}
    for name, reg in (("global", regions.whole), ("edge", regions.edge_band), ("product", regions.product)):
        out[f"sharp_lapvar_{name}"] = laplacian_variance(gray, reg)
        out[f"sharp_tenengrad_{name}"] = tenengrad(gray, reg)
    out["sharp_fft_global"] = fft_highfreq_ratio(gray, regions.whole)
    out["sharp_fft_product"] = fft_highfreq_ratio(gray, regions.product | regions.edge_band)
    return out
