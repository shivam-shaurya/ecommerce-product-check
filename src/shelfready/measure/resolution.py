"""Resolution: pixel dimensions of the ORIGINAL upload, plus an effective-resolution estimate.

An image that was enlarged (upscaled) has the right pixel count but no fine detail: its spectrum
lacks energy near the Nyquist frequency. The ratio top-band / mid-band energy exposes that.
"""

from __future__ import annotations

import numpy as np


def spectral_detail_ratio(gray: np.ndarray, region: np.ndarray) -> float:
    """Energy in the top frequency band (0.6–1.0 × Nyquist) relative to the mid band (0.15–0.6)."""
    ys, xs = np.nonzero(region)
    if ys.size < 256:
        return 0.0
    p = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    p = p - p.mean()
    win = np.outer(np.hanning(p.shape[0]), np.hanning(p.shape[1]))
    # Fourier power spectrum of the product's bounding box
    power = np.abs(np.fft.fftshift(np.fft.fft2(p * win))) ** 2
    h, w = power.shape
    fy = (np.arange(h) - h // 2) / (h / 2)
    fx = (np.arange(w) - w // 2) / (w / 2)
    r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    mid = power[(r > 0.15) & (r <= 0.6)].sum()
    top = power[(r > 0.6) & (r <= 1.0)].sum()
    return float(top / mid) if mid > 0 else 0.0


def measure_resolution(original_shape: tuple[int, int], gray: np.ndarray, regions) -> dict:
    h, w = original_shape[:2]
    return {"res_longest": float(max(h, w)), "res_shortest": float(min(h, w)),
            "res_megapixels": float(h * w / 1e6),
            "res_detail_ratio": spectral_detail_ratio(gray, regions.product | regions.edge_band)}
