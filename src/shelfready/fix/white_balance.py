"""White balance: remove a colour cast by scaling the R, G, B channels.

Background reference (white patch): the background SHOULD be pure white, so per-channel gains are
chosen to map its (robust) average colour to (255, 255, 255).
Gray-world (baseline): assume the whole scene averages to grey; gains equalise the channel means.
On product photos gray-world is fooled by strongly coloured products.
"""

from __future__ import annotations

import numpy as np


def white_patch_background(rgb: np.ndarray, background: np.ndarray, percentile: float = 50.0) -> np.ndarray:
    """Gains from the background's per-channel median (robust to stray product pixels)."""
    if background.sum() < 100:
        return rgb.copy()
    ref = np.percentile(rgb[background].astype(np.float32), percentile, axis=0)
    gains = 255.0 / np.maximum(ref, 1.0)  # diagonal (von Kries) correction: one gain per channel
    return np.clip(rgb.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def gray_world(rgb: np.ndarray) -> np.ndarray:
    """Equalise channel means to their common average."""
    m = rgb.reshape(-1, 3).astype(np.float32).mean(axis=0)
    gains = m.mean() / np.maximum(m, 1.0)
    return np.clip(rgb.astype(np.float32) * gains, 0, 255).astype(np.uint8)
