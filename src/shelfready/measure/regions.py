"""Regions used by product-aware measurement: product, background, product edge band."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Regions:
    """Boolean masks over the working image.

    product:    pixels inside the (eroded) product mask — interior, away from the boundary
    background: pixels outside the (dilated) product mask — clear of the soft product edge
    edge_band:  a thin ring around the product boundary, where focus is judged best
    whole:      every pixel (the global baseline)
    """

    product: np.ndarray
    background: np.ndarray
    edge_band: np.ndarray
    whole: np.ndarray


def make_regions(mask: np.ndarray, band_px: int = 6) -> Regions:
    """Split the image into product / background / edge band using the segmentation mask."""
    m = (mask > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    # Erosion shrinks the mask, dilation grows it; the difference is a ring around the boundary
    inner = cv2.erode(m, k)
    outer = cv2.dilate(m, k)
    whole = np.ones(m.shape, bool)
    if m.sum() == 0:  # no product found: everything counts as background
        return Regions(np.zeros_like(whole), whole.copy(), np.zeros_like(whole), whole)
    product = inner.astype(bool) if inner.any() else m.astype(bool)
    return Regions(product=product, background=~outer.astype(bool), edge_band=(outer & ~inner).astype(bool),
                   whole=whole)
