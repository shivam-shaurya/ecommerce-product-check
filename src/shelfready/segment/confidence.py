"""Mask confidence: is this mask trustworthy enough to auto-whiten the background?

Combines region-shape features of the mask with agreement between independent segmenters.
Low confidence → a non-white background is NOT auto-fixable (reject with a reason instead).
"""

from __future__ import annotations

import cv2
import numpy as np

from shelfready.colorspace import border_strip
from shelfready.segment.postprocess import iou


def shape_features(mask: np.ndarray) -> dict:
    """Area fraction, number of components, solidity of the largest one, and edge contact."""
    m = (mask > 0).astype(np.uint8)
    area = float(m.mean())
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    n_comp = n - 1
    solidity = 0.0
    if n_comp:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cnts, _ = cv2.findContours((labels == largest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Convex hull: the tightest convex outline; solidity = area / hull area (1 = no concavities).
        # The hull is rasterised and counted in pixels, so both areas use the same unit.
        hull_img = np.zeros_like(m)
        cv2.fillConvexPoly(hull_img, cv2.convexHull(np.vstack(cnts)), 1)
        hull_area = int(hull_img.sum())
        solidity = float(stats[largest, cv2.CC_STAT_AREA] / hull_area) if hull_area > 0 else 0.0
    edge = float(m[border_strip(m.shape, 0.005)].mean())
    return {"area_fraction": area, "n_components": n_comp, "solidity": solidity, "edge_contact": edge}


def mask_confidence(mask: np.ndarray, others: list[np.ndarray]) -> dict:
    """Confidence score in [0, 1] plus its ingredients.

    score = mean IoU with the other segmenters (agreement)
            × edge penalty (masks running off the frame are suspicious)
            × fragmentation penalty (many separate blobs are suspicious)
            × 0 if the mask is empty or covers almost the whole image.
    """
    f = shape_features(mask)
    agreement = float(np.mean([iou(mask, o) for o in others])) if others else 1.0
    edge_pen = float(np.clip(1.0 - 5.0 * f["edge_contact"], 0.0, 1.0))
    frag_pen = 1.0 if f["n_components"] <= 3 else 0.5
    valid = 0.0 if f["area_fraction"] < 0.005 or f["area_fraction"] > 0.95 else 1.0
    score = agreement * edge_pen * frag_pen * valid
    return {**f, "agreement": agreement, "score": float(score)}
