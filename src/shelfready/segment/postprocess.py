"""Shared mask post-processing: morphology, connected components, hole filling, metrics."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def structuring_element(shape: str, k: int) -> np.ndarray:
    """Structuring element (SE): the small shape morphology slides over the mask."""
    kinds = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(kinds[shape], (k, k))


def open_close(mask: np.ndarray, open_k: int, close_k: int, shape: str = "ellipse") -> np.ndarray:
    """Opening then closing."""
    out = mask
    if open_k > 1:
        # Morphological opening (erode → dilate): removes specks smaller than the SE
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, structuring_element(shape, open_k))
    if close_k > 1:
        # Morphological closing (dilate → erode): bridges gaps narrower than the SE
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, structuring_element(shape, close_k))
    return out


def keep_large_components(mask: np.ndarray, keep_ratio: float, min_area_fraction: float = 0.0) -> np.ndarray:
    """Keep connected components ≥ keep_ratio × largest and ≥ min_area_fraction of the image."""
    # Connected-component labelling (8-connectivity): one label per separate blob
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(keep_ratio * areas.max(), min_area_fraction * mask.size)
    keep = np.where(areas >= min_area)[0] + 1
    return np.isin(labels, keep).astype(np.uint8) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Hole filling: background regions fully enclosed by the mask become foreground."""
    return ndi.binary_fill_holes(mask > 0).astype(np.uint8) * 255


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over Union of two binary masks (1.0 if both are empty)."""
    p, g = pred > 0, gt > 0
    union = np.logical_or(p, g).sum()
    return 1.0 if union == 0 else float(np.logical_and(p, g).sum() / union)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient 2|A∩B| / (|A|+|B|) (1.0 if both are empty)."""
    p, g = pred > 0, gt > 0
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(p, g).sum() / s)
