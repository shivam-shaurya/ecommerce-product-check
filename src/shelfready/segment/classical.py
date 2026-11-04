"""S1 — classical product segmentation.

colour distance from the background reference (Lab ΔE) → threshold (Otsu or fixed) →
opening → closing → keep large components → fill holes → optional Canny refinement.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_otsu

from shelfready.colorspace import border_strip, rgb_to_lab
from shelfready.segment.postprocess import fill_holes, keep_large_components, open_close, structuring_element


def background_reference(lab: np.ndarray, mode: str, border_fraction: float) -> np.ndarray:
    """Lab colour the background is assumed to have: pure white, or the median of the border strip."""
    if mode == "white":
        return np.array([100.0, 0.0, 0.0], np.float32)
    strip = border_strip(lab.shape[:2], border_fraction)
    # Median is robust: a product touching the border does not shift it much
    return np.median(lab[strip], axis=0).astype(np.float32)


def distance_map(rgb: np.ndarray, mode: str = "border", border_fraction: float = 0.02) -> np.ndarray:
    """Per-pixel ΔE76 from the background reference colour."""
    lab = rgb_to_lab(rgb)
    ref = background_reference(lab, mode, border_fraction)
    # Perceptual colour distance: Euclidean distance in Lab
    return np.linalg.norm(lab - ref, axis=-1)


def segment_classical(rgb: np.ndarray, p: dict, return_steps: bool = False):
    """Segment the product. Returns the mask (uint8 0/255), plus a dict of intermediate images if asked."""
    de = distance_map(rgb, p["reference"], p["border_fraction"])
    if p["threshold"] == "otsu":
        # Otsu's method: the threshold that best separates the ΔE histogram into two groups
        t = float(threshold_otsu(de)) if np.ptp(de) > 0 else float("inf")
        t = max(t, p["min_threshold"])
    else:
        t = float(p["threshold"])
    # Thresholding: product = clearly different from the background colour
    binary = (de > t).astype(np.uint8) * 255
    opened_closed = open_close(binary, p["open_kernel"], p["close_kernel"], p["se_shape"])
    if p.get("canny_refine"):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Canny edge detection: catches the outline of light products that barely differ from white
        edges = cv2.Canny(gray, 30, 90)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, structuring_element("ellipse", 7))
        opened_closed = np.maximum(opened_closed, edges)
    kept = keep_large_components(opened_closed, p["keep_component_ratio"], p["min_area_fraction"])
    mask = fill_holes(kept)
    if not return_steps:
        return mask
    return mask, {"delta_e": de, "threshold": t, "binary": binary, "open_close": opened_closed,
                  "components": kept, "filled": mask}
