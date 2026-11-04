"""Ground-truth product masks for clean white-background images, and clean-reference normalisation.

Pipeline: ΔE-from-white threshold → opening → closing → keep large components → fill holes.
This is only reliable on near-white backgrounds, which is exactly what the clean set has.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

from shelfready.colorspace import border_strip, delta_e_from_white


@dataclass
class MaskResult:
    """A binary mask (uint8 0/255) plus the statistics used to judge its reliability."""

    mask: np.ndarray
    fg_fraction: float
    n_components: int
    largest_share: float
    edge_contact: float
    reasons: list[str] = field(default_factory=list)

    @property
    def reliable(self) -> bool:
        return not self.reasons


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def compute_gt_mask(rgb: np.ndarray, p: dict) -> MaskResult:
    """Product mask from a clean white-background image (see module docstring)."""
    de = delta_e_from_white(rgb)
    # Thresholding: a pixel is "product" if it is perceptibly different from pure white
    fg = (de > p["fg_delta_e_min"]).astype(np.uint8) * 255
    # Morphological opening (erode then dilate): removes isolated specks such as JPEG noise
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _ellipse(p["open_kernel"]))
    # Morphological closing (dilate then erode): bridges small gaps in the product outline
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _ellipse(p["close_kernel"]))
    # Connected components: label separate blobs and measure their areas
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    mask = np.zeros(fg.shape, np.uint8)
    n_keep, largest_share = 0, 0.0
    if len(areas):
        largest = areas.max()
        keep = np.where(areas >= p["keep_component_ratio"] * largest)[0] + 1
        mask[np.isin(labels, keep)] = 255
        n_keep = len(keep)
        largest_share = float(largest / areas[keep - 1].sum())
    # Hole filling: white areas fully enclosed by the product (e.g. a white logo) belong to it
    mask = ndi.binary_fill_holes(mask > 0).astype(np.uint8) * 255

    fg_fraction = float((mask > 0).mean())
    edge_contact = float((mask[border_strip(mask.shape, 0.005)] > 0).mean())
    reasons = []
    if fg_fraction < p["min_fg_fraction"]:
        reasons.append("mask_too_small")
    if fg_fraction > p["max_fg_fraction"]:
        reasons.append("mask_too_large")
    if edge_contact > p["max_edge_contact"]:
        reasons.append("touches_edge")
    if n_keep > p["max_components"]:
        reasons.append("too_many_components")
    if n_keep and largest_share < p["min_largest_share"]:
        reasons.append("no_dominant_product")
    return MaskResult(mask, fg_fraction, n_keep, largest_share, edge_contact, reasons)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) bounding box of the non-zero mask pixels, x1/y1 exclusive."""
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def feathered_alpha(mask: np.ndarray, sigma: float) -> np.ndarray:
    """Float alpha in [0,1] with a soft edge."""
    # Gaussian smoothing of the mask edge: avoids a hard, jagged cut-out line
    a = mask.astype(np.float32) / 255.0
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0 else a


def composite(fg_rgb: np.ndarray, bg_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Alpha compositing: out = α·foreground + (1-α)·background."""
    a = alpha[..., None]
    return np.clip(fg_rgb.astype(np.float32) * a + bg_rgb.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)


def make_clean_reference(rgb: np.ndarray, mask: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Normalise a clean source into a compliant reference image.

    The product is cropped to its bounding box, scaled so its longest side is
    `fill_ratio` × canvas, centred on a square canvas, and the background is set to
    exactly (255,255,255). Returns (reference RGB, reference mask).
    """
    size, fill = p["canvas_size"], p["fill_ratio"]
    x0, y0, x1, y1 = bbox(mask)
    crop, mcrop = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    s = fill * size / max(crop.shape[:2])
    nw, nh = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
    # Interpolation: area averaging when shrinking, bicubic when enlarging
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (nw, nh), interpolation=interp)
    mcrop = cv2.resize(mcrop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 255, np.uint8)
    mfull = np.zeros((size, size), np.uint8)
    canvas[oy:oy + nh, ox:ox + nw] = crop
    mfull[oy:oy + nh, ox:ox + nw] = mcrop
    white = np.full_like(canvas, 255)
    ref = composite(canvas, white, feathered_alpha(mfull, p["feather_sigma"]))
    return ref, mfull
