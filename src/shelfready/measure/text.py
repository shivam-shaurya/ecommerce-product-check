"""Text / watermark candidate detection with classical morphology.

Morphological gradient (dilate − erode) highlights stroke edges → Otsu → closing joins letters
into word blobs → connected components filtered by size, aspect ratio and fill. Two closings are
used: a wide horizontal SE (horizontal text) and a square SE with a ROTATED-rectangle aspect test
(diagonal watermarks). Product-aware: candidates are split into those on the background and those
on the product (product packaging legitimately carries printed text, which fools a global detector),
and the density of strong strokes on the (should-be-empty) background is measured directly.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_otsu

STROKE_T = 40.0  # minimum morphological-gradient value treated as a stroke edge


def stroke_map(gray: np.ndarray) -> np.ndarray:
    """Binary map of strong stroke edges (median pre-filter suppresses noise)."""
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Median filter first: removes impulse noise that would otherwise look like tiny strokes
    # Morphological gradient: dilation − erosion = local contrast at stroke boundaries
    grad = cv2.morphologyEx(cv2.medianBlur(gray, 3), cv2.MORPH_GRADIENT, k3)
    if np.ptp(grad) == 0:
        return np.zeros_like(gray, np.uint8)
    t = max(float(threshold_otsu(grad)), STROKE_T)
    return (grad > t).astype(np.uint8) * 255


def _word_like(cnt, h: int, w: int) -> tuple[int, int, int, int] | None:
    """Axis-aligned box of a component if its rotated rectangle looks like a word, else None."""
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)  # rotated bounding rectangle (any orientation)
    long_side, short_side = max(rw, rh), max(min(rw, rh), 1.0)
    area = cv2.contourArea(cnt)
    fill = area / max(rw * rh, 1.0)
    if (short_side >= h * 0.012 and short_side <= h * 0.25 and long_side >= w * 0.04
            and 1.5 <= long_side / short_side <= 25 and 0.25 <= fill <= 0.95):
        x, y, bw, bh = cv2.boundingRect(cnt)
        return int(x), int(y), int(bw), int(bh)
    return None


def text_candidates(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x, y, w, h) of word-like regions (horizontal or rotated)."""
    h, w = gray.shape
    binary = stroke_map(gray)
    if not binary.any():
        return []
    kw = max(9, w // 60)
    boxes = []
    for se in (cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)),           # horizontal words
               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw // 2 | 1, kw // 2 | 1))):  # any orientation
        # Closing joins neighbouring letters into one word blob
        joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, se)
        cnts, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            b = _word_like(c, h, w)
            if b and not any(_overlap(b, o) > 0.5 for o in boxes):
                boxes.append(b)
    return boxes


def _overlap(a, b) -> float:
    """Intersection over the smaller box."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy / max(min(aw * ah, bw * bh), 1)


def measure_text(gray: np.ndarray, regions) -> tuple[dict, list]:
    """Counts/area of text candidates (all, on background, on product) and background stroke density."""
    boxes = text_candidates(gray)
    h, w = gray.shape
    on_bg, on_prod, area_bg, area_prod = 0, 0, 0.0, 0.0
    for x, y, bw, bh in boxes:
        prod_share = regions.product[y:y + bh, x:x + bw].mean()
        a = bw * bh / (h * w)
        if prod_share > 0.5:
            on_prod += 1
            area_prod += a
        else:
            on_bg += 1
            area_bg += a
    strokes = stroke_map(gray) > 0
    bg = regions.background
    feats = {"text_n_global": float(len(boxes)), "text_area_global": float(area_bg + area_prod),
             "text_n_bg": float(on_bg), "text_area_bg": float(area_bg),
             "text_n_product": float(on_prod), "text_area_product": float(area_prod),
             # Stroke density: share of pixels on strong edges — a clean white background has none
             "text_stroke_global": float(strokes.mean()),
             "text_stroke_bg": float(strokes[bg].mean()) if bg.any() else 0.0}
    return feats, boxes
