"""Text / watermark candidate detection with classical morphology.

Morphological gradient (dilate − erode) highlights stroke edges → Otsu → closing with a wide
horizontal SE joins letters into words → connected components filtered by size, aspect ratio and
fill. Product-aware: candidates are split into those on the background and those on the product
(product packaging legitimately carries printed text, which fools a global detector).
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_otsu


def text_candidates(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x, y, w, h) of word-like regions."""
    h, w = gray.shape
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Morphological gradient: dilation − erosion = local contrast at stroke boundaries
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, k3)
    if np.ptp(grad) == 0:
        return []
    # Otsu threshold separates strong stroke edges from the rest (floor avoids splitting pure noise)
    t = max(float(threshold_otsu(grad)), 40.0)
    binary = (grad > t).astype(np.uint8) * 255
    # Closing with a wide, short SE: joins neighbouring letters horizontally into one word blob
    kw = max(9, w // 60)
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = []
    for x, y, bw, bh, area in stats[1:]:
        aspect = bw / max(bh, 1)
        fill = area / max(bw * bh, 1)
        # Word-like: wider than tall, not tiny, not huge, moderately filled
        if bh >= h * 0.012 and bh <= h * 0.25 and bw >= w * 0.04 and 1.5 <= aspect <= 25 and 0.25 <= fill <= 0.95:
            boxes.append((int(x), int(y), int(bw), int(bh)))
    return boxes


def measure_text(gray: np.ndarray, regions) -> tuple[dict, list]:
    """Counts and covered area of text candidates — all, on background, on product."""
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
    feats = {"text_n_global": float(len(boxes)), "text_area_global": float(area_bg + area_prod),
             "text_n_bg": float(on_bg), "text_area_bg": float(area_bg),
             "text_n_product": float(on_prod), "text_area_product": float(area_prod)}
    return feats, boxes
