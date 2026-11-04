"""Border (frame) detection from row/column intensity profiles at the image edges.

A synthetic or added frame is a band of near-constant colour that runs along an edge and differs
from what is just inside it. For each side we grow the band while the rows/columns stay uniform
and similar to the outermost one; Hough lines parallel to the edge confirm a straight boundary.
"""

from __future__ import annotations

import cv2
import numpy as np


def _side_width(lab: np.ndarray, max_w: int, tol: float = 4.0) -> tuple[int, float]:
    """Band width on the TOP side (rotate the image for other sides) and contrast to the inside."""
    outer = lab[0].mean(axis=0)
    width = 0
    for i in range(max_w):
        row = lab[i]
        # Row profile uniformity: low spread along the row and close to the outermost row's colour
        if row.std(axis=0).max() > tol or np.linalg.norm(row.mean(axis=0) - outer) > tol:
            break
        width = i + 1
    if width == 0 or width >= max_w:
        return 0, 0.0
    inside = lab[width:width + 3].reshape(-1, 3).mean(axis=0)
    return width, float(np.linalg.norm(outer - inside))


def measure_border(rgb: np.ndarray, lab: np.ndarray, gray: np.ndarray) -> dict:
    h, w = gray.shape
    max_w = max(4, min(h, w) // 8)
    widths, contrasts, colours = [], [], []
    for k in range(4):
        rot = np.rot90(lab, k)
        wd, c = _side_width(rot, max_w)
        widths.append(wd)
        contrasts.append(c)
        colours.append(rot[0].mean(axis=0))
    white = np.array([100.0, 0.0, 0.0])
    # A near-white band is just the white margin around the product, not a frame
    framed = [wd > 0 and c > 8 and np.linalg.norm(col - white) >= 3
              for wd, c, col in zip(widths, contrasts, colours)]
    # Hough transform: count long straight lines parallel to an edge, close to it
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=int(0.3 * min(h, w)),
                            minLineLength=int(0.6 * min(h, w)), maxLineGap=5)
    near_edge = 0
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):  # OpenCV 4 gives (N,1,4), OpenCV 5 (N,4)
            horiz, vert = abs(y1 - y2) <= 2, abs(x1 - x2) <= 2
            if (horiz and min(y1, h - y1) < max_w) or (vert and min(x1, w - x1) < max_w):
                near_edge += 1
    white_frame = all(np.linalg.norm(c - white) < 3 for c in colours)
    return {"border_sides": float(sum(framed)),
            "border_width_mean": float(np.mean([wd for wd, f in zip(widths, framed) if f]) if any(framed) else 0.0),
            "border_contrast_mean": float(np.mean(contrasts)),
            "border_hough_lines": float(near_edge),
            "border_is_white": float(white_frame)}
