"""Evidence images: show WHERE each problem is, so every flag can be checked by a person (USP 2)."""

from __future__ import annotations

import cv2
import numpy as np

from shelfready.measure.background import non_white_overlay
from shelfready.measure.framing import bbox
from shelfready.measure.noise import noise_map
from shelfready.measure.sharpness import sharpness_heatmap

BLUE, RED, ORANGE = (42, 120, 214), (227, 73, 72), (235, 104, 52)


def _heat(values: np.ndarray, rgb: np.ndarray, log: bool = True, alpha: float = 0.55) -> np.ndarray:
    """Blend a single-hue (blue) intensity map over a greyed copy of the image."""
    v = np.log1p(values) if log else values.astype(np.float32)
    v = (v - v.min()) / max(float(np.ptp(v)), 1e-6)
    base = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
    colour = np.array(BLUE, np.float32)
    out = base * (1 - alpha * v[..., None]) + colour * (alpha * v[..., None])
    return out.clip(0, 255).astype(np.uint8)


def sharpness_evidence(rgb: np.ndarray, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Block-wise sharpness heatmap (darker blue = sharper), product outline in orange."""
    out = _heat(sharpness_heatmap(gray), rgb)
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, ORANGE, 2)
    return out


def noise_evidence(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Block-wise noise σ map (darker blue = noisier)."""
    return _heat(noise_map(gray), rgb, log=False)


def background_evidence(rgb: np.ndarray, de_white: np.ndarray, background: np.ndarray, tol: float) -> np.ndarray:
    """Red tint on background pixels that are not within ΔE `tol` of pure white."""
    return non_white_overlay(rgb, de_white, background, tol)


def clipping_evidence(rgb: np.ndarray) -> np.ndarray:
    """Clipped highlights (any channel ≥ 254, not pure-white background) in red, crushed shadows in blue."""
    out = (rgb.astype(np.float32) * 0.6 + 255 * 0.4).astype(np.uint8)
    high = (rgb.max(axis=2) >= 254) & (rgb.min(axis=2) < 250)  # skip the legitimately white canvas
    low = rgb.max(axis=2) <= 5
    out[high] = RED
    out[low] = BLUE
    return out


def framing_evidence(rgb: np.ndarray, mask: np.ndarray, fill: float, offset: float) -> np.ndarray:
    """Product bounding box, image-centre crosshair, product centroid and the fill ratio."""
    out = rgb.copy()
    h, w = mask.shape
    t = max(2, w // 300)
    cv2.line(out, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (80, 80, 80), t)
    cv2.line(out, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (80, 80, 80), t)
    b = bbox(mask)
    if b:
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), BLUE, t)
        ys, xs = np.nonzero(mask)
        cv2.circle(out, (int(xs.mean()), int(ys.mean())), 6 * t, ORANGE, -1)
    cv2.putText(out, f"fill {fill:.0%}  offset {offset:.0%}", (10, 30 + 10 * t), cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * t, (11, 11, 11), t, cv2.LINE_AA)
    return out


def text_evidence(rgb: np.ndarray, boxes: list, product: np.ndarray) -> np.ndarray:
    """Text/watermark candidate boxes: red on the background, orange on the product."""
    out = rgb.copy()
    t = max(2, rgb.shape[1] // 300)
    for x, y, bw, bh in boxes:
        on_prod = product[y:y + bh, x:x + bw].mean() > 0.5
        cv2.rectangle(out, (x, y), (x + bw, y + bh), ORANGE if on_prod else RED, t)
    return out


def border_evidence(rgb: np.ndarray, width: float) -> np.ndarray:
    """Highlight the detected border band."""
    out = rgb.copy()
    w = int(round(width))
    if w > 0:
        band = np.zeros(rgb.shape[:2], bool)
        band[:w], band[-w:], band[:, :w], band[:, -w:] = True, True, True, True
        out[band] = (0.4 * out[band] + 0.6 * np.array(RED)).astype(np.uint8)
    return out


def jpeg_evidence(rgb: np.ndarray, jpeg_map: np.ndarray) -> np.ndarray:
    """Per 8×8 block: jump across the block's grid lines / gradient inside it (darker blue = blockier)."""
    return _heat(np.clip(jpeg_map - 1.0, 0, None), rgb)


def all_evidence(wi, mask: np.ndarray, feats: dict, art: dict, bg_tol: float = 3.0) -> dict[str, np.ndarray]:
    """Every evidence image for one inspected image."""
    rgb, gray = wi.rgb, wi.gray
    return {
        "sharpness": sharpness_evidence(rgb, gray, mask),
        "noise": noise_evidence(rgb, gray),
        "background": background_evidence(rgb, art["de_white"], art["regions"].background, bg_tol),
        "clipping": clipping_evidence(rgb),
        "framing": framing_evidence(rgb, mask, feats["frame_fill_product"], feats["frame_offset_product"]),
        "text": text_evidence(rgb, art["text_boxes"], art["regions"].product),
        "border": border_evidence(rgb, feats["border_width_mean"]),
        **({"jpeg": jpeg_evidence(rgb, art["jpeg_map"])} if "jpeg_map" in art else {}),
    }
