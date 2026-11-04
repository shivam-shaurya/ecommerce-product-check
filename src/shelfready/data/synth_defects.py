"""Synthetic defect generator (PROJECT_BRIEF.md 7.2), driven by configs/defects.yaml.

Every variant starts from a compliant *base render* of a clean reference (random flip, fill
ratio 0.87–0.95, ≤2% centre shift), so clean variants of one source are not exact duplicates.
The base render is fully described by `base` params and is the clean reference for PSNR/SSIM.
Defects are then applied in the configured order. Each defect function returns the new image,
the (possibly transformed) product mask and an `info` dict with the exact parameters used.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from shelfready.data.gt_masks import bbox, composite, feathered_alpha
from shelfready.io import read_image, write_image

CODES = {f"D{i:02d}": n for i, n in enumerate(
    ["", "BLUR", "NOISE", "EXPOSURE", "LOW_CONTRAST", "COLOR_CAST", "NON_WHITE_BG",
     "FRAMING", "LOW_RES", "TEXT_WATERMARK", "BORDER", "JPEG"]) if i}

Defect = tuple[np.ndarray, np.ndarray, dict]


# ---------------------------------------------------------------- geometry helper
def place_product(rgb: np.ndarray, mask: np.ndarray, size: int, fill: float,
                  cx: float = 0.0, cy: float = 0.0, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Re-render the product on a white `size`×`size` canvas.

    fill: product longest side / canvas side. cx, cy: centre offset as a fraction of the
    canvas (0 = centred). Parts pushed outside the canvas are cut off (used for D07 cut-off).
    """
    x0, y0, x1, y1 = bbox(mask)
    crop, mcrop = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    if flip:  # geometric transform: horizontal mirror
        crop, mcrop = crop[:, ::-1], mcrop[:, ::-1]
    s = fill * size / max(crop.shape[:2])
    nw, nh = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
    # Interpolation: area averaging when shrinking, bicubic when enlarging
    crop = cv2.resize(np.ascontiguousarray(crop), (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    mcrop = cv2.resize(np.ascontiguousarray(mcrop), (nw, nh), interpolation=cv2.INTER_NEAREST)
    ox = int(round(size / 2 + cx * size - nw / 2))
    oy = int(round(size / 2 + cy * size - nh / 2))
    canvas = np.full((size, size, 3), 255, np.uint8)
    mfull = np.zeros((size, size), np.uint8)
    # Clip the pasted rectangle to the canvas
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    w, h = min(nw - sx0, size - dx0), min(nh - sy0, size - dy0)
    if w > 0 and h > 0:
        canvas[dy0:dy0 + h, dx0:dx0 + w] = crop[sy0:sy0 + h, sx0:sx0 + w]
        mfull[dy0:dy0 + h, dx0:dx0 + w] = mcrop[sy0:sy0 + h, sx0:sx0 + w]
    return canvas, mfull


def base_render(clean: np.ndarray, mask: np.ndarray, base: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compliant re-render of a clean reference from stored `base` params (deterministic)."""
    return place_product(clean, mask, clean.shape[0], base["fill"], base["cx"], base["cy"], base["flip"])


def sample_base(rng: np.random.Generator) -> dict:
    """Random compliant base-render parameters."""
    return {"flip": bool(rng.random() < 0.5), "fill": float(rng.uniform(0.87, 0.95)),
            "cx": float(rng.uniform(-0.02, 0.02)), "cy": float(rng.uniform(-0.02, 0.02))}


# ---------------------------------------------------------------- defects
def d01_blur(rgb, mask, sev, rng, p, ctx) -> Defect:
    kind = str(rng.choice(["gaussian", "motion"]))
    if kind == "gaussian":
        sigma = float(p["gaussian_sigma"][sev])
        # Gaussian low-pass filter: removes high frequencies (fine detail, edges)
        return cv2.GaussianBlur(rgb, (0, 0), sigma), mask, {"kind": kind, "sigma": sigma}
    k = int(p["motion_kernel_px"][sev])
    angle = float(rng.uniform(0, 180))
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), angle, 1.0)
    kern = cv2.warpAffine(kern, rot, (k, k))
    kern /= kern.sum()
    # Convolution with a line kernel: simulates camera shake along one direction
    return cv2.filter2D(rgb, -1, kern), mask, {"kind": kind, "kernel_px": k, "angle": angle}


def d02_noise(rgb, mask, sev, rng, p, ctx) -> Defect:
    kind = str(rng.choice(["gaussian", "salt_pepper"]))
    if kind == "gaussian":
        sigma = float(p["gaussian_sigma_255"][sev])
        # Additive white Gaussian noise (sensor noise model)
        out = np.clip(rgb.astype(np.float32) + rng.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)
        return out, mask, {"kind": kind, "sigma": sigma}
    frac = float(p["salt_pepper_fraction"][sev])
    out = rgb.copy()
    hit = rng.random(rgb.shape[:2]) < frac
    salt = rng.random(rgb.shape[:2]) < 0.5
    # Impulse (salt-and-pepper) noise: random pixels forced to black or white
    out[hit & salt] = 255
    out[hit & ~salt] = 0
    return out, mask, {"kind": kind, "fraction": frac}


def d03_exposure(rgb, mask, sev, rng, p, ctx) -> Defect:
    direction = str(rng.choice(["under", "over"]))
    x = rgb.astype(np.float32) / 255.0
    if direction == "under":
        g = float(p["under_gamma"][sev])
        # Gamma > 1 darkens mid-tones (pure white stays white)
        return (255 * x ** g).astype(np.uint8), mask, {"direction": direction, "gamma": g}
    g, gain = float(p["over_gamma"][sev]), float(p["over_gain"][sev])
    # Gamma < 1 brightens; gain > 1 pushes highlights past 255 → clipping
    out = np.clip(255 * (x ** g) * gain, 0, 255).astype(np.uint8)
    return out, mask, {"direction": direction, "gamma": g, "gain": gain}


def d04_low_contrast(rgb, mask, sev, rng, p, ctx) -> Defect:
    f = float(p["contrast_factor"][sev])
    prod = rgb[mask > 0].astype(np.float32)
    mean = prod.mean(axis=0) if len(prod) else np.full(3, 127.0)
    # Contrast compression around the product mean: out = mean + f·(in − mean)
    squashed = np.clip(mean + f * (rgb.astype(np.float32) - mean), 0, 255)
    # Applied to the product only (feathered), so the white background is untouched
    out = composite(squashed, rgb, feathered_alpha(mask, 1.0))
    return out, mask, {"factor": f}


def d05_color_cast(rgb, mask, sev, rng, p, ctx) -> Defect:
    tint = str(rng.choice(sorted(p["tints"])))
    gains = np.array(p["tints"][tint][sev], np.float32)
    # Per-channel gains: models a wrong white balance; white background turns tinted
    out = np.clip(rgb.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return out, mask, {"tint": tint, "gains": gains.tolist()}


def _random_colour(rng) -> np.ndarray:
    hsv = np.array([[[rng.integers(0, 180), rng.integers(70, 200), rng.integers(120, 245)]]], np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def make_background(style: str, size: tuple[int, int], rng) -> np.ndarray:
    """Procedural background (float32 RGB). No external images → no licence issue."""
    h, w = size
    if style == "solid":
        return np.broadcast_to(_random_colour(rng), (h, w, 3)).copy()
    if style == "gradient":
        c0, c1 = _random_colour(rng), _random_colour(rng)
        ang = rng.uniform(0, np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx * np.cos(ang) + yy * np.sin(ang))
        t = (t - t.min()) / (np.ptp(t) + 1e-6)
        return c0 * (1 - t[..., None]) + c1 * t[..., None]
    if style == "smooth_noise":
        # Low-resolution random field upsampled with bicubic interpolation → smooth blotches
        small = rng.uniform(0, 255, (6, 6, 3)).astype(np.float32)
        return np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), 0, 255)
    if style == "stripes":
        c0, c1 = _random_colour(rng), _random_colour(rng)
        period = rng.uniform(20, 80)
        ang = rng.uniform(0, np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = 0.5 + 0.5 * np.sin(2 * np.pi * (xx * np.cos(ang) + yy * np.sin(ang)) / period)
        return c0 * (1 - t[..., None]) + c1 * t[..., None]
    if style == "clutter":
        bg = np.broadcast_to(_random_colour(rng) * 0.5 + 127, (h, w, 3)).astype(np.float32).copy()
        for _ in range(int(rng.integers(15, 40))):
            c = tuple(float(v) for v in _random_colour(rng))
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(h // 30, h // 6))
            if rng.random() < 0.5:
                cv2.circle(bg, (x, y), r, c, -1)
            else:
                cv2.rectangle(bg, (x - r, y - r // 2), (x + r, y + r // 2), c, -1)
        return bg
    raise ValueError(style)


def d06_non_white_bg(rgb, mask, sev, rng, p, ctx) -> Defect:
    style = str(rng.choice(p["styles"]))
    h, w = rgb.shape[:2]
    if style == "off_white":
        level = float(p["off_white_level"][sev])
        bg = np.full((h, w, 3), level, np.float32)
        info = {"style": style, "level": level}
    else:
        s = float(p["style_strength"][sev])
        bg = 255.0 * (1 - s) + make_background(style, (h, w), rng) * s
        info = {"style": style, "strength": s}
    # Alpha compositing with the GT mask: product kept, background replaced
    return composite(rgb, bg, feathered_alpha(mask, 1.0)), mask, info


def d07_framing(rgb, mask, sev, rng, p, ctx) -> Defect:
    fill = float(p["product_scale"][sev])
    cutoff = bool(rng.random() < p["cutoff_probability"])
    size = rgb.shape[0]
    if cutoff:
        # Push the product past one edge so 15–35% of it falls outside the frame
        x0, y0, x1, y1 = bbox(mask)
        aspect_w = (x1 - x0) / max(x1 - x0, y1 - y0)
        aspect_h = (y1 - y0) / max(x1 - x0, y1 - y0)
        out_frac = rng.uniform(0.15, 0.35)
        side = str(rng.choice(["left", "right", "top", "bottom"]))
        half_w, half_h = fill * aspect_w / 2, fill * aspect_h / 2
        cx = cy = 0.0
        if side in ("left", "right"):
            cx = (0.5 - half_w + out_frac * 2 * half_w) * (1 if side == "right" else -1)
        else:
            cy = (0.5 - half_h + out_frac * 2 * half_h) * (1 if side == "bottom" else -1)
        info = {"fill": fill, "cutoff": True, "side": side, "outside_fraction": float(out_frac)}
    else:
        m = p["max_shift_fraction"]
        cx, cy = float(rng.uniform(-m, m)), float(rng.uniform(-m, m))
        info = {"fill": fill, "cutoff": False}
    info.update(cx=float(cx), cy=float(cy))
    out, m2 = place_product(rgb, mask, size, fill, cx, cy)
    return out, m2, info


def d08_low_res(rgb, mask, sev, rng, p, ctx) -> Defect:
    target = int(round(p["scale_of_profile_min"][sev] * ctx["profile_min_longest_side"]))
    h, w = rgb.shape[:2]
    s = target / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    # Downsampling with area interpolation: fewer pixels, detail permanently lost
    out = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return out, m2, {"longest_side": target}


PROMO = ["SALE 50% OFF", "FREE SHIPPING", "BEST PRICE", "NEW ARRIVAL", "LIMITED OFFER", "BUY 1 GET 1"]
WATERMARK = ["SAMPLE", "SHOPNAME.COM", "(C) PHOTO", "DEMO STORE"]


def _text_layer(kind: str, size: tuple[int, int], rng) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Binary layer (float 0..1) with the overlay shape, plus its RGB colour."""
    h, w = size
    layer = np.zeros((h, w), np.uint8)  # OpenCV draws text on 8-bit images only
    font = cv2.FONT_HERSHEY_DUPLEX  # Hershey fonts are built into OpenCV: no font licence needed
    if kind == "promo_text":
        text = str(rng.choice(PROMO))
        scale = w * rng.uniform(0.35, 0.6) / cv2.getTextSize(text, font, 1.0, 2)[0][0]
        th = max(2, int(scale * 2))
        (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
        x = int(rng.integers(0, max(1, w - tw)))
        y = int(rng.choice([rng.integers(tht + 5, max(tht + 6, h // 5)), rng.integers(4 * h // 5, h - 5)]))
        cv2.putText(layer, text, (x, y), font, scale, 255, th, cv2.LINE_AA)
        colour = [(220, 20, 20), (0, 0, 0), (20, 40, 200)][int(rng.integers(0, 3))]
    elif kind == "watermark":
        text = str(rng.choice(WATERMARK))
        scale = w * 0.7 / cv2.getTextSize(text, font, 1.0, 3)[0][0]
        th = max(3, int(scale * 2.5))
        (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
        cv2.putText(layer, text, ((w - tw) // 2, (h + tht) // 2), font, scale, 255, th, cv2.LINE_AA)
        # Rotation (affine warp): diagonal watermark across the product
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-35, 35)), 1.0)
        layer = cv2.warpAffine(layer, rot, (w, h))
        colour = (128, 128, 128)
    else:  # logo_shape: a filled badge in a corner with short text
        r = int(w * rng.uniform(0.06, 0.1))
        cx = r + 10 if rng.random() < 0.5 else w - r - 10
        cy = r + 10 if rng.random() < 0.5 else h - r - 10
        cv2.circle(layer, (cx, cy), r, 255, -1)
        text = str(rng.choice(["NEW", "-30%", "HOT"]))
        scale = 1.2 * r / cv2.getTextSize(text, font, 1.0, 2)[0][0]
        (tw, tht), _ = cv2.getTextSize(text, font, scale, 2)
        cv2.putText(layer, text, (cx - tw // 2, cy + tht // 2), font, scale, 0, 2, cv2.LINE_AA)
        colour = (220, 30, 30)
    return layer.astype(np.float32) / 255.0, colour


def d09_text_watermark(rgb, mask, sev, rng, p, ctx) -> Defect:
    kind = str(rng.choice(p["kinds"]))
    opacity = float(p["opacity"][sev])
    layer, colour = _text_layer(kind, rgb.shape[:2], rng)
    a = (layer * opacity)[..., None]
    # Alpha blending of a coloured overlay: opacity < 1 gives a see-through watermark
    out = np.clip(rgb.astype(np.float32) * (1 - a) + np.array(colour, np.float32) * a, 0, 255).astype(np.uint8)
    # Bounding boxes of the overlay (closing joins letters into words) — kept for evaluation/evidence
    blob = cv2.morphologyEx((layer > 0.1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(blob)
    boxes = [[int(v) for v in stats[i, :4]] for i in range(1, n) if stats[i, 4] > 50]
    return out, mask, {"kind": kind, "opacity": opacity, "colour": list(colour), "boxes_xywh": boxes}


def d10_border(rgb, mask, sev, rng, p, ctx) -> Defect:
    wpx = int(p["width_px"][sev])
    colour = _random_colour(rng) if rng.random() < 0.7 else np.zeros(3, np.float32)
    out = rgb.copy()
    out[:wpx], out[-wpx:], out[:, :wpx], out[:, -wpx:] = colour, colour, colour, colour
    m2 = mask.copy()
    m2[:wpx], m2[-wpx:], m2[:, :wpx], m2[:, -wpx:] = 0, 0, 0, 0
    return out, m2, {"width_px": wpx, "colour": [float(c) for c in colour]}


DEFECT_FUNCS: dict[str, Callable[..., Defect]] = {
    "D01": d01_blur, "D02": d02_noise, "D03": d03_exposure, "D04": d04_low_contrast,
    "D05": d05_color_cast, "D06": d06_non_white_bg, "D07": d07_framing, "D08": d08_low_res,
    "D09": d09_text_watermark, "D10": d10_border,
}


# ---------------------------------------------------------------- planning + generation
def allowed_pairs(dcfg: dict) -> list[tuple[str, str]]:
    """All two-defect combinations except the excluded (ambiguous) pairs."""
    excl = {frozenset(p) for p in dcfg["exclude_pairs"]}
    return [p for p in itertools.combinations(dcfg["active"], 2) if frozenset(p) not in excl]


def plan_variants(source_ids: list[str], n_per_source: int, dcfg: dict, seed: int) -> list[dict]:
    """Decide (seeded) which defects/severities every variant gets, following the configured mix."""
    mix = dcfg["mix"]
    probs = np.array([mix["clean_fraction"], mix["single_defect_fraction"], mix["two_defect_fraction"]])
    pairs = allowed_pairs(dcfg)
    plan = []
    for sid in source_ids:
        # Seed per source (not per position): a source's variants are identical in full and --quick runs
        rng = np.random.default_rng([seed, int(hashlib.md5(sid.encode()).hexdigest()[:8], 16)])
        for k in range(n_per_source):
            n_def = int(rng.choice(3, p=probs / probs.sum()))
            if n_def == 0:
                codes = []
            elif n_def == 1:
                codes = [str(rng.choice(dcfg["active"]))]
            else:
                codes = list(pairs[int(rng.integers(len(pairs)))])
            defects = {c: int(rng.integers(1, 4)) for c in codes}
            plan.append({"source_id": sid, "variant": k, "defects": defects,
                         "seed": int(rng.integers(1 << 31)), "base": sample_base(rng)})
    return plan


def generate_variant(clean: np.ndarray, mask: np.ndarray, item: dict, dcfg: dict,
                     ctx: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply the planned defects (in the configured order) to the base render of a clean image."""
    rng = np.random.default_rng(item["seed"])
    img, m = base_render(clean, mask, item["base"])
    infos = {}
    for code in dcfg["apply_order"]:
        if code in item["defects"]:
            img, m, infos[code] = DEFECT_FUNCS[code](img, m, item["defects"][code], rng,
                                                     dcfg["defects"][code], ctx)
    return img, m, infos


def generate_all(clean_df: pd.DataFrame, root: Path, dcfg: dict, n_per_source: int, seed: int,
                 ctx: dict) -> pd.DataFrame:
    """Generate (cached) every planned variant and return the synthetic manifest."""
    plan = plan_variants(sorted(clean_df["source_id"]), n_per_source, dcfg, seed)
    by_id = clean_df.set_index("source_id")
    rows, cache = [], {}
    for item in tqdm(plan, desc="synthesise"):
        sid = item["source_id"]
        if sid not in cache:
            cache.clear()  # plan is grouped by source → keep only the current one in memory
            cache[sid] = (read_image(root / by_id.loc[sid, "clean_path"]),
                          cv2.imread(str(root / by_id.loc[sid, "mask_path"]), cv2.IMREAD_GRAYSCALE))
        clean, mask = cache[sid]
        vid = f"{sid}_v{item['variant']}"
        ip, mp = f"data/synthetic/images/{vid}.png", f"data/synthetic/masks/{vid}.png"
        img, m, infos = generate_variant(clean, mask, item, dcfg, ctx)
        if not (root / ip).exists():
            write_image(root / ip, img)
            write_image(root / mp, m)
        row = {"image_id": vid, "source_id": sid, "variant": item["variant"], "image_path": ip,
               "gt_mask_path": mp, "clean_ref_path": by_id.loc[sid, "clean_path"],
               "clean_ref_mask_path": by_id.loc[sid, "mask_path"], "base_params": json.dumps(item["base"]),
               "width": img.shape[1], "height": img.shape[0], "n_defects": len(item["defects"]),
               "is_clean": not item["defects"],
               "defects": "|".join(f"{c}:{s}" for c, s in sorted(item["defects"].items())),
               "cutoff": bool(infos.get("D07", {}).get("cutoff", False)),
               "text_boxes": json.dumps(infos.get("D09", {}).get("boxes_xywh", [])),
               "params": json.dumps(infos), "seed": item["seed"]}
        for c in dcfg["active"]:
            row[c] = item["defects"].get(c, 0)  # severity 0 = defect absent
        rows.append(row)
    return pd.DataFrame(rows)
