"""Automatic curation of candidate clean images + contact sheets for a human spot-check."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from shelfready.colorspace import border_strip, delta_e_from_white
from shelfready.data.gt_masks import compute_gt_mask, make_clean_reference
from shelfready.io import read_image, write_image

WORK_SIDE = 1200  # candidates are analysed at this longest side


def border_white_fraction(rgb: np.ndarray, strip_fraction: float, de_max: float) -> float:
    """Share of the outer border strip whose ΔE from pure white is below `de_max`."""
    strip = border_strip(rgb.shape[:2], strip_fraction)
    return float((delta_e_from_white(rgb)[strip] < de_max).mean())


def resize_longest(rgb: np.ndarray, side: int) -> np.ndarray:
    """Shrink (never enlarge) so the longest side is `side`."""
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return rgb
    # Interpolation: INTER_AREA averages source pixels → no aliasing when shrinking
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def check_candidate(rgb: np.ndarray, cfg: dict) -> tuple[dict, np.ndarray | None, np.ndarray]:
    """Run all curation checks on one image. Returns (stats incl. reject_reason, mask or None, resized rgb)."""
    cur, gtp = cfg["curation"], cfg["gt_mask"]
    reasons, stats, mask = [], {}, None
    if max(rgb.shape[:2]) < cur["min_longest_side"]:
        reasons.append("too_small")
    small = resize_longest(rgb, WORK_SIDE)
    stats["border_white_fraction"] = border_white_fraction(small, cur["border_strip_fraction"], cur["border_delta_e_max"])
    if stats["border_white_fraction"] < cur["min_border_white_fraction"]:
        reasons.append("border_not_white")
    else:  # a white-distance mask only makes sense on a white background
        m = compute_gt_mask(small, gtp)
        stats.update(fg_fraction=m.fg_fraction, n_components=m.n_components,
                     largest_share=m.largest_share, edge_contact=m.edge_contact)
        reasons += m.reasons
        mask = m.mask
        if m.fg_fraction > 0:
            prod = small[m.mask > 0].reshape(1, -1, 3).astype(np.float32) / 255
            # Mean L* of the product: high values = white/light products, the hardest segmentation case
            stats["product_mean_L"] = float(cv2.cvtColor(prod, cv2.COLOR_RGB2LAB)[0, :, 0].mean())
    stats["reject_reason"] = ";".join(reasons)
    return stats, mask, small


def curate(cand: pd.DataFrame, root: Path, cfg: dict, target: int, seed: int) -> pd.DataFrame:
    """Check every downloaded candidate, keep up to `target` (category-balanced), write clean refs + masks.

    Returns one row per candidate with `kept`, `reject_reason`, and for kept rows
    `source_id`, `clean_path`, `mask_path`.
    """
    rows = []
    todo = cand[cand["downloaded"].astype(bool)]
    for _, r in tqdm(todo.iterrows(), total=len(todo), desc="curate: check"):
        row = {"image_id": r["image_id"], "product_type": r["product_type"], "raw_path": r["local_path"],
               "orig_w": int(r["width"]), "orig_h": int(r["height"])}
        try:
            stats, _, _ = check_candidate(read_image(root / r["local_path"]), cfg)
        except ValueError:
            stats = {"reject_reason": "unreadable"}
        rows.append({**row, **stats})
    df = pd.DataFrame(rows)

    # Round-robin over product types so the kept set stays category-balanced (seeded)
    ok = df[df["reject_reason"] == ""].sample(frac=1.0, random_state=seed)
    ok = ok.assign(_rank=ok.groupby("product_type").cumcount()).sort_values(["_rank", "product_type"], kind="stable")
    keep_ids = set(ok["image_id"].head(target))
    df["kept"] = df["image_id"].isin(keep_ids)
    df.loc[(df["reject_reason"] == "") & ~df["kept"], "reject_reason"] = "over_target"
    df["source_id"] = np.where(df["kept"], "src_" + df["image_id"].astype(str), "")
    df["clean_path"] = np.where(df["kept"], "data/clean/" + df["source_id"] + ".png", "")
    df["mask_path"] = np.where(df["kept"], "data/masks/" + df["source_id"] + ".png", "")

    # Second pass: build the normalised clean reference + GT mask for kept images only
    for _, r in tqdm(df[df["kept"]].iterrows(), total=int(df["kept"].sum()), desc="curate: references"):
        if (root / r["clean_path"]).exists() and (root / r["mask_path"]).exists():
            continue  # cached
        _, mask, small = check_candidate(read_image(root / r["raw_path"]), cfg)
        ref, mref = make_clean_reference(small, mask, cfg["clean_reference"])
        write_image(root / r["clean_path"], ref)
        write_image(root / r["mask_path"], mref)
    return df


def contact_sheet(paths: list[Path], labels: list[str], out: Path, cols: int = 8, thumb: int = 160,
                  masks: list[Path] | None = None) -> None:
    """Grid of thumbnails with a caption under each (optionally the mask outline drawn in red)."""
    n = len(paths)
    rows = max(1, int(np.ceil(n / cols)))
    cap = 18
    sheet = np.full((rows * (thumb + cap), cols * thumb, 3), 255, np.uint8)
    for i, p in enumerate(paths):
        img = resize_longest(read_image(p), thumb)
        if masks is not None:
            m = cv2.imread(str(masks[i]), cv2.IMREAD_GRAYSCALE)
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            # Contour tracing: draw the mask boundary so the spot-check shows where the mask is
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            img = img.copy()
            cv2.drawContours(img, cnts, -1, (255, 0, 0), 1)
        y, x = (i // cols) * (thumb + cap), (i % cols) * thumb
        h, w = img.shape[:2]
        sheet[y:y + h, x:x + w] = img
        cv2.putText(sheet, labels[i][:24], (x + 2, y + thumb + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1,
                    cv2.LINE_AA)
    write_image(out, sheet)
