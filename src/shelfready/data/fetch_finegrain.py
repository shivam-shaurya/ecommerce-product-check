"""Download finegrain-product-masks-lite (MIT licence) and unpack images + masks.

Source: https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite
103 real product photos (UGC, studio lifestyle, packshot) with 120 pixel-accurate masks.
Used for (a) the real-world holdout and (b) segmentation evaluation on real photos (Phase 2).
"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from shelfready.colorspace import border_strip, delta_e_from_white
from shelfready.data.fetch_abo import _download


def _decode(blob: bytes, flags: int) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(blob, np.uint8), flags)
    if arr is None:
        raise ValueError("could not decode image bytes")
    return arr


def fetch_finegrain(root: Path, url: str, manifest_path: Path) -> pd.DataFrame:
    """Download the parquet (cached), write images/masks as PNG, return one row per mask.

    Several rows can share one image (one mask per product), so images are de-duplicated by
    content hash: `image_id` identifies the photo, `mask_id` the individual mask.
    """
    raw = root / "data" / "raw" / "finegrain"
    parquet = raw / "finegrain-product-masks-lite.parquet"
    if not _download(url, parquet, timeout=300):
        raise RuntimeError("finegrain download failed")
    df = pd.read_parquet(parquet)
    rows = []
    for i, r in df.iterrows():
        img_bytes = r["image"]["bytes"]
        image_id = "fg_" + hashlib.md5(img_bytes).hexdigest()[:10]
        img_path = raw / "images" / f"{image_id}.png"
        bgr = _decode(img_bytes, cv2.IMREAD_COLOR)
        if not img_path.exists():
            img_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_path), bgr)
        mask = _decode(r["mask"]["bytes"], cv2.IMREAD_GRAYSCALE)
        mask_path = raw / "masks" / f"{image_id}_m{i:03d}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mask_path), mask)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        strip = border_strip(mask.shape, 0.02)
        rows.append({
            "mask_id": f"{image_id}_m{i:03d}",
            "image_id": image_id,
            "image_path": img_path.relative_to(root).as_posix(),
            "mask_path": mask_path.relative_to(root).as_posix(),
            "width": bgr.shape[1],
            "height": bgr.shape[0],
            "mask_fraction": float((mask > 127).mean()),
            # Hint only (not a label): share of the border that is near-white, high for packshots
            "border_white_fraction": float((delta_e_from_white(rgb)[strip] < 6.0).mean()),
            "licence": "MIT",
            "accessed": date.today().isoformat(),
        })
    out = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(manifest_path, index=False)
    return out
