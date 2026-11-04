"""Dataset statistics (results/dataset_stats.json) and the defect-examples figure."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shelfready.data.synth_defects import CODES, DEFECT_FUNCS, base_render
from shelfready.io import read_image


def dataset_stats(curated: pd.DataFrame, clean: pd.DataFrame, synth: pd.DataFrame,
                  finegrain: pd.DataFrame | None, active: list[str], light_L: float = 75.0) -> dict:
    """Counts per defect × severity × split, plus curation and source summaries."""
    splits = ["train", "val", "test"]
    per_defect = {}
    for c in active:
        per_defect[f"{c}_{CODES[c]}"] = {
            s: {f"sev{v}": int(((synth["split"] == s) & (synth[c] == v)).sum()) for v in (1, 2, 3)}
            for s in splits}
    reasons = curated["reject_reason"].replace("", "kept").str.split(";").explode().value_counts()
    return {
        "curation": {
            "candidates_checked": int(len(curated)),
            "kept": int(curated["kept"].sum()),
            "outcome_counts": {k: int(v) for k, v in reasons.items()},
            "kept_product_types": int(clean["product_type"].nunique()),
            "kept_light_products_meanL_gt_75": int((clean["product_mean_L"] > light_L).sum()),
        },
        "sources_per_split": {s: int((clean["split"] == s).sum()) for s in splits},
        "synthetic_images_per_split": {s: int((synth["split"] == s).sum()) for s in splits},
        "clean_variants_per_split": {s: int(((synth["split"] == s) & synth["is_clean"]).sum()) for s in splits},
        "n_defects_distribution": {str(k): int(v) for k, v in synth["n_defects"].value_counts().sort_index().items()},
        "cutoff_variants": int(synth["cutoff"].sum()),
        "per_defect_severity_split": per_defect,
        "finegrain": None if finegrain is None else {
            "masks": int(len(finegrain)), "unique_images": int(finegrain["image_id"].nunique())},
    }


def defect_examples_figure(clean_rgb: np.ndarray, mask: np.ndarray, dcfg: dict, ctx: dict,
                           out: Path, seed: int) -> None:
    """Grid: one row per defect, columns = clean + severities 1/2/3 (same source image)."""
    active = dcfg["active"]
    base = {"flip": False, "fill": 0.9, "cx": 0.0, "cy": 0.0}
    img0, m0 = base_render(clean_rgb, mask, base)
    fig, axes = plt.subplots(len(active), 4, figsize=(8, 2.1 * len(active)))
    for r, code in enumerate(active):
        axes[r, 0].imshow(img0)
        axes[r, 0].set_ylabel(f"{code}\n{CODES[code]}", fontsize=8)
        for sev in (1, 2, 3):
            rng = np.random.default_rng(seed + r)  # same random choices (kind/style) across severities
            img, _, info = DEFECT_FUNCS[code](img0, m0, sev, rng, dcfg["defects"][code], ctx)
            axes[r, sev].imshow(img)
            detail = ", ".join(f"{k}={v}" for k, v in info.items()
                               if k in ("kind", "style", "direction", "tint", "cutoff", "longest_side"))
            axes[r, sev].set_title(f"sev {sev}" + (f" ({detail})" if detail else ""), fontsize=6)
    axes[0, 0].set_title("clean", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
