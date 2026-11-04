"""Phase 3: segment (hybrid) + measure every synthetic and real-holdout image; validate the measures.

Outputs
  data/features/features.parquet       one row per image: labels/meta + seg_* + global and product-aware features
  data/masks_pred/hybrid/*.png         cached inspection masks
  results/measure_validation.json      Spearman ρ / AUC of each measure vs the known defect parameter
                                       (train+val only — test stays untouched for Phase 4), global vs product-aware
  reports/figures/measure_validation.png, evidence_grid.png
Usage: python scripts/extract_features.py [--quick] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import manifest
from shelfready.config import load_config, set_seed
from shelfready.io import make_working_copy, read_image, write_image
from shelfready.measure.pipeline import measure_all
from shelfready.segment.select import segment_for_inspection
from shelfready.versions import run_metadata

CODES = [f"D{i:02d}" for i in range(1, 11)]


def _worker_init() -> None:
    os.environ["SHELFREADY_ORT_THREADS"] = "1"
    cv2.setNumThreads(1)


def featurise(args) -> dict:
    """Segment + measure one image. Returns its feature row (timings in ms included)."""
    row, side = args
    t0 = time.perf_counter()
    wi = make_working_copy(read_image(ROOT / row["image_path"]), side)
    t1 = time.perf_counter()
    mask, seg_info = segment_for_inspection(wi.rgb)
    t2 = time.perf_counter()
    feats, _ = measure_all(wi, mask)
    t3 = time.perf_counter()
    write_image(ROOT / "data/masks_pred/hybrid" / f"{row['image_id']}.png", mask)
    return {**row, **seg_info, **feats,
            "ms_load": (t1 - t0) * 1e3, "ms_segment": (t2 - t1) * 1e3, "ms_measure": (t3 - t2) * 1e3}


# ---------------------------------------------------------------- validation of measures
# (check, defect code, [(feature, which set)], target kind)
CHECKS = [
    ("sharpness: Laplacian variance", "D01", [("sharp_lapvar_global", "global"), ("sharp_lapvar_edge", "product_aware")]),
    ("sharpness: Tenengrad", "D01", [("sharp_tenengrad_global", "global"), ("sharp_tenengrad_edge", "product_aware")]),
    ("sharpness: FFT high-frequency ratio", "D01", [("sharp_fft_global", "global"), ("sharp_fft_product", "product_aware")]),
    ("noise σ (Immerkær)", "D02", [("noise_sigma_global", "global"), ("noise_sigma_bg", "product_aware")]),
    ("exposure: mean L*", "D03", [("exp_meanL_global", "global"), ("exp_meanL_product", "product_aware")]),
    ("contrast: RMS of L*", "D04", [("con_rms_global", "global"), ("con_rms_product", "product_aware")]),
    ("colour cast: chroma", "D05", [("cast_chroma_global", "global"), ("cast_chroma_bg", "product_aware")]),
    ("background: white fraction", "D06", [("bg_white_frac_global", "global"), ("bg_white_frac_bg", "product_aware")]),
    ("framing: fill ratio", "D07", [("frame_fill_global", "global"), ("frame_fill_product", "product_aware")]),
    ("resolution: longest side", "D08", [("res_longest", "global"), ("res_longest", "product_aware")]),
    ("exposure: 95th percentile L*", "D03", [("exp_p95_global", "global"), ("exp_p95_product", "product_aware")]),
    ("exposure: clipped highlights", "D03", [("exp_clip_high_global", "global"), ("exp_clip_high_product", "product_aware")]),
    ("text: candidate area", "D09", [("text_area_global", "global"), ("text_area_bg", "product_aware")]),
    ("text: stroke density", "D09", [("text_stroke_global", "global"), ("text_stroke_bg", "product_aware")]),
    ("border: band width", "D10", [("border_width_mean", "global"), ("border_width_mean", "product_aware")]),
]


def validate(df: pd.DataFrame) -> dict:
    """For each check: images that are clean or carry ONLY that defect (train+val).

    ρ = Spearman correlation of the measure with the defect severity (0 = clean … 3 = severe);
    for exposure the severity is signed (under = −, over = +). AUC = how well the measure alone
    separates defective from clean images (direction-free: max(AUC, 1−AUC)).
    """
    out = {}
    syn = df[(df["source"] == "synthetic") & df["split"].isin(["train", "val"])]
    for name, code, feats in CHECKS:
        sub = syn[(syn["n_defects"] == 0) | ((syn["n_defects"] == 1) & (syn[code] > 0))].copy()
        sev = sub[code].astype(float)
        if code == "D03":
            direction = sub["params"].map(lambda p: json.loads(p).get("D03", {}).get("direction", ""))
            sev = np.where(direction == "under", -sev, sev)
        y = (sub[code] > 0).astype(int)
        entry = {"n": int(len(sub)), "n_defective": int(y.sum())}
        clean_mask = (sub["n_defects"] == 0).to_numpy()
        for feat, kind in feats:
            x = sub[feat].astype(float)
            rho = spearmanr(x, sev).statistic
            # Two-sided defects (exposure): detection uses the distance from the clean median
            xd = (x - x[clean_mask].median()).abs() if code == "D03" else x
            auc = roc_auc_score(y, xd) if 0 < y.sum() < len(y) else float("nan")
            entry[kind] = {"feature": feat, "spearman": float(rho), "auc": float(max(auc, 1 - auc))}
        out[name] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_seed(cfg["seed"])
    side = cfg["preprocess"]["working_longest_side"]
    man = ROOT / "data" / "manifests"
    synth = pd.read_csv(manifest("synthetic", args.quick)).assign(source="synthetic")
    hold = pd.read_csv(man / "real_holdout.csv", keep_default_na=False)
    hold = hold.assign(source="real_holdout", split="real_holdout", is_clean=False, n_defects=-1, params="{}",
                       defects="", variant=0, source_id=hold["image_id"])
    for c in CODES:  # unlabelled holdout rows get -1 (unknown) instead of a fake 0
        hold[c] = pd.to_numeric(hold[c], errors="coerce").fillna(-1).astype(int)
    keep = ["image_id", "source_id", "source", "split", "image_path", "is_clean", "n_defects", "defects", "params"] + CODES
    rows = pd.concat([synth[keep], hold[keep]], ignore_index=True)
    if args.quick:
        rows = pd.concat([g.sample(min(len(g), 60), random_state=0) for _, g in rows.groupby("source")])
    out_dir = ROOT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_quick" if args.quick else ""

    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as ex:
        recs = list(tqdm(ex.map(featurise, [(r, side) for r in rows.to_dict("records")], chunksize=4),
                         total=len(rows), desc="segment + measure"))
    df = pd.DataFrame(recs)
    df.to_parquet(out_dir / f"features{tag}.parquet", index=False)

    res = ROOT / "results" / ("quick" if args.quick else "")
    fig = ROOT / cfg["paths"]["figures"] / ("quick" if args.quick else "")
    res.mkdir(parents=True, exist_ok=True)
    val = validate(df)
    feat_cols = [c for c in df.columns if c.split("_")[0] in
                 ("sharp", "noise", "exp", "con", "cast", "bg", "frame", "res", "text", "border", "seg")]
    result = {"meta": run_metadata(cfg["seed"]),
              "protocol": "train+val synthetic images that are clean or carry only the checked defect; "
                          "Spearman ρ vs severity (0..3; exposure signed), AUC defective-vs-clean (direction-free).",
              "n_images_featurised": int(len(df)), "n_features": len(feat_cols),
              "ms_per_image_parallel_workers": {k: float(df[k].mean()) for k in ("ms_segment", "ms_measure")},
              "checks": val}
    (res / "measure_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    from shelfready.report.figures import evidence_grid, measure_validation_figure
    measure_validation_figure(val, fig / "measure_validation.png")
    evidence_grid(df[df["source"] == "synthetic"], side, fig / "evidence_grid.png")
    print(json.dumps({k: {kk: (v[kk]["spearman"], v[kk]["auc"]) for kk in ("global", "product_aware")}
                      for k, v in val.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
