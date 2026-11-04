"""Phase 2b: hybrid segmenter H = S1 if IoU(S1, S3) ≥ τ else S3, with τ chosen on VAL.

Rationale: S1 is precise and fast on plain backgrounds; S3 (U²-Net-p) is robust on textured ones.
When the two independent methods agree, S1's sharper outline is trusted; otherwise S3 is used.
τ is picked on val (macro-mean IoU over composites/clean/degraded) and the hybrid is then scored
once on test using the S1/S3 masks cached by eval_segmentation.py.
Writes the 'hybrid' block into results/segmentation.json and τ into results/segmenter_choice.json.
Usage: python scripts/select_segmenter.py [--quick] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from eval_segmentation import (_worker_init, build_composites, finegrain_items, load_pair, synthetic_items)
from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import manifest
from shelfready.config import load_config
from shelfready.segment.classical import segment_classical
from shelfready.segment.learned import segment_learned
from shelfready.segment.postprocess import iou
from shelfready.versions import run_metadata

TAUS = [round(t, 2) for t in np.arange(0.50, 1.0001, 0.05)]


def _val_one(args) -> dict:
    item, s1_cfg, s3_cfg, side = args
    rgb, gt = load_pair(item, side)
    m1, m3 = segment_classical(rgb, s1_cfg), segment_learned(rgb, s3_cfg)
    return {"set": item["set"], "agree": iou(m1, m3), "iou_s1": iou(m1, gt), "iou_s3": iou(m3, gt)}


def hybrid_scores(df: pd.DataFrame, tau: float) -> pd.Series:
    """IoU of the hybrid per image for a given τ."""
    return np.where(df["agree"] >= tau, df["iou_s1"], df["iou_s3"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config()
    seg, side, seed = cfg["segmentation"], cfg["preprocess"]["working_longest_side"], cfg["seed"]
    res_dir = ROOT / "results" / ("quick" if args.quick else "")
    seg_json = json.loads((res_dir / "segmentation.json").read_text(encoding="utf-8"))
    s1_cfg = {**seg["s1"], **seg_json["s1_selected"]}
    man = ROOT / "data" / "manifests"
    clean, synth = pd.read_csv(manifest("clean", args.quick)), pd.read_csv(manifest("synthetic", args.quick))

    # ---- choose τ on val
    val = build_composites(clean, "val", cfg["defects"], seed) + synthetic_items(synth, clean, "val")
    if args.quick:
        val = val[::25]
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as ex:
        vdf = pd.DataFrame(list(tqdm(ex.map(_val_one, [(it, s1_cfg, seg["s3"], side) for it in val], chunksize=4),
                                     total=len(val), desc="val S1+S3")))
    curve = {t: float(vdf.assign(h=hybrid_scores(vdf, t)).groupby("set")["h"].mean().mean()) for t in TAUS}
    tau = max(curve, key=curve.get)
    val_ref = {m: float(vdf.groupby("set")[f"iou_{m}"].mean().mean()) for m in ("s1", "s3")}

    # ---- score on test from cached masks (eval_segmentation.py saved them)
    per = pd.read_csv(res_dir / "segmentation_per_image.csv")
    test_items = {it["image_id"]: it for it in build_composites(clean, "test", cfg["defects"], seed)
                  + synthetic_items(synth, clean, "test") + finegrain_items(pd.read_csv(man / "finegrain.csv"))}
    rows = []
    for iid in tqdm(per["image_id"].unique(), desc="test hybrid"):
        p1, p3 = ROOT / "data/masks_pred/S1" / f"{iid}.png", ROOT / "data/masks_pred/S3" / f"{iid}.png"
        if not (p1.exists() and p3.exists()):
            continue
        m1, m3 = cv2.imread(str(p1), 0), cv2.imread(str(p3), 0)
        _, gt = load_pair(test_items[iid], side)
        agree = iou(m1, m3)
        h = m1 if agree >= tau else m3
        rows.append({"image_id": iid, "set": test_items[iid]["set"], "agree": agree, "used": "S1" if agree >= tau else "S3",
                     "iou": iou(h, gt), "dice": 2 * iou(h, gt) / (1 + iou(h, gt))})
    tdf = pd.DataFrame(rows)
    hybrid = {
        "rule": "H = S1 if IoU(S1,S3) >= tau else S3",
        "tau_selected_on_val": tau,
        "val_macro_iou_by_tau": {str(k): v for k, v in curve.items()},
        "val_macro_iou_S1": val_ref["s1"], "val_macro_iou_S3": val_ref["s3"], "n_val": len(vdf),
        "test": {s: {"iou_mean": float(g["iou"].mean()), "dice_mean": float(g["dice"].mean()),
                     "share_S1_used": float((g["used"] == "S1").mean()), "n": int(len(g))} for s, g in tdf.groupby("set")},
        "ms_per_image_note": "≈ S1 ms + S3 ms (both always run)",
    }
    seg_json["hybrid"] = hybrid
    (res_dir / "segmentation.json").write_text(json.dumps(seg_json, indent=2), encoding="utf-8")
    (res_dir / "segmenter_choice.json").write_text(json.dumps(
        {"meta": run_metadata(seed), "segmenter": "hybrid", "tau": tau, "s1_config": s1_cfg}, indent=2), encoding="utf-8")
    print(json.dumps({"tau": tau, "val": curve, "test": hybrid["test"]}, indent=1))
    return 0


if __name__ == "__main__":
    os.chdir(ROOT)
    raise SystemExit(main())
