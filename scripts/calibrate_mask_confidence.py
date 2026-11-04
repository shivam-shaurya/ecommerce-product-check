"""Choose fix.min_mask_confidence on VAL: the lowest hybrid-mask confidence at which background whitening
is still safe (true mask IoU ≥ 0.9 for ≥ 95% of the images accepted).

Uses the val composite benchmark (every val source × 6 background styles, exact GT masks) plus the
natural val D06 images. Writes results/mask_confidence_calibration.json.
Usage: PYTHONPATH=scripts python scripts/calibrate_mask_confidence.py [--workers N]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from eval_segmentation import _worker_init, build_composites, load_pair
from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import load_config
from shelfready.segment.postprocess import iou
from shelfready.segment.select import segment_for_inspection
from shelfready.versions import run_metadata


def _one(args) -> dict:
    item, side = args
    rgb, gt = load_pair(item, side)
    mask, info = segment_for_inspection(rgb)
    return {"style": item.get("style", "natural"), "conf": info["seg_confidence"], "iou": iou(mask, gt)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config()
    side = cfg["preprocess"]["working_longest_side"]
    clean = pd.read_csv(ROOT / "data/manifests/clean.csv")
    items = build_composites(clean, "val", cfg["defects"], cfg["seed"])
    synth = pd.read_csv(ROOT / "data/manifests/synthetic.csv")
    for r in synth[(synth["split"] == "val") & (synth["D06"] > 0)].itertuples():
        items.append({"set": "natural", "image_id": r.image_id, "image_path": str(ROOT / r.image_path),
                      "gt_path": str(ROOT / r.gt_mask_path)})
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as ex:
        d = pd.DataFrame(list(tqdm(ex.map(_one, [(it, side) for it in items], chunksize=4), total=len(items))))
    table = []
    for t in np.round(np.arange(0.3, 0.96, 0.05), 2):
        acc = d[d["conf"] >= t]
        table.append({"threshold": float(t), "accepted_share": float(len(acc) / len(d)),
                      "share_good_masks_iou_ge_0.9": float((acc["iou"] >= 0.9).mean()) if len(acc) else float("nan")})
    tb = pd.DataFrame(table)
    ok = tb[tb["share_good_masks_iou_ge_0.9"] >= 0.95]
    chosen = float(ok["threshold"].min()) if len(ok) else float(tb["threshold"].max())
    by_style = d.assign(acc=d["conf"] >= chosen).groupby("style").agg(
        accepted=("acc", "mean"), mean_iou=("iou", "mean")).round(3).to_dict(orient="index")
    out = {"meta": run_metadata(cfg["seed"]), "n_val": int(len(d)), "chosen_min_mask_confidence": chosen,
           "rule": "lowest threshold where >= 95% of accepted masks have IoU >= 0.9 (val composites + val D06)",
           "table": table, "accepted_by_style_at_chosen": by_style}
    (ROOT / "results" / "mask_confidence_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(tb.to_string(index=False))
    print("chosen:", chosen, by_style)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
