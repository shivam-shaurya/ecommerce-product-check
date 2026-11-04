"""Phase 2: evaluate segmenters S1 (classical), S2 (GrabCut), S3 (U²-Net small / full)  — comparison C2.

Protocol (tuned on val, reported once on test):
  1. S1 ablation on a val subset (one factor at a time around the default): SE shape × size,
     threshold rule, background reference, Canny refinement. The best value per factor is kept.
  2. Test evaluation of all methods on four sets:
       composites — every test source pasted on 6 procedural background styles (exact GT)
       clean      — clean white-background variants (CIRCULAR for S1: GT made by the same idea; upper bound)
       degraded   — variants with other defects (noise, blur, border, …) on white backgrounds
       finegrain  — 103 real photos with human-made masks
  Outputs: results/segmentation.json, results/segmentation_per_image.csv, reports/figures/seg_*.png
Usage: python scripts/eval_segmentation.py [--quick] [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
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
from shelfready.data.synth_defects import d06_non_white_bg
from shelfready.io import make_working_copy, read_image, write_image
from shelfready.segment.classical import segment_classical
from shelfready.segment.confidence import mask_confidence
from shelfready.segment.grabcut import segment_grabcut
from shelfready.segment.learned import ensure_models, segment_learned
from shelfready.segment.postprocess import dice, iou
from shelfready.versions import run_metadata

STYLES = ["off_white", "solid", "gradient", "smooth_noise", "stripes", "clutter"]


# ---------------------------------------------------------------- evaluation sets
def _seed_for(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def build_composites(clean: pd.DataFrame, split: str, dcfg: dict, seed: int) -> list[dict]:
    """Each clean source of `split` composited onto every background style (cached PNGs)."""
    out_dir = ROOT / "data" / "seg_bench" / split
    items = []
    srcs = clean[clean["split"] == split].sort_values("source_id")
    for i, r in enumerate(srcs.itertuples()):
        for j, style in enumerate(STYLES):
            sev = 1 + (i + j) % 3  # severities spread evenly over sources and styles
            path = out_dir / f"{r.source_id}_{style}.png"
            if not path.exists():
                rgb = read_image(ROOT / r.clean_path)
                m = cv2.imread(str(ROOT / r.mask_path), cv2.IMREAD_GRAYSCALE)
                rng = np.random.default_rng(_seed_for(seed, r.source_id, style))
                img, _, _ = d06_non_white_bg(rgb, m, sev, rng, {**dcfg["defects"]["D06"], "styles": [style]}, {})
                write_image(path, img)
            items.append({"set": "composites", "image_id": f"{r.source_id}_{style}", "image_path": str(path),
                          "gt_path": str(ROOT / r.mask_path), "style": style, "severity": sev,
                          "source_id": r.source_id, "product_mean_L": r.product_mean_L})
    return items


def synthetic_items(synth: pd.DataFrame, clean: pd.DataFrame, split: str) -> list[dict]:
    """Clean and degraded (non-D06) synthetic variants of `split`."""
    light = clean.set_index("source_id")["product_mean_L"]
    items = []
    rows = synth[(synth["split"] == split) & (synth["D06"] == 0)]
    for r in rows.itertuples():
        items.append({"set": "clean" if r.is_clean else "degraded", "image_id": r.image_id,
                      "image_path": str(ROOT / r.image_path), "gt_path": str(ROOT / r.gt_mask_path),
                      "defects": r.defects if isinstance(r.defects, str) else "", "source_id": r.source_id,
                      "product_mean_L": float(light[r.source_id])})
    return items


def finegrain_items(fg: pd.DataFrame) -> list[dict]:
    """Real photos; several masks of one photo are merged (union) into one GT."""
    items = []
    for image_id, g in fg.groupby("image_id"):
        items.append({"set": "finegrain", "image_id": image_id, "image_path": str(ROOT / g["image_path"].iloc[0]),
                      "gt_paths": [str(ROOT / p) for p in g["mask_path"]],
                      "border_white": float(g["border_white_fraction"].iloc[0])})
    return items


def load_pair(item: dict, working_side: int) -> tuple[np.ndarray, np.ndarray]:
    """Working-size image and binary GT mask."""
    w = make_working_copy(read_image(item["image_path"]), working_side)
    paths = item.get("gt_paths") or [item["gt_path"]]
    gt = np.zeros(w.original.shape[:2], np.uint8)
    for p in paths:
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m.shape != gt.shape:
            m = cv2.resize(m, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt = np.maximum(gt, (m > 127).astype(np.uint8) * 255)
    if gt.shape != w.rgb.shape[:2]:
        gt = cv2.resize(gt, (w.rgb.shape[1], w.rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return w.rgb, gt


# ---------------------------------------------------------------- ablation (val, parallel)
def ablation_configs(base: dict, ab: dict) -> list[tuple[str, str, dict]]:
    """One-factor-at-a-time variants of the S1 config: (factor, value label, config)."""
    out = [("se", f"{s}-{k}", {**base, "se_shape": s, "close_kernel": k}) for s in ab["se_shapes"] for k in ab["se_sizes"]]
    out += [("threshold", str(t), {**base, "threshold": t}) for t in ab["thresholds"]]
    out += [("reference", r, {**base, "reference": r}) for r in ab["references"]]
    out += [("canny", str(c), {**base, "canny_refine": c}) for c in ab["canny"]]
    return out


def _ablate_one(args) -> list[dict]:
    item, configs, side = args
    rgb, gt = load_pair(item, side)
    return [{"set": item["set"], "factor": f, "value": v, "iou": iou(segment_classical(rgb, c), gt)}
            for f, v, c in configs]


def run_ablation(items: list[dict], base: dict, ab: dict, side: int, workers: int) -> tuple[pd.DataFrame, dict]:
    configs = ablation_configs(base, ab)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in tqdm(ex.map(_ablate_one, [(it, configs, side) for it in items], chunksize=4),
                                 total=len(items), desc="S1 ablation (val)") for r in rs]
    df = pd.DataFrame(rows)
    # Macro mean over sets, so the big composites set does not dominate the choice
    score = df.groupby(["factor", "value", "set"])["iou"].mean().groupby(["factor", "value"]).mean()
    best = {f: score[f].idxmax() for f in score.index.get_level_values(0).unique()}
    tuned = dict(base)
    shape, k = best["se"].split("-")
    tuned.update(se_shape=shape, close_kernel=int(k), reference=best["reference"],
                 canny_refine=best["canny"] == "True",
                 threshold=best["threshold"] if best["threshold"] == "otsu" else float(best["threshold"]))
    return df, tuned


# ---------------------------------------------------------------- test evaluation
def run_methods(rgb: np.ndarray, seg: dict, s1_cfg: dict) -> tuple[dict, dict]:
    """All methods on one image → (masks, ms). S2 time includes the S1 run it is initialised from."""
    masks, ms = {}, {}
    steps = [("S1", lambda: segment_classical(rgb, s1_cfg)),
             ("S1_white", lambda: segment_classical(rgb, {**s1_cfg, "reference": "white"})),
             ("S2", lambda: segment_grabcut(rgb, masks["S1"], seg["s2"])),
             ("S3", lambda: segment_learned(rgb, seg["s3"])),
             ("S3_full", lambda: segment_learned(rgb, seg["s3_full"]))]
    for name, fn in steps:
        t = time.perf_counter()
        masks[name] = fn()
        ms[name] = (time.perf_counter() - t) * 1e3
    ms["S2"] += ms["S1"]
    return masks, ms


def _eval_one(args) -> list[dict]:
    item, seg, s1_cfg, side, pred_dir, save = args
    rgb, gt = load_pair(item, side)
    masks, _ = run_methods(rgb, seg, s1_cfg)
    conf = {"S1": mask_confidence(masks["S1"], [masks["S2"], masks["S3"]])["score"],
            "S3": mask_confidence(masks["S3"], [masks["S1"], masks["S2"]])["score"]}
    meta = {k: v for k, v in item.items() if k not in ("image_path", "gt_path", "gt_paths")}
    rows = []
    for m, mask in masks.items():
        rows.append({**meta, "method": m, "iou": iou(mask, gt), "dice": dice(mask, gt),
                     "confidence": conf.get(m, np.nan)})
        if save:
            write_image(pred_dir / m / f"{item['image_id']}.png", mask)
    return rows


def _worker_init() -> None:
    os.environ["SHELFREADY_ORT_THREADS"] = "1"  # one thread per process: no oversubscription
    cv2.setNumThreads(1)


def evaluate(items: list[dict], seg: dict, s1_cfg: dict, side: int, pred_dir: Path, save_preds: bool,
             workers: int) -> pd.DataFrame:
    """Accuracy of every method on every item (parallel over images; timing is measured separately)."""
    with ProcessPoolExecutor(workers, initializer=_worker_init) as ex:
        jobs = [(it, seg, s1_cfg, side, pred_dir, save_preds) for it in items]
        rows = [r for rs in tqdm(ex.map(_eval_one, jobs, chunksize=2), total=len(jobs), desc="test eval") for r in rs]
    return pd.DataFrame(rows)


def timing(items: list[dict], seg: dict, s1_cfg: dict, side: int) -> pd.DataFrame:
    """Sequential ms/image in this process only (no parallel contention). First image = warm-up, dropped."""
    rows = []
    for k, item in enumerate(tqdm(items, desc="timing (sequential)")):
        rgb, _ = load_pair(item, side)
        _, ms = run_methods(rgb, seg, s1_cfg)
        if k:
            rows += [{"set": item["set"], "method": m, "ms": v} for m, v in ms.items()]
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, tm: pd.DataFrame) -> dict:
    """Nested summary tables for segmentation.json."""
    def table(g):
        return {m: {"iou_mean": float(x["iou"].mean()), "iou_median": float(x["iou"].median()),
                    "dice_mean": float(x["dice"].mean()), "n": int(len(x))}
                for m, x in g.groupby("method")}

    out = {"test": {s: table(g) for s, g in df.groupby("set")},
           "ms_per_image_sequential": {m: {"mean": float(x["ms"].mean()), "median": float(x["ms"].median()),
                                           "n": int(len(x))} for m, x in tm.groupby("method")}}
    comp = df[df["set"] == "composites"]
    out["composites_by_style"] = {st: {m: float(x["iou"].mean()) for m, x in g.groupby("method")}
                                  for st, g in comp.groupby("style")}
    out["composites_by_severity"] = {str(int(sv)): {m: float(x["iou"].mean()) for m, x in g.groupby("method")}
                                     for sv, g in comp.groupby("severity")}
    deg = df[df["set"] == "degraded"].assign(defect=lambda d: d["defects"].str.split("|")).explode("defect")
    deg["defect"] = deg["defect"].str[:3]
    out["degraded_by_defect"] = {d: {m: float(x["iou"].mean()) for m, x in g.groupby("method")}
                                 for d, g in deg.groupby("defect")}
    syn = df[df["set"].isin(["clean", "composites"])].copy()
    syn["product"] = np.where(syn["product_mean_L"] > 75, "light (L*>75)", "other")
    out["light_vs_other_products"] = {f"{s}/{p}": {m: float(x["iou"].mean()) for m, x in g.groupby("method")}
                                      for (s, p), g in syn.groupby(["set", "product"])}
    fg = df[df["set"] == "finegrain"].copy()
    if len(fg):
        fg["background"] = np.where(fg["border_white"] > 0.9, "near-white border", "other background")
        out["finegrain_by_background"] = {b: {m: float(x["iou"].mean()) for m, x in g.groupby("method")}
                                          for b, g in fg.groupby("background")}
    out["confidence"] = {}
    for m in ("S1", "S3"):
        x = df[df["method"] == m].dropna(subset=["confidence"])
        bad = (x["iou"] < 0.8).astype(int)
        out["confidence"][m] = {
            "spearman_conf_vs_iou": float(spearmanr(x["confidence"], x["iou"]).statistic),
            "auc_flag_bad_mask_iou_lt_0.8": float(roc_auc_score(bad, -x["confidence"])) if 0 < bad.sum() < len(bad) else None,
            "share_bad_masks": float(bad.mean())}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    cfg = load_config()
    seed, seg, side = cfg["seed"], cfg["segmentation"], cfg["preprocess"]["working_longest_side"]
    set_seed(seed)
    ensure_models(seg["models"], ROOT / "data" / "models")
    man = ROOT / cfg["paths"]["manifests"]
    tag = "quick" if args.quick else ""
    res, fig = ROOT / "results" / tag, ROOT / cfg["paths"]["figures"] / tag
    res.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(manifest("clean", args.quick))
    synth = pd.read_csv(manifest("synthetic", args.quick))
    fg = pd.read_csv(man / "finegrain.csv")
    rng = np.random.default_rng(seed)

    def pick(items, n):  # seeded subset
        return items if len(items) <= n else [items[i] for i in sorted(rng.choice(len(items), n, replace=False))]

    # 1) ablation on val
    val_c = build_composites(clean, "val", cfg["defects"], seed)
    val_s = synthetic_items(synth, clean, "val")
    n_ab = 10 if args.quick else 120
    val_items = (pick(val_c, n_ab) + pick([i for i in val_s if i["set"] == "clean"], n_ab)
                 + pick([i for i in val_s if i["set"] == "degraded"], n_ab))
    ab_df, s1_tuned = run_ablation(val_items, seg["s1"], seg["ablation"], side, args.workers)
    print("selected S1 config:", {k: s1_tuned[k] for k in ("se_shape", "close_kernel", "threshold", "reference", "canny_refine")})

    # 2) test evaluation
    test_c = build_composites(clean, "test", cfg["defects"], seed)
    test_s = synthetic_items(synth, clean, "test")
    test_items = test_c + test_s + finegrain_items(fg)
    if args.quick:
        test_items = [it for s in ("composites", "clean", "degraded", "finegrain")
                      for it in pick([i for i in test_items if i["set"] == s], 8)]
    # masks are always cached: select_segmenter.py scores the hybrid from them
    df = evaluate(test_items, seg, s1_tuned, side, ROOT / "data" / "masks_pred", True, args.workers)
    df.to_csv(res / "segmentation_per_image.csv", index=False)
    n_time = 4 if args.quick else 16
    tm = timing([it for s in ("composites", "clean", "degraded", "finegrain")
                 for it in pick([i for i in test_items if i["set"] == s], n_time)], seg, s1_tuned, side)

    ab_table = ab_df.groupby(["factor", "value", "set"])["iou"].mean().unstack("set")
    ab_table["macro_mean"] = ab_table.mean(axis=1)
    result = {
        "meta": run_metadata(seed),
        "protocol": "S1 tuned one-factor-at-a-time on a val subset (macro-mean IoU over composites/clean/degraded); "
                    "all methods reported once on test. 'clean' is circular for S1 (upper bound). "
                    "S2 ms includes its S1 initialisation. Images at working size (longest side 1024). "
                    "Accuracy computed in parallel processes; ms/image measured separately, sequentially, "
                    "on a seeded subset of test images (first image dropped as warm-up).",
        "cpu": {"logical_cores": os.cpu_count()},
        "n_val_ablation_images": len(val_items),
        "s1_selected": {k: s1_tuned[k] for k in ("se_shape", "close_kernel", "threshold", "reference", "canny_refine")},
        "ablation_val_iou": {f"{f}={v}": {k: float(x) for k, x in row.items()} for (f, v), row in ab_table.iterrows()},
        **summarise(df, tm),
    }
    (res / "segmentation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    from shelfready.report.figures import segmentation_figures
    segmentation_figures(df, ab_table, test_items, seg, s1_tuned, side, fig)
    print(json.dumps(result["test"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
