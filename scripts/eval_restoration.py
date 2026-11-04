"""Phase 5: restoration — comparisons C4 (filters / white balance / tone / order), C6 (interpolation)
and the end-to-end inspect → fix → re-verify loop.

Part A (component, oracle defect type): on TEST images that carry one defect, each fix alternative is
applied and compared with the known clean reference (rebuilt exactly from base_params): PSNR, SSIM, ms.
Part B (order): blur σ1.5 then noise σ8 on clean test references; denoise→sharpen vs sharpen→denoise.
Part C (end-to-end): every synthetic test image is inspected under strict_white_bg; AUTO_FIX images are
fixed and re-inspected. Fix success rate = share that pass after fixing; PSNR/SSIM vs reference.
Outputs: results/restoration.json, results/restoration_per_image.csv, reports/figures/restoration_*.png
Usage: python scripts/eval_restoration.py [--quick] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import manifest
from shelfready.config import load_config, load_profile, set_seed
from shelfready.data.synth_defects import base_render
from shelfready.fix.background import whiten_background
from shelfready.fix.denoise import auto_denoise, bilateral, gaussian, median, nlm
from shelfready.fix.geometry import INTERP, reframe
from shelfready.fix.sharpen import unsharp_mask
from shelfready.fix.tone import clahe, contrast_stretch, gamma_correct
from shelfready.fix.white_balance import gray_world, white_patch_background
from shelfready.io import read_image
from shelfready.measure.regions import make_regions
from shelfready.versions import run_metadata


PSNR_CAP = 60.0  # identical images have infinite PSNR; capped so averages stay finite (common practice)


def psnr(a, b) -> float:
    if np.array_equal(a, b):
        return PSNR_CAP
    return float(min(peak_signal_noise_ratio(b, a, data_range=255), PSNR_CAP))


def ssim(a, b) -> float:
    return float(structural_similarity(b, a, channel_axis=2, data_range=255))


def reference(row: dict) -> tuple[np.ndarray, np.ndarray]:
    """Exact clean reference of a synthetic variant: the base render of its clean source."""
    clean = read_image(ROOT / row["clean_ref_path"])
    m = cv2.imread(str(ROOT / row["clean_ref_mask_path"]), 0)
    return base_render(clean, m, json.loads(row["base_params"]))


def _timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t) * 1e3


# ---------------------------------------------------------------- Part A: component comparisons
def component(args) -> list[dict]:
    row, targets = args
    code = next(c for c in [f"D{i:02d}" for i in range(1, 11)] if row[c] > 0)
    img = read_image(ROOT / row["image_path"])
    ref, ref_mask = reference(row)
    pred_mask = cv2.imread(str(ROOT / "data/masks_pred/hybrid" / f"{row['image_id']}.png"), 0)
    sev = int(row[code])
    group = code
    if code == "D02":  # Gaussian and impulse noise need different filters → report them separately
        group = f"D02 {json.loads(row['params'])['D02']['kind']}"
    base = {"image_id": row["image_id"], "defect": group, "severity": sev}
    cands: dict[str, callable] = {}
    if code == "D02":
        sigma = float(row["noise_sigma_bg"])
        cands = {"gaussian": lambda: gaussian(img, 1.0), "median": lambda: median(img, 3),
                 "bilateral": lambda: bilateral(img, sigma), "nlm": lambda: nlm(img, sigma),
                 "auto (median if impulses else NLM)": lambda: auto_denoise(img, sigma, row["noise_impulse_bg"])[0]}
    elif code == "D05":
        bg = make_regions(pred_mask).background
        cands = {"white patch on background": lambda: white_patch_background(img, bg),
                 "gray-world": lambda: gray_world(img)}
    elif code == "D03":
        cands = {"gamma (to clean targets)": lambda: gamma_correct(img, pred_mask, targets["exp_p95_product"],
                                                                     targets["exp_p5_product"]),
                 "CLAHE": lambda: clahe(img, pred_mask),
                 "stretch": lambda: contrast_stretch(img, pred_mask, targets["con_p5_95_product"])}
    elif code == "D04":
        cands = {"stretch (to clean spread)": lambda: contrast_stretch(img, pred_mask, targets["con_p5_95_product"]),
                 "CLAHE": lambda: clahe(img, pred_mask),
                 "gamma": lambda: gamma_correct(img, pred_mask, targets["exp_p95_product"], targets["exp_p5_product"])}
    elif code == "D06":
        cands = {"whitening, inspection mask": lambda: whiten_background(img, pred_mask),
                 "whitening, true mask (upper bound)": lambda: whiten_background(img, ref_mask)}
    elif code == "D01":
        cands = {f"unsharp amount {a}": (lambda a=a: unsharp_mask(img, a)) for a in (0.5, 1.0, 2.0)}
    elif code == "D10":
        w = int(round(row["border_width_mean"])) + 2

        def paint():
            o = img.copy()
            o[:w], o[-w:], o[:, :w], o[:, -w:] = 255, 255, 255, 255
            return o
        cands = {"paint detected border white": paint}
    elif code == "D08":
        # bind v as a default argument: a plain closure would see only the LAST interpolation method
        cands = {k: (lambda v=v: cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=v))
                 for k, v in INTERP.items()}
    elif code == "D07":
        out, ms = _timed(lambda: reframe(img, pred_mask, img.shape[0], 0.9))
        ys, xs = np.nonzero(out[1])
        fill = (max(np.ptp(xs), np.ptp(ys)) + 1) / img.shape[0] if len(xs) else 0
        off = float(np.hypot(xs.mean() / img.shape[1] - 0.5, ys.mean() / img.shape[0] - 0.5)) if len(xs) else 1
        return [{**base, "method": "reframe", "fill_after": fill, "offset_after": off,
                 "cutoff": bool(row["cutoff"]), "ms": ms}]
    rows = []
    if code != "D08":
        rows.append({**base, "method": "(degraded, no fix)", "psnr": psnr(img, ref), "ssim": ssim(img, ref), "ms": 0.0})
    else:  # degraded image is smaller: compare its nearest-neighbour enlargement as 'no fix'
        pass
    for name, fn in cands.items():
        out, ms = _timed(fn)
        rows.append({**base, "method": name, "psnr": psnr(out, ref), "ssim": ssim(out, ref), "ms": ms})
    return rows


# ---------------------------------------------------------------- Part B: order experiment
def order_one(args) -> list[dict]:
    row, seed = args
    ref, _ = reference(row)
    rng = np.random.default_rng(seed)
    # Camera model: optics blur first, then sensor noise
    deg = np.clip(cv2.GaussianBlur(ref, (0, 0), 1.5).astype(np.float32) + rng.normal(0, 8, ref.shape), 0, 255).astype(np.uint8)
    a = unsharp_mask(nlm(deg, 8.0), 1.0)
    b = nlm(unsharp_mask(deg, 1.0), 8.0)
    s_only = unsharp_mask(deg, 1.0)
    return [{"image_id": row["image_id"], "order": k, "psnr": psnr(x, ref), "ssim": ssim(x, ref)}
            for k, x in (("degraded", deg), ("denoise → sharpen", a), ("sharpen → denoise", b), ("sharpen only", s_only))]


# ---------------------------------------------------------------- Part C: end-to-end loop
def _e2e_init():
    os.environ["SHELFREADY_ORT_THREADS"] = "1"
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)


def e2e_one(row: dict) -> dict:
    from shelfready.decide.verdict import verdict as policy
    from shelfready.fix.pipeline import inspect_fix_verify
    prof = load_profile("strict_white_bg")
    img = read_image(ROOT / row["image_path"])
    t = time.perf_counter()
    o = inspect_fix_verify(img, prof)
    ms = (time.perf_counter() - t) * 1e3
    sev = {c: int(row[c]) for c in [f"D{i:02d}" for i in range(1, 11)]}
    out = {"image_id": row["image_id"], "defects": row["defects"] if isinstance(row["defects"], str) else "",
           "true_verdict": policy(sev, prof, bool(row["cutoff"])), "first_verdict": o["first"].verdict,
           "final_verdict": o["final_verdict"], "fixes": "|".join(o["fixes_applied"]),
           "flagged": "|".join(v["code"] for v in o["first"].violations),
           "remaining": "|".join(v["code"] for v in o["second"].violations) if o["second"] else "", "ms_total": ms}
    if o["fixed_rgb"] is not None and not (row["D07"] > 0):
        ref, _ = reference(row)
        fixed = o["fixed_rgb"]
        if fixed.shape != ref.shape:
            fixed = cv2.resize(fixed, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        deg = img if img.shape == ref.shape else cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
        out.update(psnr_degraded=psnr(deg, ref), psnr_fixed=psnr(fixed, ref),
                   ssim_degraded=ssim(deg, ref), ssim_fixed=ssim(fixed, ref))
    if o["fixed_rgb"] is not None:
        cv2.imwrite(str(ROOT / "data/fixed" / f"{row['image_id']}.png"), cv2.cvtColor(o["fixed_rgb"], cv2.COLOR_RGB2BGR))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_seed(cfg["seed"])
    import joblib
    targets = joblib.load(ROOT / "data/models/inspector.joblib")["targets"]
    feats = pd.read_parquet(ROOT / "data/features" / ("features_quick.parquet" if args.quick else "features.parquet"))
    man = pd.read_csv(manifest("synthetic", args.quick))
    test = man[man["split"] == "test"].merge(
        feats[["image_id", "noise_sigma_bg", "noise_impulse_bg", "border_width_mean"]], on="image_id")
    single = test[test["n_defects"] == 1]
    if args.quick:  # only test images that the quick feature run covered (merge above already restricts)
        single = single.groupby("defects").head(1)
        test = test.head(12)
    if test.empty:
        print("no featurised test images available — run extract_features.py first")
        return 1
    (ROOT / "data/fixed").mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(args.workers) as ex:
        comp = [r for rs in tqdm(ex.map(component, [(r, targets) for r in single.to_dict("records")]),
                                 total=len(single), desc="A: components") for r in rs]
        clean_rows = test[test["is_clean"]].to_dict("records")
        order = [r for rs in tqdm(ex.map(order_one, [(r, cfg["seed"] + i) for i, r in enumerate(clean_rows)]),
                                  total=len(clean_rows), desc="B: order") for r in rs]
    with ProcessPoolExecutor(args.workers, initializer=_e2e_init) as ex:
        e2e = list(tqdm(ex.map(e2e_one, test.to_dict("records"), chunksize=2), total=len(test), desc="C: end-to-end"))
    comp, order, e2e = pd.DataFrame(comp), pd.DataFrame(order), pd.DataFrame(e2e)

    res = ROOT / "results" / ("quick" if args.quick else "")
    fig = ROOT / cfg["paths"]["figures"] / ("quick" if args.quick else "")
    res.mkdir(parents=True, exist_ok=True)
    if comp.empty:
        comp = pd.DataFrame(columns=["defect", "method", "psnr", "ssim", "ms", "fill_after", "offset_after"])
    photometric = comp.dropna(subset=["psnr"]) if "psnr" in comp else comp.iloc[0:0]
    c4 = {d: {m: {"psnr": float(x["psnr"].mean()), "ssim": float(x["ssim"].mean()), "ms": float(x["ms"].mean()),
                  "n": int(len(x))} for m, x in g.groupby("method")} for d, g in photometric.groupby("defect")}
    framing = comp[comp["method"] == "reframe"] if "method" in comp else comp.iloc[0:0]
    fixed_e2e = e2e[e2e["first_verdict"] == "AUTO_FIX"]
    per_def = {}
    for d in [f"D{i:02d}" for i in range(1, 11)]:
        x = fixed_e2e[fixed_e2e["flagged"].str.contains(d)]
        if len(x):
            per_def[d] = {"n_attempted": int(len(x)), "success_rate": float((x["final_verdict"] == "AUTO_FIXED").mean())}
    out = {
        "meta": run_metadata(cfg["seed"]),
        "protocol": "A: test images with one defect, oracle defect type, fix vs exact clean reference. "
                    "B: blur σ1.5 + Gaussian noise σ8 on clean test references. "
                    "C: full inspect→fix→re-verify on every synthetic test image, profile strict_white_bg.",
        "c4_components": c4,
        "framing_reframe": {"n": int(len(framing)),
                            "mean_abs_fill_error_vs_0.9": float((framing["fill_after"] - 0.9).abs().mean()) if len(framing) else None,
                            "mean_offset_after": float(framing["offset_after"].mean()) if len(framing) else None},
        "order_experiment": {k: {"psnr": float(x["psnr"].mean()), "ssim": float(x["ssim"].mean()), "n": int(len(x))}
                             for k, x in order.groupby("order")},
        "end_to_end": {
            "n_test": int(len(e2e)),
            "first_verdicts": e2e["first_verdict"].value_counts().to_dict(),
            "final_verdicts": e2e["final_verdict"].value_counts().to_dict(),
            "fix_success_rate": float((fixed_e2e["final_verdict"] == "AUTO_FIXED").mean()) if len(fixed_e2e) else None,
            "fix_success_rate_among_truly_fixable": float(
                (fixed_e2e[fixed_e2e["true_verdict"] == "AUTO_FIX"]["final_verdict"] == "AUTO_FIXED").mean())
            if len(fixed_e2e) else None,
            "per_flagged_defect": per_def,
            "psnr_degraded_mean": float(fixed_e2e["psnr_degraded"].mean()) if "psnr_degraded" in fixed_e2e else None,
            "psnr_fixed_mean": float(fixed_e2e["psnr_fixed"].mean()) if "psnr_fixed" in fixed_e2e else None,
            "ssim_degraded_mean": float(fixed_e2e["ssim_degraded"].mean()) if "ssim_degraded" in fixed_e2e else None,
            "ssim_fixed_mean": float(fixed_e2e["ssim_fixed"].mean()) if "ssim_fixed" in fixed_e2e else None,
            "share_fixes_lowering_psnr": float((fixed_e2e["psnr_fixed"] < fixed_e2e["psnr_degraded"]).mean())
            if "psnr_fixed" in fixed_e2e else None,
            "ms_per_image_inspect_fix_verify_parallel": float(e2e["ms_total"].mean()),
        },
    }
    (res / "restoration.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    pd.concat([comp.assign(part="A"), order.assign(part="B"), e2e.assign(part="C")]).to_csv(
        res / "restoration_per_image.csv", index=False)
    from shelfready.report.figures import restoration_figures
    restoration_figures(out, e2e, test, fig)
    print(json.dumps({k: out[k] for k in ("order_experiment", "end_to_end")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
