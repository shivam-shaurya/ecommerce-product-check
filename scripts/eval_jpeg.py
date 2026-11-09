"""D11 (COULD): JPEG compression artefacts — two detectors, calibration, deblocking comparison, inspector loop.

Detectors compared (choice on val):
  blockiness   — spatial: 8×8 grid gradient ratio (higher = worse); content-dependent baseline
  dct_quality  — DCT domain: estimated JPEG quality from the quantisation step of low-frequency
                 coefficients on the detected grid (lower = worse)

Protocol (same rules as the main decision layer: threshold and choices on VAL, numbers reported on TEST):
  * Every val/test synthetic image (which may already carry D01–D10) gets one JPEG setting, drawn
    deterministically from its image_id: none (PNG) / q95 / q85 / q75 count as acceptable uploads;
    q30 / q15 / q5 are D11 severity 1 / 2 / 3 (PROJECT_BRIEF §8.2).
  * Threshold = max F1 on val with a false-flag rate ≤ 0.05 on the acceptable uploads (centre of the gap
    below the lowest optimal threshold). Severity cut points = geometric midpoints between val medians
    of adjacent severities. Deployed detector = higher val F1 (ties: higher val AUC).
  * Deblocking alternatives are compared by PSNR/SSIM against the same image before JPEG encoding
    (best on val severity 1 recorded; the profiles never auto-fix D11 — see the size of the gains).
  * Real published images (ABO catalogue JPEGs, finegrain photos) have no D11 labels: we report their
    FLAG RATE, which bounds the real-world false-flag rate if they are acceptable uploads.
  * End-to-end: clean test references encoded at q30 / q75 / not at all go through the full inspector
    (inspect → fix → re-inspect) under strict_white_bg.
Outputs: results/jpeg_check.json (incl. deployed_rule read by the inspector), results/jpeg_per_image.csv,
results/jpeg_end_to_end.csv, reports/figures/jpeg_*.png
Usage: python scripts/eval_jpeg.py [--quick] [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import load_config, load_profile, manifest, set_seed
from shelfready.fix.deblock import METHODS, deblock
from shelfready.io import list_images, read_image
from shelfready.measure.jpeg import jpeg_severity, measure_jpeg
from shelfready.versions import run_metadata

from eval_restoration import psnr, ssim  # noqa: E402  (same capped PSNR / SSIM as Phase 5)

SETTINGS = [None, 95, 85, 75, 30, 15, 5]           # None = PNG (no JPEG)
PROBS = [0.20, 0.10, 0.10, 0.10, 1 / 6, 1 / 6, 1 / 6]
SEV = {30: 1, 15: 2, 5: 3}
FRR_BUDGET = 0.05
DETECTORS = {"blockiness": ("jpeg_blockiness", True), "dct_quality": ("jpeg_quality_est", False)}
NEUTRAL = {"jpeg_blockiness": 1.0, "jpeg_quality_est": 100.0}  # value meaning "no evidence" (replaces NaN)


def jpeg_roundtrip(rgb: np.ndarray, q: int | None) -> np.ndarray:
    if q is None:
        return rgb
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def draw_setting(image_id: str, seed: int) -> int | None:
    rng = np.random.default_rng(int(hashlib.md5(f"{seed}:{image_id}:jpeg".encode()).hexdigest()[:8], 16))
    return SETTINGS[int(rng.choice(len(SETTINGS), p=PROBS))]


def score_one(args) -> dict:
    """Both detectors on one synthetic image after its JPEG setting; deblocking PSNR/SSIM for positives."""
    row, q = args
    img = read_image(ROOT / row["image_path"])
    x = jpeg_roundtrip(img, q)
    t = time.perf_counter()
    f, _ = measure_jpeg(x)
    out = {"image_id": row["image_id"], "split": row["split"], "is_clean_d01_d10": bool(row["is_clean"]),
           "quality": "png" if q is None else int(q), "d11_sev": SEV.get(q, 0), **f,
           "ms_measure": (time.perf_counter() - t) * 1e3}
    if out["d11_sev"]:
        out["psnr_none"], out["ssim_none"] = psnr(x, img), ssim(x, img)
        for m in METHODS:
            t = time.perf_counter()
            y = deblock(x, m, f["jpeg_phase_x"], f["jpeg_phase_y"])
            out[f"ms_{m}"] = (time.perf_counter() - t) * 1e3
            out[f"psnr_{m}"], out[f"ssim_{m}"] = psnr(y, img), ssim(y, img)
    return out


def real_one(path: str) -> dict:
    return {"path": os.path.relpath(path, ROOT).replace("\\", "/"), **measure_jpeg(read_image(path))[0]}


def signed(df: pd.DataFrame, feature: str, higher_is_worse: bool) -> np.ndarray:
    v = df[feature].fillna(NEUTRAL[feature]).to_numpy(float)
    return v if higher_is_worse else -v


def calibrate(val: pd.DataFrame, feature: str, higher_is_worse: bool) -> dict:
    """Max F1 on val subject to false-flag rate ≤ budget; threshold placed in the middle of the gap below the
    lowest optimal threshold (max margin instead of touching the last positive)."""
    y, s = (val["d11_sev"] > 0).to_numpy(), signed(val, feature, higher_is_worse)
    res = []
    for t in np.unique(s):
        pred = s >= t
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        res.append((2 * tp / max(2 * tp + fp + fn, 1), float(t), float(pred[~y].mean())))
    ok = [r for r in res if r[2] <= FRR_BUDGET]
    f1 = max(r[0] for r in ok)
    lo = min(r[1] for r in ok if r[0] == f1)
    below = s[s < lo]
    t = (lo + below.max()) / 2 if below.size else lo
    sign = 1 if higher_is_worse else -1
    med = [float(val.loc[val["d11_sev"] == k, feature].median()) for k in (1, 2, 3)]
    cuts = [float(np.sqrt(med[0] * med[1])), float(np.sqrt(med[1] * med[2]))]
    return {"feature": feature, "higher_is_worse": higher_is_worse, "threshold": float(sign * t),
            "val_f1": f1, "val_false_flag_rate": float((s[~y] >= t).mean()), "severity_cuts": cuts,
            "val_auc": float(roc_auc_score(y, s)), "val_median_by_severity": dict(zip(("1", "2", "3"), med))}


def severities(df: pd.DataFrame, rule: dict) -> np.ndarray:
    return np.array([jpeg_severity(r, rule) for r in df[[rule["feature"]]].to_dict("records")])


def detection_metrics(df: pd.DataFrame, rule: dict) -> dict:
    y = (df["d11_sev"] > 0).to_numpy()
    sev = severities(df, rule)
    pred = sev > 0
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    qs = df["quality"].astype(str)
    by_q = {str(q): {"n": int((qs == str(q)).sum()), "flag_rate": float(pred[(qs == str(q)).to_numpy()].mean())}
            for q in ["png", 95, 85, 75, 30, 15, 5]}
    det = pred & y
    other = ~y & ~df["is_clean_d01_d10"].to_numpy()
    return {"n": int(len(df)), "n_positive": int(y.sum()),
            "auc": float(roc_auc_score(y, signed(df, rule["feature"], rule["higher_is_worse"]))),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "false_flag_rate": float(pred[~y].mean()),
            "false_flag_rate_on_images_with_other_defects": float(pred[other].mean()) if other.any() else None,
            "severity_exact_among_detected": float((sev[det] == df["d11_sev"].to_numpy()[det]).mean()) if det.any() else None,
            "by_quality": by_q}


def deblock_table(df: pd.DataFrame) -> list[dict]:
    rows = []
    for sev, g in df[df["d11_sev"] > 0].groupby("d11_sev"):
        for m in ["none"] + METHODS:
            rows.append({"severity": int(sev), "quality": int(g["quality"].iloc[0]), "method": m, "n": int(len(g)),
                         "psnr": float(g[f"psnr_{m}"].mean()), "ssim": float(g[f"ssim_{m}"].mean()),
                         "ms": float(g[f"ms_{m}"].mean()) if m != "none" else 0.0})
    return rows


# ---------------------------------------------------------------- end-to-end loop
def _e2e_init(rule_path: str):
    os.environ["SHELFREADY_JPEG_RULE"] = rule_path
    os.environ.setdefault("SHELFREADY_ORT_THREADS", "1")
    cv2.setNumThreads(1)


def e2e_one(args) -> dict:
    from shelfready.fix.pipeline import inspect_fix_verify
    path, q = args
    clean = read_image(ROOT / path)
    x = jpeg_roundtrip(clean, q)
    r = inspect_fix_verify(x, load_profile("strict_white_bg"))
    first = r["first"]
    out = {"clean_path": path, "quality": "png" if q is None else q, "first_verdict": first.verdict,
           "final_verdict": r["final_verdict"], "d11_sev_first": first.severities["D11"],
           "blockiness_first": first.features["jpeg_blockiness"], "quality_est": first.features["jpeg_quality_est"],
           "violations_first": ";".join(v["rule_id"] for v in first.violations),
           "fixes": ";".join(r["fixes_applied"]), "psnr_first": psnr(x, clean)}
    if r["second"] is not None:
        fixed = r["fixed_rgb"]
        out.update(blockiness_second=r["second"].features["jpeg_blockiness"],
                   violations_second=";".join(v["rule_id"] for v in r["second"].violations),
                   psnr_fixed=psnr(fixed, clean) if fixed.shape == clean.shape else np.nan)
    return out


def e2e_summary(df: pd.DataFrame) -> dict:
    return {"n": int(len(df)),
            "d11_flagged": float((df["d11_sev_first"] > 0).mean()),
            "violation_qlt_jpeg": float(df["violations_first"].fillna("").str.contains("QLT-JPEG").mean()),
            "median_quality_est": float(df["quality_est"].median()),
            "first_verdicts": {k: int(v) for k, v in df["first_verdict"].value_counts().items()},
            "final_verdicts": {k: int(v) for k, v in df["final_verdict"].value_counts().items()}}


# ---------------------------------------------------------------- figures
def figures(per: pd.DataFrame, real: pd.DataFrame, detectors: dict, deployed: str, table: list[dict],
            example: tuple, out_dir) -> None:
    import matplotlib.pyplot as plt

    from shelfready.report.style import INK2, SERIES, apply_style
    apply_style()
    test = per[per["split"] == "test"]
    order = ["png", "95", "85", "75", "30", "15", "5"]
    labels = ["PNG", "q95", "q85", "q75", "q30\n(sev 1)", "q15\n(sev 2)", "q5\n(sev 3)", "ABO\nreal", "finegrain\nreal"]
    colours = [SERIES[0]] * 4 + [SERIES[1]] * 3 + [SERIES[2]] * 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, (name, r) in zip(axes, detectors.items()):
        feat = r["feature"]
        groups = [test.loc[test["quality"].astype(str) == q, feat].dropna() for q in order]
        groups += [real.loc[real["set"] == s, feat].dropna() for s in ("ABO catalogue JPEGs", "finegrain photos")]
        rng = np.random.default_rng(0)
        for i, (g, c) in enumerate(zip(groups, colours)):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(g)), g, s=8, color=c, alpha=0.6, linewidths=0)
            if len(g):
                ax.plot([i - 0.28, i + 0.28], [g.median()] * 2, color=INK2, lw=2)
        ax.axhline(r["threshold"], color=INK2, lw=1, ls="--")
        ax.text(len(groups) - 0.5, r["threshold"], f"threshold {r['threshold']:.2f} (val)", va="bottom", ha="right",
                fontsize=7, color=INK2)
        if r["higher_is_worse"]:
            ax.set_yscale("log")
        ax.set_xticks(range(len(labels)), labels, fontsize=6.5)
        ax.set_ylabel(feat)
        ax.set_title(f"{name}{'  (deployed)' if name == deployed else ''}", fontsize=9)
    fig.suptitle("D11: detectors by JPEG quality (test) and on real published images", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "jpeg_detectors.png", dpi=150)
    plt.close(fig)

    t = pd.DataFrame(table)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    meths = ["none"] + METHODS
    for k, m in enumerate(meths):
        g = t[t["method"] == m].sort_values("severity")
        ax.bar(g["severity"] + (k - len(meths) / 2 + 0.5) * 0.13, g["psnr"], 0.11, color=SERIES[k], label=m)
    ax.set_xticks([1, 2, 3], ["sev 1 (q30)", "sev 2 (q15)", "sev 3 (q5)"])
    ax.set_ylim(t["psnr"].min() - 2, t["psnr"].max() + 1)
    ax.set_ylabel("PSNR vs pre-JPEG image (dB)")
    ax.set_title("Deblocking alternatives (test)")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(out_dir / "jpeg_deblock.png", dpi=150)
    plt.close(fig)

    clean, jp, bmap, fixed, method, q_est = example
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
    for ax, (im, ttl) in zip(axes, [(clean, "before JPEG"), (jp, f"q30 → estimated q {q_est:.0f}"),
                                    (bmap, "blockiness map"), (fixed, f"deblocked ({method})")]):
        ax.imshow(im, cmap="Blues" if im.ndim == 2 else None, interpolation="nearest")
        ax.set_title(ttl, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "jpeg_example.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--figures-only", action="store_true", help="Redraw figures from saved results (no re-evaluation).")
    args = ap.parse_args(argv)
    cfg = load_config()
    set_seed(cfg["seed"])
    res_dir = ROOT / "results" / ("quick" if args.quick else "")
    fig_dir = ROOT / cfg["paths"]["figures"] / ("quick" if args.quick else "")
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        out = json.loads((res_dir / "jpeg_check.json").read_text(encoding="utf-8"))
        draw(pd.read_csv(res_dir / "jpeg_per_image.csv"), pd.read_csv(res_dir / "jpeg_real_images.csv"),
             {n: d["calibration_val"] for n, d in out["detectors"].items()}, out["deployed_detector"],
             out["deployed_rule"], out["deblocking_test"], args.quick, fig_dir)
        return 0
    man = pd.read_csv(manifest("synthetic", args.quick))
    man = man[man["split"].isin(["val", "test"])]
    jobs = [(r, draw_setting(r["image_id"], cfg["seed"])) for r in man.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as ex:
        per = pd.DataFrame(list(tqdm(ex.map(score_one, jobs, chunksize=4), total=len(jobs), desc="synthetic")))
    val, test = per[per["split"] == "val"], per[per["split"] == "test"]
    detectors = {n: calibrate(val, f, hw) for n, (f, hw) in DETECTORS.items()}
    deployed = max(detectors, key=lambda n: (detectors[n]["val_f1"], detectors[n]["val_auc"]))
    rule = dict(detectors[deployed])
    v1 = val[val["d11_sev"] == 1]
    choice = {m: float(v1[f"psnr_{m}"].mean()) for m in METHODS}
    rule["deblock_method"] = max(choice, key=choice.get)
    rule["deblock_val_psnr_sev1"] = {"none": float(v1["psnr_none"].mean()), **choice}
    clean_scores = per.loc[per["quality"].astype(str) == "png", rule["feature"]].dropna()
    rule["clean_range_1_99pct"] = [float(clean_scores.quantile(0.01)), float(clean_scores.quantile(0.99))]

    real_paths = [str(p) for p in list_images(ROOT / "data/raw/abo/images")]
    fg_paths = [str(p) for p in list_images(ROOT / "data/raw/finegrain/images")]
    if args.quick:
        real_paths, fg_paths = real_paths[:40], fg_paths[:20]
    with ProcessPoolExecutor(args.workers) as ex:
        real = pd.DataFrame(list(tqdm(ex.map(real_one, real_paths + fg_paths, chunksize=8),
                                      total=len(real_paths) + len(fg_paths), desc="real")))
    real["set"] = np.where(real["path"].str.contains("finegrain"), "finegrain photos", "ABO catalogue JPEGs")
    real["severity"] = severities(real, rule)
    real["flagged"] = real["severity"] > 0
    for n, r in detectors.items():
        real[f"flagged_{n}"] = severities(real, r) > 0

    # write the rule first: the end-to-end loop below inspects with it
    out = {"meta": run_metadata(cfg["seed"]), "quick": args.quick,
           "protocol": {"settings": ["png" if q is None else q for q in SETTINGS], "probabilities": PROBS,
                        "severity_by_quality": {str(k): v for k, v in SEV.items()}, "false_flag_budget": FRR_BUDGET},
           "deployed_detector": deployed, "deployed_rule": rule}
    path = res_dir / "jpeg_check.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    clean_man = pd.read_csv(manifest("clean", args.quick))
    clean_test = clean_man[(clean_man["kept"]) & (clean_man["split"] == "test")]["clean_path"].tolist()
    e2e_jobs = [(p, q) for q in (30, 75, None) for p in clean_test]
    with ProcessPoolExecutor(args.workers, initializer=_e2e_init, initargs=(str(path),)) as ex:
        e2e = pd.DataFrame(list(tqdm(ex.map(e2e_one, e2e_jobs), total=len(e2e_jobs), desc="inspector")))

    out.update({
        "detectors": {n: {"calibration_val": r, "test": detection_metrics(test, r),
                          "real_flag_rate": {s: float(g[f"flagged_{n}"].mean()) for s, g in real.groupby("set")}}
                      for n, r in detectors.items()},
        "test": detection_metrics(test, rule),
        "deblocking_test": deblock_table(test),
        "real_published_images": {s: {"n": int(len(g)), "flag_rate": float(g["flagged"].mean()),
                                      "severity_counts": {str(k): int(v) for k, v in
                                                          g["severity"].value_counts().sort_index().items()},
                                      "median_blockiness": float(g["jpeg_blockiness"].median()),
                                      "median_quality_est": float(g["jpeg_quality_est"].median())}
                                  for s, g in real.groupby("set")},
        "end_to_end_strict_white_bg": {k: e2e_summary(e2e[e2e["quality"] == q])
                                       for k, q in (("q30", 30), ("q75", 75), ("no_jpeg", "png"))},
        "runtime_ms_measure": float(per["ms_measure"].mean()),
    })
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    per.to_csv(res_dir / "jpeg_per_image.csv", index=False)
    e2e.to_csv(res_dir / "jpeg_end_to_end.csv", index=False)
    real.to_csv(res_dir / "jpeg_real_images.csv", index=False)
    draw(per, real, detectors, deployed, rule, out["deblocking_test"], args.quick, fig_dir)
    print(json.dumps({k: out[k] for k in ("deployed_detector", "deployed_rule", "test", "real_published_images",
                                          "end_to_end_strict_white_bg")}, indent=1, default=str))
    return 0


def draw(per, real, detectors, deployed, rule, table, quick, fig_dir) -> None:
    """All D11 figures; the example is the first clean test reference at q30."""
    clean_man = pd.read_csv(manifest("clean", quick))
    clean_test = clean_man[(clean_man["kept"]) & (clean_man["split"] == "test")]["clean_path"].tolist()
    clean = read_image(ROOT / clean_test[0])
    jp = jpeg_roundtrip(clean, 30)
    f, a = measure_jpeg(jp, with_map=True)
    fixed = deblock(jp, rule["deblock_method"], f["jpeg_phase_x"], f["jpeg_phase_y"])
    h, w = clean.shape[:2]
    cy, cx, s = h // 2 - 64, w // 2 - 64, 128  # zoomed crop so the 8×8 blocks are visible
    crop = lambda im: im[cy:cy + s, cx:cx + s]  # noqa: E731
    figures(per, real, detectors, deployed, table,
            (crop(clean), crop(jp), crop(a["jpeg_map"]), crop(fixed), rule["deblock_method"], f["jpeg_quality_est"]),
            fig_dir)


if __name__ == "__main__":
    raise SystemExit(main())
