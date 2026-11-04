"""Phase 7: severity curves, failure gallery and synthetic-vs-real gap analysis.

Every failure in the gallery is SELECTED AUTOMATICALLY by a rule from the result files (worst or first
case of a failure type), never hand-picked; its caption shows the measured values behind it.
Outputs: reports/figures/severity_curves.png, failure_gallery.png, results/failure_gallery.json, results/gap.json
Usage: python scripts/make_figures.py
"""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import load_config, load_profile
from shelfready.decide.verdict import CODES, NAMES
from shelfready.io import make_working_copy, read_image
from shelfready.report.style import INK2, SERIES, apply_style
from shelfready.versions import run_metadata

RES, FIG = ROOT / "results", ROOT / "reports" / "figures"


def severity_curves(dec: dict) -> None:
    pred = pd.read_csv(RES / "decision_test_predictions.csv")
    man = pd.read_csv(ROOT / "data/manifests/synthetic.csv")
    df = pred.drop(columns=["defects"]).merge(man[["image_id"] + CODES], on="image_id")
    deploy = dec["deployment_model"]["method"].split()[0]
    methods = [("B0", "B0 global rules"), ("B1", "B1 product-aware rules"), (deploy, f"{deploy} deployed model")]
    apply_style()
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.6), sharey=True)
    for ax, c in zip(axes.ravel(), CODES):
        for i, (pre, lab) in enumerate(methods):
            rates, ns = [], []
            for s in (1, 2, 3):
                sub = df[df[c] == s]
                rates.append(sub[f"{pre}_{c}"].mean() if len(sub) else np.nan)
                ns.append(len(sub))
            ax.plot([1, 2, 3], rates, marker="o", color=SERIES[i], label=lab)
        ax.set_title(f"{c} {NAMES[c]}", fontsize=9)
        ax.set_xticks([1, 2, 3], [f"s{s}\nn={n}" for s, n in zip((1, 2, 3), ns)], fontsize=7)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[:, 0]:
        ax.set_ylabel("detection rate")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Detection rate vs severity on the synthetic test split (small n per point — read trends, not decimals)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "severity_curves.png", dpi=120)
    plt.close(fig)


def _img(path) -> np.ndarray:
    return make_working_copy(read_image(path), 1024).rgb


def failure_cases(dec: dict) -> list[dict]:
    """Select failure examples by rule. Each: title, rule, images, values, cause, remedy."""
    from shelfready.evidence.maps import all_evidence
    from shelfready.inspect import inspect

    prof = load_profile("strict_white_bg")
    man = pd.read_csv(ROOT / "data/manifests/synthetic.csv").set_index("image_id")
    pred = pd.read_csv(RES / "decision_test_predictions.csv").set_index("image_id")
    deploy = dec["deployment_model"]["method"].split()[0]
    seg = pd.read_csv(RES / "segmentation_per_image.csv")
    e2e = pd.read_csv(RES / "restoration_per_image.csv", low_memory=False)
    e2e = e2e[e2e["part"] == "C"]
    test = man[man["split"] == "test"]
    cases = []

    def add(title, rule, iid_or_path, extra_panels, values, cause, remedy):
        path = ROOT / man.loc[iid_or_path, "image_path"] if iid_or_path in man.index else iid_or_path
        img = _img(path)
        ins = inspect(read_image(path), prof)
        ev = all_evidence(ins.wi, ins.mask, ins.features, ins.artefacts)
        panels = [(img, "input")] + [(ev[k] if k in ev else k_img, lab) for k, k_img, lab in extra_panels(ins, ev)]
        cases.append({"title": title, "selection_rule": rule, "image": str(iid_or_path), "panels": panels,
                      "values": values(ins), "cause": cause, "remedy": remedy, "verdict": ins.verdict})

    # 1 text missed
    t = test[(test["D09"] == 3) & (test["n_defects"] == 1)]
    miss = [i for i in t.index if i in pred.index and not pred.loc[i, f"{deploy}_D09"]]
    if miss:
        add("Text/watermark missed", "first severity-3 text image the deployed model did not flag", miss[0],
            lambda ins, ev: [("text", None, "text candidates"), ("mask", ins.mask, "inspection mask")],
            lambda ins: {"D09 score": round(ins.scores["D09"], 3), "bg stroke density": round(ins.features["text_stroke_bg"], 4)},
            "The overlay sits on the product (products fill ~90% of the frame) or is absorbed into the product mask, "
            "so 'text on background' measures see almost nothing; packaging text makes 'text anywhere' useless.",
            "Learned text detector (C7, EasyOCR) restricted to non-packaging regions; synthetic overlays with more variety.")
    # 2 exposure missed
    t = test[(test["D03"] >= 2) & (test["n_defects"] == 1)]
    miss = [i for i in t.index if i in pred.index and not pred.loc[i, f"{deploy}_D03"]]
    if miss:
        add("Exposure defect missed", "first severity≥2 exposure image not flagged", miss[0],
            lambda ins, ev: [("clipping", None, "clipped pixels")],
            lambda ins: {"product mean L*": round(ins.features["exp_meanL_product"], 1), "D03 score": round(ins.scores["D03"], 3)},
            "A product's brightness depends mostly on its own colour; without a reference, an under-exposed light "
            "product looks like a correctly exposed dark one. Synthetic gamma also leaves the white background unchanged.",
            "Use the background (or a grey card) as an exposure reference; realistic exposure simulation that also darkens the background.")
    # 3 false reject of a clean image
    cl = test[test["is_clean"]]
    fr = [i for i in cl.index if i in pred.index and pred.loc[i, [f"{deploy}_{c}" for c in CODES]].any()]
    if fr:
        add("False reject of a clean image", "first clean test image with any flag", fr[0],
            lambda ins, ev: [("mask", ins.mask, "inspection mask"), ("sharpness", None, "sharpness heatmap")],
            lambda ins: {"flags": [v["rule_id"] for v in ins.violations] or "none at re-run",
                         "top score": max(ins.scores, key=ins.scores.get)},
            "A clean product whose own appearance resembles a defect (e.g. a matte/soft-textured or very light product "
            "reads as blurred, low-contrast or non-white).",
            "Per-category clean references; calibrate per defect instead of one shared threshold.")
    # 4 light product poorly segmented
    s3 = seg[(seg["method"] == "S3") & (seg["set"] == "clean") & (seg["product_mean_L"] > 75)]
    if len(s3):
        r = s3.loc[s3["iou"].idxmin()]
        add("Light product on white: learned mask fails", "lowest U²-Net IoU among light products on white (test)",
            r["image_id"], lambda ins, ev: [("mask", ins.mask, "hybrid mask")],
            lambda ins: {"U²-Net IoU": round(float(r["iou"]), 3), "hybrid used S1": bool(ins.features["seg_used_s1"])},
            "White-on-white has almost no colour contrast; the saliency network loses thin or pale parts.",
            "The hybrid falls back to S1 + Canny edges when they agree; add shadow/edge cues or a higher-resolution model.")
    # 5 cluttered real photo
    fg = seg[(seg["method"] == "S3") & (seg["set"] == "finegrain")]
    if len(fg):
        r = fg.loc[fg["iou"].idxmin()]
        fgm = pd.read_csv(ROOT / "data/manifests/finegrain.csv").drop_duplicates("image_id").set_index("image_id")
        add("Cluttered real photo", "lowest U²-Net IoU on the real finegrain photos",
            ROOT / fgm.loc[r["image_id"], "image_path"], lambda ins, ev: [("mask", ins.mask, "hybrid mask"),
                                                                          ("background", None, "non-white background")],
            lambda ins: {"U²-Net IoU": round(float(r["iou"]), 3), "mask confidence": round(ins.features["seg_confidence"], 2)},
            "Real user photos contain several salient objects; 'the product' is ambiguous without a prompt.",
            "Correctly rejected as not auto-fixable (low confidence); a promptable segmenter could target the listed product.")
    # 6 fix fails re-verification
    ff = e2e[(e2e["first_verdict"] == "AUTO_FIX") & (e2e["final_verdict"] == "REJECT")]
    if len(ff):
        r = ff.iloc[0]
        fixed = read_image(ROOT / "data/fixed" / f"{r['image_id']}.png")
        add("Auto-fix fails re-verification", "first test image fixed but still failing re-inspection", r["image_id"],
            lambda ins, ev: [("fixed", fixed, f"after fix: {r['fixes']}")],
            lambda ins: {"flagged": r["flagged"], "still violating": r["remaining"]},
            f"After the fix ({r['fixes']}) for {r['flagged']}, re-inspection still finds {r['remaining']}: the fix "
            "either created it (filters also flatten fine texture or enlarge small products) or uncovered a defect "
            "the first inspection missed.",
            "This is the re-verify loop working as intended: the seller gets REJECT with the remaining reason, not a bad image.")
    # 7 fix lowers fidelity
    if "psnr_fixed" in e2e:
        worse = e2e.dropna(subset=["psnr_fixed"])
        worse = worse[worse["psnr_fixed"] < worse["psnr_degraded"] - 0.5]
        if len(worse):
            r = worse.loc[(worse["psnr_degraded"] - worse["psnr_fixed"]).idxmax()]
            fixed = read_image(ROOT / "data/fixed" / f"{r['image_id']}.png")
            was_clean = float(r["psnr_degraded"]) >= 59.9  # identical to its clean reference (PSNR cap)
            cause = (f"The input was already identical to its clean reference: {r['flagged']} was a false flag, and the "
                     f"unnecessary fix ({r['fixes']}) moved the image away from the original while still passing."
                     if was_clean else
                     f"The fix ({r['fixes']}) satisfies the rule but changes colours/texture more than the defect did.")
            add("Fix passes but moves away from the original", "largest PSNR drop among fixed test images", r["image_id"],
                lambda ins, ev: [("fixed", fixed, f"after: {r['fixes']}")],
                lambda ins: {"PSNR before": round(float(r["psnr_degraded"]), 1), "PSNR after": round(float(r["psnr_fixed"]), 1),
                             "flagged": r["flagged"],
                             "true defects": r["defects"] if isinstance(r["defects"], str) and r["defects"] else "none"},
                cause,
                "Fix only what was flagged with high confidence; show before/after to the seller for approval.")
    # 8 textured background: good mask, still not trusted
    comp = seg[(seg["method"] == "S3") & (seg["set"] == "composites") & (seg["style"].isin(["stripes", "smooth_noise"]))]
    if len(comp):
        r = comp.sort_values("iou", ascending=False).iloc[0]
        add("Good mask, but not trusted for whitening", "best U²-Net IoU on a striped/noise background (test composites)",
            ROOT / "data/seg_bench/test" / f"{r['image_id']}.png", lambda ins, ev: [("mask", ins.mask, "hybrid mask")],
            lambda ins: {"U²-Net IoU": round(float(r["iou"]), 3), "mask confidence": round(ins.features["seg_confidence"], 2),
                         "verdict": ins.verdict},
            "Confidence comes from agreement with the classical S1, which fails on textured backgrounds; the system "
            "therefore refuses to whiten even when the learned mask is right (conservative by design).",
            "A confidence signal independent of S1 (e.g. U²-Net matte sharpness, or test-time augmentation agreement).")
    return cases


def gallery_figure(cases: list[dict]) -> None:
    apply_style()
    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.3 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    for r, c in enumerate(cases):
        for k in range(3):
            ax = axes[r, k]
            if k < len(c["panels"]):
                img, lab = c["panels"][k]
                ax.imshow(img, cmap="gray" if np.ndim(img) == 2 else None)
                ax.set_title(lab, fontsize=7)
            ax.axis("off")
        ax = axes[r, 3]
        ax.axis("off")
        txt = (f"{r + 1}. {c['title']}  [verdict {c['verdict']}]\n"
               f"selected by: {c['selection_rule']}\nvalues: {c['values']}\n\n"
               f"cause: {c['cause']}\n\nremedy: {c['remedy']}")
        ax.text(0, 1, txt, va="top", fontsize=7, wrap=True, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "failure_gallery.png", dpi=100)
    plt.close(fig)


def gap(dec: dict, segj: dict) -> dict:
    """Synthetic vs real: segmentation now; decision metrics once the holdout is labelled."""
    out = {"meta": run_metadata(load_config()["seed"])}
    hy = segj.get("hybrid", {}).get("test", {})
    out["segmentation_iou_hybrid"] = {"synthetic_composites": hy.get("composites", {}).get("iou_mean"),
                                      "real_finegrain": hy.get("finegrain", {}).get("iou_mean")}
    out["segmentation_iou_by_real_background"] = segj.get("finegrain_by_background")
    hold = {m: r["real_holdout"] for m, r in dec["methods"].items() if "real_holdout" in r}
    out["decision"] = hold or "not run yet — holdout not labelled (scripts/label_holdout.py or the Streamlit page)"
    if hold:
        out["decision_synthetic_test"] = {m: {k: dec["methods"][m][k] for k in ("macro_f1", "defect_recall", "false_reject_rate")}
                                          for m in hold}
    return out


def main() -> int:
    dec = json.loads((RES / "decision.json").read_text(encoding="utf-8"))
    segj = json.loads((RES / "segmentation.json").read_text(encoding="utf-8"))
    severity_curves(dec)
    cases = failure_cases(dec)
    gallery_figure(cases)
    (RES / "failure_gallery.json").write_text(json.dumps(
        {"meta": run_metadata(load_config()["seed"]), "n_cases": len(cases),
         "cases": [{k: v for k, v in c.items() if k != "panels"} for c in cases]}, indent=2, default=str), encoding="utf-8")
    (RES / "gap.json").write_text(json.dumps(gap(dec, segj), indent=2, default=str), encoding="utf-8")
    print(f"{len(cases)} failure cases; figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
