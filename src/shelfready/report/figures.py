"""Report figures. Each function reads results and writes PNGs to reports/figures/."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shelfready.report.style import INK, INK2, SERIES, apply_style

METHOD_ORDER = ["S1", "S1_white", "S2", "S3", "S3_full"]
METHOD_LABEL = {"S1": "S1 classical", "S1_white": "S1 (ΔE from white)", "S2": "S2 GrabCut",
                "S3": "S3 U²-Net-p", "S3_full": "S3 U²-Net full"}


def _overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Image with the mask outline drawn in the first series colour."""
    out = rgb.copy()
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (42, 120, 214), max(2, rgb.shape[0] // 300))
    return out


def _clean_axes(axes) -> None:
    for ax in np.ravel(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)


def measure_validation_figure(val: dict, out: Path) -> None:
    """Two panels: |Spearman ρ| with severity and AUC (defective vs clean), global vs product-aware."""
    apply_style()
    names = list(val)
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(names) + 1.4), sharey=True)
    for ax, key, title in ((axes[0], "spearman", "|Spearman ρ| with defect severity"),
                           (axes[1], "auc", "AUC: defective vs clean")):
        for i, (kind, label) in enumerate((("global", "global (baseline)"), ("product_aware", "product-aware"))):
            vals = [abs(val[n][kind][key]) for n in names]
            ax.barh(y + (i - 0.5) * 0.38, vals, 0.34, color=SERIES[i], label=label)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
    axes[0].set_yticks(y, names)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


EVIDENCE_FOR = {"D01": ("sharpness", "BLUR → sharpness heatmap"), "D02": ("noise", "NOISE → noise map"),
                "D03": ("clipping", "EXPOSURE → clipped pixels"), "D06": ("background", "NON_WHITE_BG → non-white overlay"),
                "D07": ("framing", "FRAMING → box, centre, fill"), "D09": ("text", "TEXT → candidate boxes"),
                "D10": ("border", "BORDER → detected band")}


def evidence_grid(df: pd.DataFrame, side: int, out: Path) -> None:
    """One row per defect: input | inspection mask | the evidence map that explains the flag."""
    from shelfready.config import PROJECT_ROOT
    from shelfready.evidence.maps import all_evidence
    from shelfready.io import make_working_copy, read_image
    from shelfready.measure.pipeline import measure_all

    apply_style()
    rows = []
    for code in EVIDENCE_FOR:
        c = df[(df["n_defects"] == 1) & (df[code] >= 2)].sort_values("image_id")
        if len(c):
            rows.append((code, c.iloc[0]))
    fig, axes = plt.subplots(len(rows), 3, figsize=(8.4, 2.8 * len(rows)), squeeze=False)
    for r, (code, row) in enumerate(rows):
        wi = make_working_copy(read_image(PROJECT_ROOT / row["image_path"]), side)
        mask = cv2.imread(str(PROJECT_ROOT / "data/masks_pred/hybrid" / f"{row['image_id']}.png"), 0)
        feats, art = measure_all(wi, mask)
        ev = all_evidence(wi, mask, feats, art)
        key, label = EVIDENCE_FOR[code]
        axes[r, 0].imshow(wi.rgb)
        axes[r, 0].set_title(f"{row['image_id'][-14:]} ({row['defects']})", fontsize=7)
        axes[r, 1].imshow(_overlay(wi.rgb, mask))
        axes[r, 1].set_title("inspection mask (hybrid)", fontsize=8)
        axes[r, 2].imshow(ev[key])
        axes[r, 2].set_title(label, fontsize=8)
    _clean_axes(axes)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


MAIN_METHODS = ["B0 rules, global", "B1 rules, product-aware", "M1 GBM, DIP features",
                "M2 CNN embeddings + LR", "M3 fusion GBM (DIP + CNN)"]


def decision_figures(results: dict, curves: dict, importances, true_strict: list[str], out: Path) -> None:
    """Recall-vs-false-reject curves, C1 per-defect F1, method summary, M1 importances, verdict confusion."""
    from shelfready.decide.verdict import CODES, NAMES, VERDICTS

    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    methods = [m for m in MAIN_METHODS if m in results]

    # 1. defect recall vs false-reject rate (val), chosen operating point marked
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, m in enumerate(methods):
        c = curves[m].sort_values("false_reject_rate")
        ax.plot(c["false_reject_rate"], c["defect_recall"], color=SERIES[i], label=m, linewidth=2)
        ch = c[c["chosen"]].iloc[0]
        ax.plot(ch["false_reject_rate"], ch["defect_recall"], "o", color=SERIES[i], markersize=8,
                markeredgecolor="#fcfcfb", markeredgewidth=2)
    budget = 0.05
    ax.axvline(budget, color=INK2, linewidth=1, linestyle="--")
    ax.annotate("false-reject budget", (budget, 0.02), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("false-reject rate (clean images flagged)")
    ax.set_ylabel("defect recall (defective images flagged)")
    ax.set_title("Operating curves on validation (● = chosen point)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "decision_curves.png", dpi=130)
    plt.close(fig)

    # 2. C1: per-defect F1, B0 vs B1 (test)
    b0, b1 = results.get("B0 rules, global"), results.get("B1 rules, product-aware")
    if b0 and b1:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        y = np.arange(len(CODES))
        for i, (r, lab) in enumerate(((b0, "B0 global"), (b1, "B1 product-aware"))):
            ax.barh(y + (i - 0.5) * 0.38, [r["per_defect"][c]["f1"] for c in CODES], 0.34, color=SERIES[i], label=lab)
        ax.set_yticks(y, [f"{c} {NAMES[c]}" for c in CODES])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("F1 on test")
        ax.set_title("C1: global vs product-aware measurement (rules)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "decision_c1_per_defect.png", dpi=130)
        plt.close(fig)

    # 3. method summary (test): three small panels on a shared 0..1 scale
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    y = np.arange(len(methods))
    for ax, key, title in zip(axes, ("macro_f1", "defect_recall", "false_reject_rate"),
                              ("macro-F1 ↑", "defect recall ↑", "false-reject rate ↓")):
        vals = [results[m][key] for m in methods]
        ax.barh(y, vals, 0.6, color=SERIES[0])
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8,
                        color=INK2)
        ax.set_title(title)
        ax.set_xlim(0, 1.1)
    axes[0].set_yticks(y, methods)
    axes[0].invert_yaxis()
    fig.suptitle("C3: decision methods on the synthetic test split", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "decision_methods.png", dpi=130)
    plt.close(fig)

    # 4. M1 feature importances
    if importances is not None and importances.sum() > 0:
        top = importances.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 5))
        ax.barh(range(len(top)), top.to_numpy() / importances.sum(), 0.6, color=SERIES[0])
        ax.set_yticks(range(len(top)), top.index, fontsize=8)
        ax.set_xlabel("share of total split gain (all 10 defect models)")
        ax.set_title("M1: which DIP measurements the model relies on")
        fig.tight_layout()
        fig.savefig(out / "decision_m1_importance.png", dpi=130)
        plt.close(fig)

    # 5. verdict confusion matrix (strict profile) for M1
    m1 = results.get("M1 GBM, DIP features")
    if m1:
        conf = pd.DataFrame(m1["verdicts"]["strict_white_bg"]["confusion_true_rows_pred_cols"]).T.reindex(
            index=VERDICTS, columns=VERDICTS).fillna(0)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        ax.imshow(conf.to_numpy(), cmap="Blues")
        for i in range(3):
            for j in range(3):
                v = int(conf.iat[i, j])
                ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                        color="#fcfcfb" if v > conf.to_numpy().max() * 0.6 else INK)
        ax.set_xticks(range(3), VERDICTS)
        ax.set_yticks(range(3), VERDICTS)
        ax.set_xlabel("predicted verdict")
        ax.set_ylabel("true verdict")
        ax.set_title("M1 verdicts, strict_white_bg (test)")
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(out / "decision_verdict_confusion.png", dpi=130)
        plt.close(fig)


def restoration_figures(res: dict, e2e: pd.DataFrame, test: pd.DataFrame, out: Path) -> None:
    """C4 component PSNR, order experiment, per-defect fix success, before/after grid."""
    from shelfready.config import PROJECT_ROOT
    from shelfready.decide.verdict import NAMES
    from shelfready.io import read_image

    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    c4 = res["c4_components"]
    codes = sorted(c4)
    if codes:
        cols = 4
        rows_n = int(np.ceil(len(codes) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(14, 2.9 * rows_n), squeeze=False)
        for ax, code in zip(axes.ravel(), codes):
            ms = list(c4[code])
            vals = [c4[code][m]["psnr"] for m in ms]
            colors = [GRID_BAR if m.startswith("(degraded") else SERIES[0] for m in ms]
            ax.barh(range(len(ms)), vals, 0.6, color=colors)
            for i, v in enumerate(vals):
                ax.annotate(f"{v:.1f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
            ax.set_yticks(range(len(ms)), ms, fontsize=7)
            ax.invert_yaxis()
            base_code = code.split()[0]
            ax.set_title(f"{code} {NAMES[base_code]}".replace(f"{base_code} ", f"{base_code} ", 1), fontsize=9)
            ax.set_xlabel("PSNR vs clean (dB)", fontsize=8)
        for ax in axes.ravel()[len(codes):]:
            ax.axis("off")
        fig.suptitle("C4/C6: fix alternatives vs the exact clean reference (test, oracle defect type)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "restoration_c4.png", dpi=120)
        plt.close(fig)

    order = res["order_experiment"]
    if order:
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
        ks = ["degraded", "sharpen only", "sharpen → denoise", "denoise → sharpen"]
        ks = [k for k in ks if k in order]
        for ax, key, lab in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
            vals = [order[k][key] for k in ks]
            ax.barh(range(len(ks)), vals, 0.6, color=[GRID_BAR if k == "degraded" else SERIES[0] for k in ks])
            for i, v in enumerate(vals):
                ax.annotate(f"{v:.3f}" if key == "ssim" else f"{v:.2f}", (v, i), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK2)
            ax.set_yticks(range(len(ks)), ks)
            ax.invert_yaxis()
            ax.set_xlabel(lab)
            ax.set_xlim(min(vals) * 0.95, max(vals) * 1.03)
        fig.suptitle("Order experiment: blur σ1.5 + noise σ8 on clean test images", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "restoration_order.png", dpi=130)
        plt.close(fig)

    per = res["end_to_end"]["per_flagged_defect"]
    if per:
        codes = sorted(per)
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        vals = [per[c]["success_rate"] for c in codes]
        ax.barh(range(len(codes)), vals, 0.6, color=SERIES[0])
        for i, c in enumerate(codes):
            ax.annotate(f"{vals[i]:.0%} of {per[c]['n_attempted']}", (vals[i], i), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set_yticks(range(len(codes)), [f"{c} {NAMES[c]}" for c in codes])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.2)
        ax.set_xlabel("share passing re-inspection after auto-fix")
        ax.set_title("Fix success rate by flagged defect (strict_white_bg, test)")
        fig.tight_layout()
        fig.savefig(out / "restoration_fix_success.png", dpi=130)
        plt.close(fig)

    # before / after: one AUTO_FIXED example per single flagged defect
    ok = e2e[(e2e["final_verdict"] == "AUTO_FIXED") & ~e2e["flagged"].str.contains(r"\|")]
    ex = ok.groupby("flagged").head(1)
    if len(ex):
        import json
        from shelfready.data.synth_defects import base_render
        tt = test.set_index("image_id")
        fig, axes = plt.subplots(len(ex), 3, figsize=(7.5, 2.6 * len(ex)), squeeze=False)
        for r, row in enumerate(ex.itertuples()):
            m = tt.loc[row.image_id]
            clean = read_image(PROJECT_ROOT / m["clean_ref_path"])
            cm = cv2.imread(str(PROJECT_ROOT / m["clean_ref_mask_path"]), 0)
            ref, _ = base_render(clean, cm, json.loads(m["base_params"]))
            panels = [(read_image(PROJECT_ROOT / m["image_path"]), f"input ({row.flagged} flagged)"),
                      (read_image(PROJECT_ROOT / "data/fixed" / f"{row.image_id}.png"), f"auto-fixed: {row.fixes}"),
                      (ref, "clean reference")]
            for c, (img, title) in enumerate(panels):
                axes[r, c].imshow(img)
                axes[r, c].set_title(title[:48], fontsize=7)
        _clean_axes(axes)
        fig.tight_layout()
        fig.savefig(out / "restoration_before_after.png", dpi=110)
        plt.close(fig)


GRID_BAR = "#c3c2b7"


def segmentation_figures(df: pd.DataFrame, ab_table: pd.DataFrame, items: list[dict], seg: dict,
                         s1_cfg: dict, side: int, out: Path) -> None:
    """All Phase-2 figures."""
    from shelfready.segment.classical import segment_classical
    from shelfready.segment.grabcut import segment_grabcut
    from shelfready.segment.learned import segment_learned

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from eval_segmentation import load_pair  # noqa: E402

    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    by_id = {it["image_id"]: it for it in items}
    s1 = df[df["method"] == "S1"].set_index("image_id")

    # ---- 1. S1 step by step (thresholding + morphology explained with pictures)
    picks = []
    comp = s1[s1["set"] == "composites"]
    for style in ("solid", "off_white"):
        c = comp[comp["style"] == style]
        if len(c):
            picks.append(c["iou"].idxmax())
    fig, axes = plt.subplots(len(picks), 6, figsize=(13, 2.4 * len(picks)), squeeze=False)
    for r, iid in enumerate(picks):
        rgb, gt = load_pair(by_id[iid], side)
        mask, st = segment_classical(rgb, s1_cfg, return_steps=True)
        panels = [(rgb, "input"), (st["delta_e"], f"ΔE from background\n(Otsu t = {st['threshold']:.1f})"),
                  (st["binary"], "threshold"), (st["open_close"], "opening → closing"),
                  (st["components"], "large components"), (_overlay(rgb, mask), "holes filled (outline)")]
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap="Blues" if img.ndim == 2 and img.dtype != np.uint8 else "gray")
            ax.set_title(title, fontsize=8)
    _clean_axes(axes)
    fig.tight_layout()
    fig.savefig(out / "seg_steps.png", dpi=120)
    plt.close(fig)

    # ---- 2. method comparison grid (incl. a white-on-white failure and a cluttered background)
    rows = []
    for style in ("gradient", "clutter"):
        c = comp[comp["style"] == style]
        if len(c):
            rows.append((c["iou"].idxmin(), f"composite: {style} (S1 worst)"))
    cl = s1[(s1["set"] == "clean") & (s1["product_mean_L"] > 75)]
    if len(cl):
        rows.append((cl["iou"].idxmin(), "light product on white (S1 worst)"))
    fgd = s1[s1["set"] == "finegrain"]
    if len(fgd):
        rows.append((fgd["iou"].idxmax(), "real photo (S1 best)"))
        rows.append((fgd["iou"].idxmin(), "real photo (S1 worst)"))
    methods = ["S1", "S2", "S3", "S3_full"]
    fig, axes = plt.subplots(len(rows), 2 + len(methods), figsize=(14, 2.5 * len(rows)), squeeze=False)
    scores = df.set_index(["image_id", "method"])["iou"]
    for r, (iid, label) in enumerate(rows):
        rgb, gt = load_pair(by_id[iid], side)
        m1 = segment_classical(rgb, s1_cfg)
        preds = {"S1": m1, "S2": segment_grabcut(rgb, m1, seg["s2"]),
                 "S3": segment_learned(rgb, seg["s3"]), "S3_full": segment_learned(rgb, seg["s3_full"])}
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(label, fontsize=7)
        axes[r, 1].imshow(gt, cmap="gray")
        axes[r, 1].set_title("ground truth", fontsize=8)
        for c, m in enumerate(methods):
            axes[r, 2 + c].imshow(preds[m], cmap="gray")
            axes[r, 2 + c].set_title(f"{METHOD_LABEL[m]}\nIoU {scores[(iid, m)]:.3f}", fontsize=7)
    _clean_axes(axes)
    fig.tight_layout()
    fig.savefig(out / "seg_comparison.png", dpi=110)
    plt.close(fig)

    # ---- 3. SE ablation: IoU vs closing-SE size, one line per shape
    fig, ax = plt.subplots(figsize=(5, 3.2))
    se = ab_table.loc["se"]["macro_mean"]
    for i, shape in enumerate(("ellipse", "rect")):
        pts = sorted((int(v.split("-")[1]), s) for v, s in se.items() if v.startswith(shape))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=SERIES[i], label=shape)
        ax.annotate(shape, (pts[-1][0], pts[-1][1]), xytext=(5, 0), textcoords="offset points",
                    color=INK2, fontsize=8, va="center")
    ax.set_xlabel("closing structuring-element size (px)")
    ax.set_ylabel("mean IoU (val, macro over sets)")
    ax.set_title("S1: structuring-element shape and size")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "seg_ablation_se.png", dpi=130)
    plt.close(fig)

    # ---- 4. IoU per background style and method (grouped bars)
    styles = sorted(comp["style"].unique()) if len(comp) else []
    if styles:
        cm = df[df["set"] == "composites"].groupby(["style", "method"])["iou"].mean().unstack()
        fig, ax = plt.subplots(figsize=(9, 3.4))
        width = 0.16
        x = np.arange(len(styles))
        for i, m in enumerate(METHOD_ORDER):
            ax.bar(x + (i - 2) * width, cm.loc[styles, m], width * 0.88, color=SERIES[i], label=METHOD_LABEL[m])
        ax.set_xticks(x, styles)
        ax.set_ylabel("mean IoU (test composites)")
        ax.set_ylim(0, 1)
        ax.set_title("Segmentation IoU by background style")
        ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "seg_by_style.png", dpi=130)
        plt.close(fig)

    # ---- 5. confidence vs true IoU
    sets = ["composites", "clean", "degraded", "finegrain"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, m in zip(axes, ("S1", "S3")):
        x = df[df["method"] == m]
        for i, s in enumerate(sets):
            xs = x[x["set"] == s]
            ax.scatter(xs["confidence"], xs["iou"], s=12, alpha=0.6, color=SERIES[i], label=s,
                       edgecolors="#fcfcfb", linewidths=0.5)
        ax.set_xlabel("mask confidence score")
        ax.set_title(f"{METHOD_LABEL[m]}")
    axes[0].set_ylabel("true IoU")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "seg_confidence.png", dpi=130)
    plt.close(fig)
