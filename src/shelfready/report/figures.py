"""Report figures. Each function reads results and writes PNGs to reports/figures/."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shelfready.report.style import INK2, SERIES, apply_style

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
