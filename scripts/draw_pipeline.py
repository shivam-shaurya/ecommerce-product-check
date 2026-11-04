"""Block diagram of the ShelfReady pipeline (where DIP and AI/CV are used) → docs/figures/pipeline.png.

Drawn with matplotlib so no extra toolchain is needed; docs/figures/pipeline.mmd is the text version.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.report.style import INK, INK2, SERIES, SURFACE

DIP, AI, IO = "#d6e6fa", "#fde3d6", "#ecebe6"  # light fills; text stays in ink colours

BOXES = {
    "input": (0.02, 0.62, 0.11, 0.2, IO, "Input image\n(upload / folder)"),
    "pre": (0.16, 0.62, 0.13, 0.2, DIP, "Preprocess\n• working copy (area\n  interpolation)\n• Lab / HSV / grey"),
    "seg": (0.32, 0.55, 0.17, 0.34, DIP, "Segmentation\n• S1: ΔE from border colour\n  → threshold → open/close\n  → components → holes\n  → Canny\n• S3: U²-Net (AI)\n• hybrid + confidence"),
    "meas": (0.52, 0.55, 0.18, 0.34, DIP, "Product-aware measures\n• Laplacian / Tenengrad / FFT\n• Immerkær noise\n• L* histogram, clipping\n• a*b* of background\n• ΔE white fraction\n• bbox / centroid\n• morph. text, Hough border"),
    "dec": (0.73, 0.55, 0.13, 0.34, AI, "Decision\n• rules (B0/B1)\n• GBM on DIP features\n• CNN embeddings\n• fusion\n+ YAML profile\n→ verdict"),
    "card": (0.885, 0.62, 0.105, 0.2, IO, "Report card\nJSON + evidence\nmaps + panel"),
    "fix": (0.52, 0.12, 0.34, 0.18, DIP, "Auto-fix (classical DIP)\nborder → white balance (bg reference) → background whitening\n→ gamma / contrast stretch → median / NLM denoise\n→ unsharp mask → reframe → Lanczos upscale"),
    "ver": (0.885, 0.12, 0.105, 0.18, IO, "Re-verify\n(full inspection\nagain)"),
}


def main() -> int:
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(15, 5.6))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    centre = {}
    for k, (x, y, w, h, fc, text) in BOXES.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                    fc=fc, ec=INK2, lw=1))
        ax.text(x + 0.008, y + h - 0.02, text, va="top", ha="left", color=INK, fontsize=7.6)
        centre[k] = (x, y, w, h)

    def arrow(a, b, label="", side="r2l", rad=0.0):
        xa, ya, wa, ha = centre[a]
        xb, yb, wb, hb = centre[b]
        if side == "r2l":
            p, q = (xa + wa, ya + ha / 2), (xb, yb + hb / 2)
        elif side == "down":
            p, q = (xa + wa / 2, ya), (xb + wb / 2, yb + hb)
        else:
            p, q = (xa + wa, ya + ha / 2), (xb, yb + hb / 2)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.2,
                                     connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((p[0] + q[0]) / 2, max(p[1], q[1]) + 0.13, label, ha="center", fontsize=7.5, color=INK2)

    arrow("input", "pre")
    arrow("pre", "seg")
    arrow("seg", "meas")
    arrow("meas", "dec")
    arrow("dec", "card", "PASS / REJECT")
    arrow("dec", "fix", side="down")
    ax.text(0.80, 0.42, "AUTO_FIX", fontsize=7.5, color=INK2)
    arrow("fix", "ver")
    xa, ya, wa, ha = centre["ver"]
    ax.add_patch(FancyArrowPatch((xa + wa / 2, ya + ha), (xa + wa / 2, centre["card"][1]), arrowstyle="-|>",
                                 mutation_scale=12, color=INK2, lw=1.2))
    ax.text(xa + wa / 2 + 0.005, 0.45, "AUTO_FIXED\nor REJECT", fontsize=7.5, color=INK2)
    for i, (fc, lab) in enumerate(((DIP, "classical DIP stage"), (AI, "AI / CV stage"), (IO, "input / output"))):
        ax.add_patch(FancyBboxPatch((0.02 + i * 0.15, 0.95), 0.018, 0.035, boxstyle="round,pad=0.002", fc=fc, ec=INK2))
        ax.text(0.045 + i * 0.15, 0.967, lab, va="center", fontsize=8, color=INK)
    ax.text(0.02, 0.06, "Evidence maps for every flag: sharpness heatmap · noise map ·\nnon-white overlay · clipped pixels · "
            "bbox + centre · text boxes · border band", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.suptitle("ShelfReady pipeline — where DIP and AI/CV are used", fontsize=11, color=INK, x=0.02, ha="left")
    for out in (ROOT / "docs/figures/pipeline.png", ROOT / "reports/figures/pipeline.png"):
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    _ = SERIES
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
