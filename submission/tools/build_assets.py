"""Shared figures for the submission documents (report, slides, poster).

    python submission/tools/build_assets.py            # everything; USP 4 verdicts computed live
    python submission/tools/build_assets.py --reuse    # reuse build/usp4_profiles.json (layout iteration only)

Outputs (submission/build/):
    fig_flowchart.png   methodology flowchart with the decision branches and the re-verify loop
    fig_usp.png         2x2 grid, one panel per USP, built from real pipeline outputs
    fig_regions.png     strip: input, mask, region map, evidence overlay
    usp4_profiles.json  the verdicts shown in USP 4 (computed by the inspector, never typed)

No result number is typed here: verdicts and rule IDs come from out/demo/summary.csv or from a live run of
shelfready.fix.pipeline.inspect_fix_verify.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
BUILD = ROOT / "submission" / "build"
SAMPLES = ROOT / "data" / "samples"
DEMO = ROOT / "out" / "demo"

from shelfready.measure.regions import make_regions  # noqa: E402
from shelfready.report.style import GRID, INK, INK2, SERIES, SURFACE, apply_style  # noqa: E402

DPI = 150
FONT = ["Arial", "Segoe UI", "DejaVu Sans"]
DIP_FILL, AI_FILL, IO_FILL = "#d6e6fa", "#fde3d6", "#ecebe6"  # same light fills as docs/figures/pipeline.png
VERDICT_COLOUR = {"PASS": SERIES[2], "AUTO_FIX": SERIES[0], "AUTO_FIXED": SERIES[0], "REJECT": SERIES[7]}
REGION_COLOUR = {"product": SERIES[0], "edge band": SERIES[3], "background": "#c9c8c2"}
PROFILES = ["strict_white_bg", "fashion_catalog", "secondary_lifestyle"]
USP4_CANDIDATES = ["coloured_bg", "offwhite_bg", "small_product", "text"]
USP = ["USP 1: Product-aware measurement", "USP 2: Evidence for every flag",
       "USP 3: Inspect → fix → re-verify", "USP 4: Policy as config"]


# ----------------------------------------------------------------------------- helpers
def setup() -> None:
    apply_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT, "axes.grid": False})


def img(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def summary() -> dict[str, dict]:
    """out/demo/summary.csv keyed by sample name (verdicts, violated rule ids, fixes)."""
    with open(DEMO / "summary.csv", encoding="utf-8", newline="") as f:
        return {Path(r["image"].replace("\\", "/")).stem: r for r in csv.DictReader(f)}


def region_map(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(input, mask, region overlay) for a demo sample; regions from shelfready.measure.regions."""
    rgb = img(SAMPLES / f"{name}.jpg")
    mask = np.asarray(Image.open(DEMO / name / "mask.png").convert("L"))
    if mask.shape != rgb.shape[:2]:
        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    reg = make_regions(mask)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None].repeat(3, 2)
    out = gray.copy()
    for m, colour, alpha in [(reg.background, REGION_COLOUR["background"], 0.55),
                             (reg.product, REGION_COLOUR["product"], 0.55),
                             (reg.edge_band, REGION_COLOUR["edge band"], 1.0)]:
        c = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        out[m] = (1 - alpha) * gray[m] + alpha * c
    return rgb, mask, out.clip(0, 255).astype(np.uint8)


def show(ax, im, title: str | None = None, fs: float = 15, frame: str = GRID, lw: float = 1.2, cmap=None) -> None:
    ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True), s.set_color(frame), s.set_linewidth(lw)
    if title:
        ax.set_title(title, fontsize=fs, color=INK, pad=7)


def chip(ax, x, y, w, h, text, colour, fs=15):
    """Filled rounded verdict chip centred on (x, y); white bold text."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h * 0.28}",
                                fc=colour, ec="none", zorder=3, clip_on=False))
    ax.text(x, y, text, ha="center", va="center", color="white", fontsize=fs, fontweight="bold", zorder=4)


def save(fig, name: str) -> Path:
    p = BUILD / name
    fig.savefig(p, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- (a) flowchart
def fig_flowchart() -> Path:
    W, H = 16.0, 6.15
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis("off")
    TFS, BFS = 17, 14.5

    def box(x0, x1, y0, y1, title, body, fill):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fill, ec=INK2, lw=1.4, zorder=2))
        if body:
            ax.text((x0 + x1) / 2, y1 - 0.2, title, ha="center", va="top", fontsize=TFS, fontweight="bold",
                    color=INK, linespacing=1.15, zorder=3)
            nt = title.count("\n") + 1
            ax.text((x0 + x1) / 2, (y0 + y1 - 0.2 - 0.3 * nt) / 2, body, ha="center", va="center", fontsize=BFS,
                    color=INK, linespacing=1.3, zorder=3)
        else:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, title, ha="center", va="center", fontsize=TFS,
                    fontweight="bold", color=INK, linespacing=1.25, zorder=3)

    def arrow(pts, colour=INK2, lw=2.2):
        """Orthogonal polyline with an arrow head on the last segment."""
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=lw, solid_capstyle="round", zorder=1)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=22, color=colour, lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=1))

    def diamond(cx, cy, hw, hh, text):
        ax.add_patch(Polygon([(cx - hw, cy), (cx, cy + hh), (cx + hw, cy), (cx, cy - hh)], closed=True,
                             fc="white", ec=INK2, lw=1.4, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=BFS, fontweight="bold", color=INK,
                linespacing=1.15, zorder=3)

    y0, y1 = 3.1, 5.4
    ym = (y0 + y1) / 2
    box(0.12, 1.32, ym - 0.6, ym + 0.6, "Input\nimage", "", IO_FILL)
    box(1.72, 3.57, y0, y1, "1 Preprocess", "working copy\n(1024 px)\nLab · HSV · gray", DIP_FILL)
    box(3.97, 6.12, y0, y1, "2 Segment", "S1 classical ΔE\n+ S3 U²-Net\n→ hybrid mask\n+ confidence", DIP_FILL)
    box(6.52, 8.62, y0, y1, "3 Measure", "product · edge\nband · background\n11 checks\n(D01–D11)", DIP_FILL)
    box(9.02, 10.72, y0, y1, "4 Decide", "model scores\n+ YAML\nprofile", AI_FILL)
    for a, b in [(1.32, 1.72), (3.57, 3.97), (6.12, 6.52), (8.62, 9.02), (10.72, 11.02)]:
        arrow([(a, ym), (b, ym)])
    dx = 11.82
    diamond(dx, ym, 0.8, 0.8, "Verdict")

    cw, ch, cx = 1.4, 0.52, 13.5
    pass_y = 5.6
    arrow([(dx, ym + 0.8), (dx, pass_y), (cx - cw / 2, pass_y)], VERDICT_COLOUR["PASS"])
    chip(ax, cx, pass_y, cw, ch, "PASS", VERDICT_COLOUR["PASS"])
    arrow([(dx + 0.8, ym), (cx - cw / 2, ym)], VERDICT_COLOUR["REJECT"])
    chip(ax, cx, ym, cw, ch, "REJECT", VERDICT_COLOUR["REJECT"])

    # AUTO_FIX branch: fix, then the loop back to stage 2
    fy0, fy1 = 0.3, 1.9
    fym = (fy0 + fy1) / 2
    arrow([(dx, ym - 0.8), (dx, 2.86)], VERDICT_COLOUR["AUTO_FIX"])
    chip(ax, dx, 2.6, 1.5, ch, "AUTO_FIX", VERDICT_COLOUR["AUTO_FIX"])
    arrow([(dx, 2.34), (dx, fy1)], VERDICT_COLOUR["AUTO_FIX"])
    box(7.2, 12.1, fy0, fy1, "5 Fix (classical DIP, fixed order)",
        "border → white balance → background whitening →\n"
        "exposure / contrast → denoise → sharpen → reframe", DIP_FILL)
    lx = 5.05
    arrow([(7.2, fym), (lx, fym), (lx, y0)], VERDICT_COLOUR["AUTO_FIX"], lw=2.8)
    ax.text((7.2 + lx) / 2 + 0.05, fym + 0.14, "re-verify", ha="center", va="bottom", fontsize=TFS,
            fontweight="bold", color=VERDICT_COLOUR["AUTO_FIX"])
    ax.text((7.2 + lx) / 2 + 0.05, fym - 0.14, "re-inspect the fixed\nimage (stages 2–4)", ha="center",
            va="top", fontsize=BFS - 1, color=INK2, linespacing=1.2)

    d2x = 13.05
    arrow([(12.1, fym), (d2x - 0.72, fym)])
    diamond(d2x, fym, 0.72, 0.72, "Passes\nnow?")
    arrow([(d2x, fym + 0.72), (d2x, ym - ch / 2)], VERDICT_COLOUR["REJECT"])
    ax.text(d2x + 0.1, 2.5, "no", ha="left", va="center", fontsize=BFS, color=INK2)
    fx = 15.1
    arrow([(d2x + 0.72, fym), (fx - 0.78, fym)], VERDICT_COLOUR["AUTO_FIXED"])
    ax.text((d2x + 0.72 + fx - 0.78) / 2 - 0.05, fym + 0.1, "yes", ha="center", va="bottom", fontsize=BFS, color=INK2)
    chip(ax, fx, fym, 1.56, ch, "AUTO_FIXED", VERDICT_COLOUR["AUTO_FIXED"], fs=14)

    # report card, reached from every outcome
    rx0, rx1, ry0 = 14.55, 15.88, 3.55
    box(rx0, rx1, ry0, 5.95, "6 Report\ncard", "JSON +\nevidence\nmaps", IO_FILL)
    arrow([(cx + cw / 2, pass_y), (rx0, pass_y)])
    arrow([(cx + cw / 2, ym), (rx0, ym)])
    arrow([(fx + 0.1, fym + ch / 2), (fx + 0.1, ry0)])

    lg = ax.legend(handles=[Patch(fc=DIP_FILL, ec=INK2, label="Classical DIP stage"),
                            Patch(fc=AI_FILL, ec=INK2, label="Learned models + policy"),
                            Patch(fc=IO_FILL, ec=INK2, label="Input / output")],
                   loc="lower left", bbox_to_anchor=(0.006, 0.04), fontsize=BFS, frameon=False,
                   handlelength=1.5, handleheight=1.1, labelspacing=0.55, borderaxespad=0)
    for t in lg.get_texts():
        t.set_color(INK)
    return save(fig, "fig_flowchart.png")


# ----------------------------------------------------------------------------- USP 4 (live)
def compute_usp4(reuse: bool) -> dict:
    out_path = BUILD / "usp4_profiles.json"
    if reuse and out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    from shelfready.config import load_profile
    from shelfready.fix.pipeline import inspect_fix_verify
    from shelfready.io import read_image

    samples = {}
    for name in USP4_CANDIDATES:
        rgb = read_image(SAMPLES / f"{name}.jpg")
        samples[name] = {}
        for p in PROFILES:
            r = inspect_fix_verify(rgb, load_profile(p))
            samples[name][p] = {"first_verdict": r["first"].verdict, "final_verdict": r["final_verdict"],
                                "violated_rule_ids": [v["rule_id"] for v in r["first"].violations],
                                "fixes_applied": list(r["fixes_applied"])}
            print(f"  usp4 {name:14s} {p:20s} {r['first'].verdict} -> {r['final_verdict']}")
    n_distinct = {n: len({v["final_verdict"] for v in samples[n].values()}) for n in USP4_CANDIDATES}
    differing = sorted((n for n in USP4_CANDIDATES if n_distinct[n] >= 2), key=lambda n: -n_distinct[n])
    if not differing:
        raise RuntimeError("no candidate sample has different verdicts across profiles")
    data = {"note": "Computed live by shelfready.fix.pipeline.inspect_fix_verify (submission/tools/build_assets.py). "
                    "Profiles are illustrative, not official marketplace rules.",
            "image": f"data/samples/{differing[0]}.jpg", "shown": differing[:2], "profiles": PROFILES,
            "verdicts": samples[differing[0]], "all_candidates": samples}
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# ----------------------------------------------------------------------------- (b) USP grid
def panel_title(fig, sub, text: str, note: str) -> None:
    ax = fig.add_subplot(sub)
    ax.axis("off")
    ax.text(0, 1.0, text, ha="left", va="top", fontsize=21, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(0, 0.0, note, ha="left", va="bottom", fontsize=14.5, color=INK2, transform=ax.transAxes,
            linespacing=1.2)


def fig_usp(usp4: dict) -> Path:
    summ = summary()
    fig = plt.figure(figsize=(16, 10.9))
    outer = fig.add_gridspec(2, 2, left=0.022, right=0.978, top=0.972, bottom=0.028, wspace=0.085, hspace=0.11)
    for i in range(2):  # white panel cards
        for j in range(2):
            bb = outer[i, j].get_position(fig)
            fig.patches.append(FancyBboxPatch((bb.x0 - 0.012, bb.y0 - 0.014), bb.width + 0.024, bb.height + 0.028,
                                              boxstyle="round,pad=0,rounding_size=0.008", fc="white", ec=GRID,
                                              lw=1.2, transform=fig.transFigure, zorder=-1))

    def split(i, j, hspace=0.07):
        """Title strip on top, content below: the same proportions in every panel."""
        g = outer[i, j].subgridspec(2, 1, height_ratios=[0.15, 1], hspace=hspace)
        return g[0, 0], g[1, 0]

    # --- USP 1
    t, c = split(0, 0)
    panel_title(fig, t, USP[0], "Segment first, then measure each region separately.")
    g = c.subgridspec(1, 2, wspace=0.05)
    rgb, _, rmap = region_map("colour_cast")
    show(fig.add_subplot(g[0, 0]), rgb, "Input")
    ax = fig.add_subplot(g[0, 1])
    show(ax, rmap, "Region map")
    ax.legend(handles=[Patch(fc=REGION_COLOUR[k], ec=INK2, lw=0.6, label=k) for k in REGION_COLOUR],
              loc="lower center", ncol=3, fontsize=13, frameon=True, facecolor="white", edgecolor=GRID,
              framealpha=0.95, handlelength=1.1, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.5)

    # --- USP 2
    ev = [("offwhite_bg", "background", "non-white background"), ("small_product", "framing", "framing"),
          ("border", "border", "border"), ("noise", "noise", "noise")]
    t, c = split(0, 1)
    panel_title(fig, t, USP[1], "Each violated rule is reported with the map that shows where and why.")
    g = c.subgridspec(3, 4, height_ratios=[1, 1, 0.3], hspace=0.06, wspace=0.05)
    for k, (name, emap, label) in enumerate(ev):
        a0, a1 = fig.add_subplot(g[0, k]), fig.add_subplot(g[1, k])
        show(a0, img(SAMPLES / f"{name}.jpg"))
        show(a1, img(DEMO / name / "evidence" / f"{emap}.png"))
        if k == 0:
            a0.set_ylabel("input", fontsize=15, color=INK2, labelpad=6)
            a1.set_ylabel("evidence map", fontsize=15, color=INK2, labelpad=6)
        a1.text(0.5, -0.07, summ[name]["violations"], ha="center", va="top", fontsize=15.5, fontweight="bold",
                color=INK, transform=a1.transAxes)
        a1.text(0.5, -0.23, label, ha="center", va="top", fontsize=13.5, color=INK2, transform=a1.transAxes)

    # --- USP 3
    pairs = [n for n in ["offwhite_bg", "small_product", "colour_cast"] if summ[n]["verdict"] == "AUTO_FIXED"]
    t, c = split(1, 0, hspace=0.2)
    panel_title(fig, t, USP[2], "A fix counts only if the fixed image passes a full re-inspection.")
    g = c.subgridspec(2, len(pairs), hspace=0.2, wspace=0.06)
    for k, name in enumerate(pairs):
        a0, a1 = fig.add_subplot(g[0, k]), fig.add_subplot(g[1, k])
        show(a0, img(SAMPLES / f"{name}.jpg"), f"{summ[name]['violations']}  →  {summ[name]['first_verdict']}",
             fs=14.5, frame=VERDICT_COLOUR["AUTO_FIX"], lw=1.6)
        show(a1, img(DEMO / name / "fixed.png"), f"→  {summ[name]['verdict']}", fs=14.5,
             frame=VERDICT_COLOUR["PASS"], lw=1.6)
        if k == 0:
            a0.set_ylabel("inspect", fontsize=15, color=INK2, labelpad=6)
            a1.set_ylabel("fix + re-inspect", fontsize=15, color=INK2, labelpad=6)

    # --- USP 4
    shown = usp4["shown"]
    t, c = split(1, 1)
    panel_title(fig, t, USP[3], "Same image, only the YAML profile changes (illustrative profiles, not official rules).")
    g = c.subgridspec(len(shown), 1, hspace=0.12)
    for r, name in enumerate(shown):
        gr = g[r, 0].subgridspec(1, 2, width_ratios=[1, 2.75], wspace=0.04)
        show(fig.add_subplot(gr[0, 0]), img(SAMPLES / f"{name}.jpg"))
        ax = fig.add_subplot(gr[0, 1])
        ax.set_xlim(0, 3), ax.set_ylim(0, 1), ax.axis("off")
        for k, p in enumerate(PROFILES):
            v = usp4["all_candidates"][name][p]
            rules = ", ".join(v["violated_rule_ids"]) or "no rule violated"
            ax.text(k + 0.5, 0.84, p, ha="center", va="center", fontsize=14, color=INK)
            chip(ax, k + 0.5, 0.52, 0.9, 0.32, v["final_verdict"], VERDICT_COLOUR[v["final_verdict"]], fs=15)
            ax.text(k + 0.5, 0.21, rules, ha="center", va="center", fontsize=13.5, color=INK2)
    return save(fig, "fig_usp.png")


# ----------------------------------------------------------------------------- (c) regions strip
def fig_regions(name: str = "offwhite_bg", evidence: str = "background") -> Path:
    rgb, mask, rmap = region_map(name)
    rule = summary()[name]["violations"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.75))
    fig.subplots_adjust(left=0.008, right=0.992, top=0.9, bottom=0.115, wspace=0.03)
    show(axes[0], rgb, "(a) Input", fs=18)
    show(axes[1], mask, "(b) Product mask", fs=18, cmap="gray")
    show(axes[2], rmap, "(c) Region map", fs=18)
    show(axes[3], img(DEMO / name / "evidence" / f"{evidence}.png"), f"(d) Evidence map ({rule})", fs=18)
    fig.legend(handles=[Patch(fc=REGION_COLOUR[k], ec=INK2, lw=0.6, label=k) for k in REGION_COLOUR],
               loc="lower center", bbox_to_anchor=(0.623, 0.0), ncol=3, fontsize=15, frameon=False,
               handlelength=1.2, columnspacing=1.2, handletextpad=0.45)
    return save(fig, "fig_regions.png")


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    setup()
    usp4 = compute_usp4(reuse="--reuse" in sys.argv)
    for p in (fig_flowchart(), fig_usp(usp4), fig_regions()):
        print(p.relative_to(ROOT).as_posix(), Image.open(p).size)
    print("usp4:", {n: {p: v["final_verdict"] for p, v in usp4["all_candidates"][n].items()} for n in usp4["shown"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
