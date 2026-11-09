"""Report card: JSON (PROJECT_BRIEF §8.6 schema) + evidence PNGs + a one-page PNG panel per image."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shelfready.evidence.maps import all_evidence
from shelfready.fix.pipeline import inspect_fix_verify
from shelfready.io import write_image
from shelfready.report.style import INK, INK2, apply_style

VERDICT_COLOUR = {"PASS": "#0ca30c", "AUTO_FIXED": "#2a78d6", "AUTO_FIX": "#2a78d6", "REJECT": "#d03b3b"}


def build_card(res: dict, image_id: str, profile: dict, total_ms: float, evidence_prefix: str | None = None) -> dict:
    """The report-card dict (PROJECT_BRIEF §8.6 schema) for one inspect → fix → re-verify result."""
    first = res["first"]
    pre = f"{evidence_prefix}/" if evidence_prefix else ""
    return {
        "image_id": image_id,
        "profile": profile["name"],
        "verdict": res["final_verdict"],
        "first_verdict": first.verdict,
        "violations": [{**v, "evidence": f"{pre}evidence/{v['evidence']}.png"} for v in first.violations],
        "fixes_applied": res["fixes_applied"],
        "post_fix_verdict": res["second"].verdict if res["second"] else None,
        "post_fix_remaining_violations": [v["rule_id"] for v in res["second"].violations] if res["second"] else [],
        "segmentation": {k: float(first.features[k]) for k in ("seg_agreement", "seg_used_s1", "seg_confidence")},
        "original_size": list(first.wi.original.shape[:2]),
        "timings_ms": {**{k: round(v, 1) for k, v in first.artefacts["timings_ms"].items()},
                       "total_inspect_fix_verify": round(total_ms, 1)},
        "note": "Profiles are illustrative, modelled on publicly available seller guidelines; not official rules.",
    }


def evidence_images(first, profile: dict) -> dict[str, np.ndarray]:
    return all_evidence(first.wi, first.mask, first.features, first.artefacts,
                        profile["background"].get("white_delta_e_max") or 3.0)


def run_and_report(rgb: np.ndarray, image_id: str, profile: dict, out_dir: Path, fix: bool = True) -> dict:
    """Inspect (and optionally fix + re-verify) one image; write report.json, evidence/, panel.png, fixed.png."""
    t0 = time.perf_counter()
    res = inspect_fix_verify(rgb, profile, do_fix=fix)
    total_ms = (time.perf_counter() - t0) * 1e3
    first = res["first"]
    d = out_dir / image_id
    (d / "evidence").mkdir(parents=True, exist_ok=True)
    ev = evidence_images(first, profile)
    for k, img in ev.items():
        write_image(d / "evidence" / f"{k}.png", img)
    write_image(d / "mask.png", first.mask)
    if res["fixed_rgb"] is not None:
        write_image(d / "fixed.png", res["fixed_rgb"])
    card = build_card(res, image_id, profile, total_ms, evidence_prefix=image_id)
    (d / "report.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    panel(first, res, ev, card, d / "panel.png")
    return card


def panel(first, res: dict, ev: dict, card: dict, path: Path) -> None:
    """One-page summary: original | mask | evidence for each violation | fixed | verdict text."""
    apply_style()
    shown = [("original", first.wi.rgb), ("inspection mask", first.mask)]
    for v in first.violations[:4]:
        shown.append((f"{v['rule_id']} evidence", ev[v["evidence"]]))
    if res["fixed_rgb"] is not None:
        shown.append(("auto-fixed", res["fixed_rgb"]))
    n = len(shown)
    fig = plt.figure(figsize=(3 * n, 4.6))
    for i, (title, img) in enumerate(shown):
        ax = fig.add_axes([i / n + 0.005, 0.32, 1 / n - 0.01, 0.6])
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    verdict = card["verdict"]
    fig.text(0.01, 0.24, verdict, fontsize=18, weight="bold", color=VERDICT_COLOUR.get(verdict, INK))
    fig.text(0.16, 0.25, f"profile: {card['profile']}   ·   first verdict: {card['first_verdict']}"
             f"   ·   fixes: {', '.join(card['fixes_applied']) or 'none'}", fontsize=8, color=INK2)
    lines = [f"{v['rule_id']} {v['defect']} (sev {v['severity']}): measured {v['measured']:.3g} [{v['unit']}], "
             f"clean range {v['clean_reference_range_1_99pct'][0]:.3g}–{v['clean_reference_range_1_99pct'][1]:.3g}"
             f"{'' if v['fixable'] else ' · not fixable'} — {v['seller_message']}" for v in first.violations]
    fig.text(0.01, 0.02, "\n".join(lines) or "No violations.", fontsize=7, color=INK, va="bottom", wrap=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
