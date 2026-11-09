"""Regenerate the "Results snapshot" section of docs/GUIDE.md from results/*.json.

Numbers are never typed by hand: this script reads every JSON file in results/
and writes a short summary between the SNAPSHOT markers in the guide.

Usage: python scripts/update_results_snapshot.py [--results DIR] [--guide FILE]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- RESULTS_SNAPSHOT_START -->"
END = "<!-- RESULTS_SNAPSHOT_END -->"
SKIP_KEYS = {"meta", "versions", "generated_utc", "seed"}


def _flatten(obj: object, prefix: str = "", depth: int = 0, max_depth: int = 3) -> list[tuple[str, object]]:
    """Flatten nested dicts into (dotted.key, scalar) pairs, skipping metadata."""
    rows: list[tuple[str, object]] = []
    if isinstance(obj, dict) and depth < max_depth:
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            rows += _flatten(v, f"{prefix}.{k}" if prefix else str(k), depth + 1, max_depth)
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        rows.append((prefix, obj))
    return rows


def _fmt(v: object) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _render_dataset_stats(d: dict) -> list[str]:
    s = d["sources_per_split"]
    im = d["synthetic_images_per_split"]
    cur = d["curation"]
    return [f"Clean sources kept: {cur['kept']} of {cur['candidates_checked']} candidates "
            f"({cur['kept_product_types']} product types). Split train/val/test: sources "
            f"{s['train']}/{s['val']}/{s['test']}, synthetic images {im['train']}/{im['val']}/{im['test']}. "
            "Full tables: `docs/DATASET.md` §7."]


def _render_segmentation(d: dict) -> list[str]:
    methods = ["S1", "S1_white", "S2", "S3", "S3_full"]
    sets = [s for s in ("composites", "clean", "degraded", "finegrain") if s in d["test"]]
    lines = [f"S1 configuration selected on val: `{d['s1_selected']}`", "",
             "Mean IoU on **test** (Dice in brackets); ms = sequential ms/image at 1024 px:", "",
             "| method | " + " | ".join(f"{s} (n={d['test'][s]['S1']['n']})" for s in sets) + " | ms/image |",
             "|---|" + "---|" * (len(sets) + 1)]
    for m in methods:
        cells = [f"{d['test'][s][m]['iou_mean']:.3f} ({d['test'][s][m]['dice_mean']:.3f})" for s in sets]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {d['ms_per_image_sequential'][m]['mean']:.0f} |")
    if "hybrid" in d:
        hy = d["hybrid"]
        cells = [f"{hy['test'][s]['iou_mean']:.3f} ({hy['test'][s]['dice_mean']:.3f})" for s in sets]
        lines.append(f"| **H hybrid** (τ={hy['tau_selected_on_val']} on val) | " + " | ".join(cells)
                     + f" | ≈ S1 + S3 |")
        lines.append("")
        lines.append("Hybrid uses S1 on: " + ", ".join(f"{s} {hy['test'][s]['share_S1_used']:.0%}" for s in sets)
                     + " of images (otherwise S3).")
    lines += ["", "_'clean' is circular for S1 (GT masks were made by the same idea) — an upper bound only; "
                  "'degraded' is partly so (same GT, degraded pixels)._", "",
              "Composite IoU by background style:", "",
              "| style | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for st, row in d["composites_by_style"].items():
        lines.append(f"| {st} | " + " | ".join(f"{row[m]:.3f}" for m in methods) + " |")
    lines += ["", "Mask confidence vs true IoU:", "", "| mask | Spearman ρ | AUC (flag IoU<0.8) | share IoU<0.8 |",
              "|---|---|---|---|"]
    for m, c in d["confidence"].items():
        auc = "n/a" if c["auc_flag_bad_mask_iou_lt_0.8"] is None else f"{c['auc_flag_bad_mask_iou_lt_0.8']:.3f}"
        lines.append(f"| {m} | {c['spearman_conf_vs_iou']:.3f} | {auc} | {c['share_bad_masks']:.3f} |")
    return lines


def _render_measure_validation(d: dict) -> list[str]:
    lines = [f"{d['n_images_featurised']} images featurised, {d['n_features']} features. "
             "Train+val images that are clean or carry only the checked defect:", "",
             "| check | n | global ρ | global AUC | product-aware ρ | product-aware AUC |", "|---|---|---|---|---|---|"]
    for k, v in d["checks"].items():
        g, a = v["global"], v["product_aware"]
        lines.append(f"| {k} | {v['n']} | {g['spearman']:+.3f} | {g['auc']:.3f} | {a['spearman']:+.3f} | {a['auc']:.3f} |")
    return lines


def _render_decision(d: dict) -> list[str]:
    n = d["n"]
    lines = [f"Synthetic test n={n['test']} (threshold chosen on val n={n['val']}); "
             f"real holdout: {d['real_holdout_status']}.", "",
             "| method | macro-F1 | defect recall | false-reject rate | macro AUC | verdict acc. (strict) | ms/image* |",
             "|---|---|---|---|---|---|---|"]
    for m, r in d["methods"].items():
        ms = sum(r["ms_per_image"].values())
        lines.append(f"| {m} | {r['macro_f1']:.3f} | {r['defect_recall']:.3f} | {r['false_reject_rate']:.3f} | "
                     f"{r.get('macro_auc', float('nan')):.3f} | {r['verdicts']['strict_white_bg']['accuracy']:.3f} | {ms:.0f} |")
    if "deployment_model" in d:
        lines += ["", f"Deployment model (chosen on val): **{d['deployment_model']['method']}**."]
    lines += ["", "_*ms = segmentation + measurement (timed inside 6 parallel workers, an upper bound) + model._"]
    if any("real_holdout" in r for r in d["methods"].values()):
        lines += ["", "Real holdout:", "", "| method | n | macro-F1 | defect recall | false-reject rate |", "|---|---|---|---|---|"]
        for m, r in d["methods"].items():
            h = r.get("real_holdout")
            if h:
                lines.append(f"| {m} | {h['n']} | {h['macro_f1']:.3f} | {h['defect_recall']:.3f} | {h['false_reject_rate']:.3f} |")
    return lines


def _render_restoration(d: dict) -> list[str]:
    lines = ["C4/C6 — mean PSNR (dB) / SSIM vs the exact clean reference, test images with one defect (oracle type):", "",
             "| defect | method | PSNR | SSIM | ms | n |", "|---|---|---|---|---|---|"]
    for code, ms in d["c4_components"].items():
        for m, v in ms.items():
            lines.append(f"| {code} | {m} | {v['psnr']:.2f} | {v['ssim']:.3f} | {v['ms']:.0f} | {v['n']} |")
    o = d["order_experiment"]
    lines += ["", "Order experiment (blur + noise): " + ", ".join(f"{k}: {v['psnr']:.2f} dB / {v['ssim']:.3f}" for k, v in o.items()),
              "", f"Reframing: mean |fill − 0.9| = {d['framing_reframe']['mean_abs_fill_error_vs_0.9']:.4f}, "
                  f"mean centre offset = {d['framing_reframe']['mean_offset_after']:.3f} (n={d['framing_reframe']['n']})."]
    e = d["end_to_end"]
    lines += ["", f"End-to-end (strict_white_bg, {e['n_test']} test images): first verdicts {e['first_verdicts']}, "
                  f"final {e['final_verdicts']}. **Fix success rate {e['fix_success_rate']:.3f}** "
                  f"(among truly fixable: {e['fix_success_rate_among_truly_fixable']:.3f}). "
                  f"PSNR {e['psnr_degraded_mean']:.2f} → {e['psnr_fixed_mean']:.2f} dB, SSIM {e['ssim_degraded_mean']:.3f} → "
                  f"{e['ssim_fixed_mean']:.3f}; fixes lowering PSNR: {e['share_fixes_lowering_psnr']:.3f}.", "",
              "| flagged defect | attempted | success rate |", "|---|---|---|"]
    for c, v in e["per_flagged_defect"].items():
        lines.append(f"| {c} | {v['n_attempted']} | {v['success_rate']:.3f} |")
    return lines


def _render_runtime(d: dict) -> list[str]:
    s = d["setup"]
    st = ", ".join(f"{k} {v:.0f} ms" for k, v in d["ms_per_stage_mean"].items())
    return [f"{s['n_images']} images, sequential, one process ({s['logical_cores']} logical cores, {s['ram_gb']} GB RAM): "
            f"stages {st}; fix + re-inspect {d['ms_fix_and_reinspect_mean_when_fixed'] or 0:.0f} ms when a fix runs "
            f"({d['share_images_fixed']:.0%} of images). Total per image: mean {d['ms_total_per_image']['mean']:.0f} ms, "
            f"p95 {d['ms_total_per_image']['p95']:.0f} ms → **{d['images_per_minute']:.1f} images/minute**; "
            f"peak memory {d['peak_rss_mb']:.0f} MB."]


def _render_gap(d: dict) -> list[str]:
    s = d["segmentation_iou_hybrid"]
    lines = [f"Hybrid segmentation IoU: synthetic composites {s['synthetic_composites']:.3f} vs real photos "
             f"{s['real_finegrain']:.3f}."]
    lines.append(f"Decision on real holdout: {d['decision'] if isinstance(d['decision'], str) else 'see decision.json'}")
    return lines


def _render_failures(d: dict) -> list[str]:
    return [f"{d['n_cases']} automatically selected failure cases (figure `reports/figures/failure_gallery.png`): "
            + "; ".join(c["title"] for c in d["cases"]) + "."]


def _render_jpeg(d: dict) -> list[str]:
    r = d["deployed_rule"]
    op = "≥" if r["higher_is_worse"] else "≤"
    lines = [f"D11 JPEG artefacts (COULD) — val/test synthetic images re-encoded at PNG/q95/q85/q75 (acceptable) or "
             f"q30/q15/q5 (severity 1/2/3); threshold on val (max F1, false flags ≤ {d['protocol']['false_flag_budget']:.0%}). "
             f"Deployed: **{d['deployed_detector']}** (flag if `{r['feature']}` {op} {r['threshold']:.2f}).", "",
             "| detector | val F1 | test AUC | test F1 | test recall | test false-flag rate | flag rate ABO JPEGs | flag rate finegrain |",
             "|---|---|---|---|---|---|---|---|"]
    for n, v in d["detectors"].items():
        t, rf = v["test"], v["real_flag_rate"]
        lines.append(f"| {n} | {v['calibration_val']['val_f1']:.3f} | {t['auc']:.3f} | {t['f1']:.3f} | {t['recall']:.3f} | "
                     f"{t['false_flag_rate']:.3f} | {rf.get('ABO catalogue JPEGs', float('nan')):.3f} | "
                     f"{rf.get('finegrain photos', float('nan')):.3f} |")
    bq = d["test"]["by_quality"]
    lines += ["", "Deployed detector, test flag rate by encoding: " + ", ".join(f"{q}: {v['flag_rate']:.2f} (n={v['n']})" for q, v in bq.items())
              + f"; severity exact among detected: {d['test']['severity_exact_among_detected']:.3f}.",
              "", "Real published images (no D11 labels → flag rate, not a measured error rate): "
              + "; ".join(f"{s} n={v['n']}, median estimated quality {v['median_quality_est']:.0f}, flagged {v['flag_rate']:.3f}"
                          for s, v in d["real_published_images"].items()) + ".",
              "", "Deblocking (test, PSNR dB vs the image before JPEG):", ""]
    tab = {}
    for row in d["deblocking_test"]:
        tab.setdefault(row["method"], {})[row["severity"]] = row["psnr"]
    lines += ["| method | sev 1 (q30) | sev 2 (q15) | sev 3 (q5) |", "|---|---|---|---|"]
    for m, v in tab.items():
        lines.append(f"| {m} | " + " | ".join(f"{v.get(s, float('nan')):.2f}" for s in (1, 2, 3)) + " |")
    e = d["end_to_end_strict_white_bg"]
    lines += ["", "Full inspector on clean test references (strict_white_bg): "
              + "; ".join(f"{k}: n={v['n']}, QLT-JPEG {v['violation_qlt_jpeg']:.2f}, final {v['final_verdicts']}" for k, v in e.items())
              + f". D11 measurement time {d['runtime_ms_measure']:.0f} ms/image, timed inside 6 parallel workers next to "
                "the deblocking runs (an upper bound; the sequential per-stage cost is in `runtime.json`)."]
    return lines


RENDERERS = {"restoration.json": _render_restoration, "runtime.json": _render_runtime, "gap.json": _render_gap,
             "failure_gallery.json": _render_failures,"dataset_stats.json": _render_dataset_stats, "segmentation.json": _render_segmentation,
             "measure_validation.json": _render_measure_validation, "decision.json": _render_decision,
             "jpeg_check.json": _render_jpeg}


def build_snapshot(results_dir: Path, max_rows_per_file: int = 25) -> str:
    """Markdown summary of every results JSON, or 'not run yet' if there are none."""
    files = sorted(f for f in results_dir.glob("*.json")
                   if f.name not in ("segmenter_choice.json", "mask_confidence_calibration.json"))
    if not files:
        return "_No results yet — not run yet. This section is regenerated by `scripts/update_results_snapshot.py`._"
    parts = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        meta = data.get("meta", {}) if isinstance(data, dict) else {}
        when = meta.get("generated_utc", "unknown time")
        if f.name in RENDERERS:
            parts.append(f"**`results/{f.name}`** (generated {when})\n")
            parts += RENDERERS[f.name](data)
            parts.append("")
            continue
        rows = _flatten(data)
        parts.append(f"**`results/{f.name}`** (generated {when})\n")
        parts.append("| key | value |\n|---|---|")
        parts += [f"| {k} | {_fmt(v)} |" for k, v in rows[:max_rows_per_file]]
        if len(rows) > max_rows_per_file:
            parts.append(f"| … | {len(rows) - max_rows_per_file} more values in the file |")
        parts.append("")
    return "\n".join(parts).rstrip()


def update_guide(guide: Path, snapshot: str) -> None:
    """Replace the text between the snapshot markers in the guide."""
    text = guide.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"Snapshot markers not found in {guide}")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    guide.write_text(f"{head}{START}\n{snapshot}\n{END}{tail}", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--guide", type=Path, default=ROOT / "docs" / "GUIDE.md")
    args = ap.parse_args(argv)
    snap = build_snapshot(args.results)
    update_guide(args.guide, snap)
    print(f"Updated results snapshot in {args.guide}")
    readme = ROOT / "README.md"
    if args.guide == ROOT / "docs" / "GUIDE.md" and START in readme.read_text(encoding="utf-8"):
        update_guide(readme, snap)
        print(f"Updated results snapshot in {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
