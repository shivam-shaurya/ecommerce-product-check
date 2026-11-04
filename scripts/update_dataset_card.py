"""Write the counts tables in docs/DATASET.md from results/dataset_stats.json (never by hand).

Usage: python scripts/update_dataset_card.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- DATASET_COUNTS_START -->", "<!-- DATASET_COUNTS_END -->"


def counts_markdown(s: dict) -> str:
    """Markdown tables for curation, splits and defect × severity × split."""
    cur = s["curation"]
    lines = [f"_Generated from `results/dataset_stats.json` ({s['meta']['generated_utc']})._", "",
             "**Curation**", "", "| outcome | images |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in cur["outcome_counts"].items()]
    lines += ["", f"Candidates checked: {cur['candidates_checked']} · kept: {cur['kept']} · "
                  f"product types kept: {cur['kept_product_types']} · "
                  f"light products kept (mean L* > 75): {cur['kept_light_products_meanL_gt_75']}", "",
              "**Splits** (group split by source)", "", "| | train | val | test |", "|---|---|---|---|"]
    for key, label in [("sources_per_split", "clean sources"), ("synthetic_images_per_split", "synthetic images"),
                       ("clean_variants_per_split", "of which clean (no defect)")]:
        v = s[key]
        lines.append(f"| {label} | {v['train']} | {v['val']} | {v['test']} |")
    lines += ["", "**Defect × severity × split** (an image with two defects counts once for each)", "",
              "| defect | train s1/s2/s3 | val s1/s2/s3 | test s1/s2/s3 |", "|---|---|---|---|"]
    for d, per in s["per_defect_severity_split"].items():
        cells = ["/".join(str(per[sp][f"sev{k}"]) for k in (1, 2, 3)) for sp in ("train", "val", "test")]
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    nd = s["n_defects_distribution"]
    lines += ["", f"Defects per image: " + ", ".join(f"{k} → {v}" for k, v in nd.items())
              + f" · cut-off framing variants: {s['cutoff_variants']}"]
    if s.get("finegrain"):
        lines.append(f"finegrain: {s['finegrain']['unique_images']} images, {s['finegrain']['masks']} masks.")
    return "\n".join(lines)


def main() -> int:
    stats = json.loads((ROOT / "results" / "dataset_stats.json").read_text(encoding="utf-8"))
    card = ROOT / "docs" / "DATASET.md"
    text = card.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    card.write_text(f"{head}{START}\n{counts_markdown(stats)}\n{END}{tail}", encoding="utf-8")
    print(f"Updated counts in {card}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
