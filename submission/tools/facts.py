"""Single source of numbers for the paper, report, slides and dashboard.

Reads every results/*.json and writes submission/build/facts.json: a flat {dotted.key: value} table.
Key rules: <file>.<path...>; decision method names are shortened to their code (B0, B1, M1, M1g, M1a, M2, M3);
every other key part is lower-cased with non-alphanumerics → "_" (e.g. "D02 gaussian" → "d02_gaussian",
"denoise → sharpen" → "denoise_sharpen", "(degraded, no fix)" → "degraded_no_fix").
Lists are indexed (…deblocking_test.0.psnr). Templates may only use numbers through these keys.

Usage: python submission/tools/facts.py [--grep TEXT]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "submission" / "build"
METHOD = re.compile(r"^(B0|B1|M1g|M1a|M1|M2|M3)\b")


def norm(part: str) -> str:
    m = METHOD.match(part)
    if m and len(part) > len(m.group(1)):
        return m.group(1)
    if re.fullmatch(r"(D\d\d|S\d(_\w+)?|[A-Z_]+)", part):  # defect / segmenter codes, verdict names: keep case
        return part
    return re.sub(r"[^0-9a-z]+", "_", part.lower()).strip("_")


def flatten(obj, prefix: str, out: dict) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{norm(str(k))}", out)
    elif isinstance(obj, list):
        out[f"{prefix}.n_items"] = len(obj)
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}.{i}", out)
    else:
        if prefix in out:
            raise KeyError(f"duplicate fact key after normalisation: {prefix}")
        out[prefix] = obj


def build() -> dict:
    facts: dict = {}
    for f in sorted((ROOT / "results").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        flatten(data, f.stem, facts)
    # a few derived facts (computed here, never typed elsewhere)
    d = facts
    facts["derived.synthetic_total"] = sum(d[f"dataset_stats.synthetic_images_per_split.{s}"] for s in ("train", "val", "test"))
    facts["derived.sources_total"] = sum(d[f"dataset_stats.sources_per_split.{s}"] for s in ("train", "val", "test"))
    facts["derived.fix_attempted"] = d["restoration.end_to_end.first_verdicts.AUTO_FIX"]
    facts["derived.fix_passed"] = d["restoration.end_to_end.final_verdicts.AUTO_FIXED"]
    facts["derived.psnr_gain_db"] = d["restoration.end_to_end.psnr_fixed_mean"] - d["restoration.end_to_end.psnr_degraded_mean"]
    facts["derived.c1_rules_f1_gain"] = d["decision.methods.B1.macro_f1"] - d["decision.methods.B0.macro_f1"]
    facts["derived.c1_gbm_f1_gain"] = d["decision.methods.M1a.macro_f1"] - d["decision.methods.M1g.macro_f1"]
    facts["derived.seg_gap_iou"] = d["gap.segmentation_iou_hybrid.synthetic_composites"] - d["gap.segmentation_iou_hybrid.real_finegrain"]
    facts["derived.seconds_per_image"] = d["runtime.ms_total_per_image.mean"] / 1000.0
    return facts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grep", default=None, help="print keys containing this text")
    args = ap.parse_args()
    facts = build()
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    if args.grep:
        for k, v in facts.items():
            if args.grep.lower() in k.lower():
                print(f"{k} = {v}".encode("ascii", "replace").decode())
    print(f"{len(facts)} facts -> {BUILD / 'facts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
