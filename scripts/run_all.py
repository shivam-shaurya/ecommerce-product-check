"""Reproduce every result in the project from a fresh clone.

Full run (≈ 1.5–2 h on a laptop CPU, ~1.3 GB download): python scripts/run_all.py
Quick run (≈ 15–25 min, ~0.45 GB download): python scripts/run_all.py --quick
  --quick builds a 30-source subset and writes to results/quick/ and reports/figures/quick/,
  so the committed full results are never overwritten. Full-only steps are skipped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# (name, command, runs in --quick?, passes --quick?)
STEPS: list[tuple[str, list[str], bool, bool]] = [
    ("Phase 1  dataset (download, curate, GT masks, synthesise, split)", [PY, "scripts/build_dataset.py"], True, True),
    ("Phase 1  dataset card counts", [PY, "scripts/update_dataset_card.py"], False, False),
    ("Phase 2  segmentation eval (C2)", [PY, "scripts/eval_segmentation.py", "--workers", "6"], True, True),
    ("Phase 2  hybrid segmenter (τ on val)", [PY, "scripts/select_segmenter.py", "--workers", "6"], True, True),
    ("Phase 3  features + measurement validation", [PY, "scripts/extract_features.py", "--workers", "6"], True, True),
    ("Phase 4  decision layer (C1, C3)", [PY, "scripts/eval_decision.py"], True, True),
    ("Phase 5  mask-confidence calibration", [PY, "scripts/calibrate_mask_confidence.py", "--workers", "6"], False, False),
    ("Phase 5  restoration (C4, C6, loop)", [PY, "scripts/eval_restoration.py", "--workers", "6"], True, True),
    ("COULD    D11 JPEG artefacts (detectors, deblocking)", [PY, "scripts/eval_jpeg.py", "--workers", "6"], True, True),
    ("Phase 6  demo samples", [PY, "scripts/make_samples.py"], False, False),
    ("Phase 7  runtime benchmark", [PY, "scripts/benchmark_runtime.py"], True, True),
    ("Phase 7  severity curves, failure gallery, gap", [PY, "scripts/make_figures.py"], False, False),
    ("results snapshot → docs/GUIDE.md + README.md", [PY, "scripts/update_results_snapshot.py"], True, False),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="Small subset for a fast end-to-end check.")
    args = ap.parse_args(argv)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}  # scripts import helpers from each other
    t_all = time.perf_counter()
    for name, cmd, in_quick, takes_quick in STEPS:
        if args.quick and not in_quick:
            print(f"[skip] {name} (full run only)")
            continue
        print(f"[run ] {name}", flush=True)
        t = time.perf_counter()
        subprocess.run(cmd + (["--quick"] if args.quick and takes_quick else []), cwd=ROOT, check=True, env=env)
        print(f"       done in {time.perf_counter() - t:.0f}s", flush=True)
    print(f"all steps finished in {(time.perf_counter() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
