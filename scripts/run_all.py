"""Reproduce every result in the project from a fresh clone.

Each phase adds its step here. Phase 0: only the results snapshot exists.
Usage: python scripts/run_all.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Steps that accept --quick (doc updaters always read the full results)
QUICK_STEPS = ("build_dataset.py", "eval_segmentation.py", "select_segmenter.py", "extract_features.py",
               "eval_decision.py", "eval_restoration.py")

# (name, command, implemented?) — later phases flip their steps to True.
STEPS: list[tuple[str, list[str], bool]] = [
    ("data (Phase 1)", [sys.executable, "scripts/build_dataset.py"], True),
    ("dataset card counts", [sys.executable, "scripts/update_dataset_card.py"], True),
    ("segmentation eval (Phase 2)", [sys.executable, "scripts/eval_segmentation.py", "--workers", "6"], True),
    ("hybrid segmenter choice (Phase 2)", [sys.executable, "scripts/select_segmenter.py", "--workers", "6"], True),
    ("measurements (Phase 3)", [], False),
    ("decision eval (Phase 4)", [], False),
    ("restoration eval (Phase 5)", [], False),
    ("figures (Phase 7)", [], False),
    ("results snapshot", [sys.executable, "scripts/update_results_snapshot.py"], True),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="Small subset for a fast end-to-end check.")
    args = ap.parse_args(argv)
    for name, cmd, ready in STEPS:
        if not ready:
            print(f"[skip] {name}: not implemented yet")
            continue
        print(f"[run ] {name}")
        # Only steps that build data/results take --quick; doc updaters always read the full results
        quick = ["--quick"] if args.quick and any(c.endswith(QUICK_STEPS) for c in cmd) else []
        env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}  # scripts import helpers from each other
        subprocess.run(cmd + quick, cwd=ROOT, check=True, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
