"""Phase 7: runtime per stage, peak memory and images/minute for a 100-image batch on CPU (sequential).

Runs inspect → fix → re-verify on 100 seeded synthetic test images in ONE process (no parallelism),
recording per-stage times and the process's peak resident memory (psutil, sampled after each image).
Writes results/runtime.json.  Usage: python scripts/benchmark_runtime.py [--n 100]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import psutil
from tqdm import tqdm

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import manifest
from shelfready.config import load_config, load_profile, set_seed
from shelfready.fix.pipeline import inspect_fix_verify
from shelfready.io import read_image
from shelfready.versions import run_metadata


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    n = 10 if args.quick else args.n
    cfg = load_config()
    set_seed(cfg["seed"])
    man = pd.read_csv(manifest("synthetic", args.quick))
    test = man[man["split"] == "test"]
    n = min(n, len(test))
    rows = test.sample(n, random_state=cfg["seed"])
    prof = load_profile("strict_white_bg")
    proc = psutil.Process(os.getpid())
    inspect_fix_verify(read_image(ROOT / rows.iloc[0]["image_path"]), prof)  # warm-up: loads models once
    rss0 = proc.memory_info().rss
    peak, recs = rss0, []
    t_batch = time.perf_counter()
    for r in tqdm(rows.itertuples(), total=n, desc="benchmark"):
        img = read_image(ROOT / r.image_path)
        t = time.perf_counter()
        o = inspect_fix_verify(img, prof)
        total = (time.perf_counter() - t) * 1e3
        rec = {**{f"first_{k}": v for k, v in o["first"].artefacts["timings_ms"].items()}, "total": total,
               "fixed": o["second"] is not None}
        if o["second"] is not None:
            rec["fix_and_reinspect"] = total - sum(o["first"].artefacts["timings_ms"].values())
        recs.append(rec)
        peak = max(peak, proc.memory_info().rss)
    wall = time.perf_counter() - t_batch
    df = pd.DataFrame(recs)
    out = {"meta": run_metadata(cfg["seed"]),
           "setup": {"n_images": n, "profile": "strict_white_bg", "sequential_single_process": True,
                     "cpu": platform.processor(), "logical_cores": os.cpu_count(),
                     "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)},
           "ms_per_stage_mean": {c.replace("first_", ""): float(df[c].mean()) for c in df.columns if c.startswith("first_")},
           "ms_fix_and_reinspect_mean_when_fixed": float(df["fix_and_reinspect"].mean()) if "fix_and_reinspect" in df else None,
           "share_images_fixed": float(df["fixed"].mean()),
           "ms_total_per_image": {"mean": float(df["total"].mean()), "median": float(df["total"].median()),
                                  "p95": float(np.percentile(df["total"], 95))},
           "images_per_minute": float(n / wall * 60),
           "peak_rss_mb": float(peak / 2**20), "rss_after_model_load_mb": float(rss0 / 2**20)}
    res = ROOT / "results" / ("quick" if args.quick else "")
    res.mkdir(parents=True, exist_ok=True)
    (res / "runtime.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("ms_per_stage_mean", "ms_total_per_image", "images_per_minute", "peak_rss_mb")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
