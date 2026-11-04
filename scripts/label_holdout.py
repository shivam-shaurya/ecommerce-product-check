"""Hand-label the real-world holdout, one image at a time.

Shows each unlabelled image in data/manifests/real_holdout.csv and asks for its defects.
Type defect codes with severities separated by spaces, e.g.  `D06:3 D07:1`
  - press Enter alone  → image is CLEAN (compliant)
  - `cut`  can be added → product is cut off at the edge (with D07)
  - `s`  → skip,  `q` → save and quit
Progress is saved after every image, so you can stop and resume any time.

Codes: D01 BLUR, D02 NOISE, D03 EXPOSURE, D04 LOW_CONTRAST, D05 COLOR_CAST, D06 NON_WHITE_BG,
       D07 FRAMING, D08 LOW_RES, D09 TEXT_WATERMARK, D10 BORDER.  Severity 1 mild / 2 moderate / 3 severe.

Usage: python scripts/label_holdout.py [--labeller NAME]
"""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from shelfready.io import read_image

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "manifests" / "real_holdout.csv"
CODES = [f"D{i:02d}" for i in range(1, 11)]


def parse(answer: str) -> dict | None:
    """'D06:3 D07:1 cut' → {'D06': 3, 'D07': 1, 'cutoff': True}; None if the input is invalid."""
    out: dict = {"cutoff": False}
    for tok in answer.split():
        if tok.lower() == "cut":
            out["cutoff"] = True
            continue
        m = re.fullmatch(r"(D\d\d):([123])", tok.upper())
        if not m or m.group(1) not in CODES:
            return None
        out[m.group(1)] = int(m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Label the real-world holdout.")
    ap.add_argument("--labeller", default="student")
    args = ap.parse_args()
    df = pd.read_csv(CSV, dtype={"labelled": "boolean"}, keep_default_na=False)
    plt.ion()
    for i, r in df.iterrows():
        if str(r["labelled"]).lower() == "true":
            continue
        plt.clf()
        plt.imshow(read_image(ROOT / r["image_path"]))
        plt.title(f"{r['image_id']}  ({i + 1}/{len(df)})")
        plt.axis("off")
        plt.pause(0.1)
        while True:
            ans = input(f"[{r['image_id']}] defects (Enter = clean, s = skip, q = quit): ").strip()
            if ans.lower() in ("q", "s"):
                break
            lab = parse(ans)
            if lab is not None:
                break
            print("  could not read that; example: D06:3 D07:1")
        if ans.lower() == "q":
            break
        if ans.lower() == "s":
            continue
        for c in CODES:
            df.at[i, c] = lab.get(c, 0)
        df.at[i, "cutoff"] = lab["cutoff"]
        df.at[i, "labelled"] = True
        df.at[i, "labeller"] = args.labeller
        df.at[i, "labelled_date"] = date.today().isoformat()
        df.to_csv(CSV, index=False)
    n = (df["labelled"].astype(str).str.lower() == "true").sum()
    print(f"{n}/{len(df)} images labelled → {CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
