"""Phase 1: build the whole dataset (download → curate → GT masks → synthesise → split → stats → figures).

Every step is cached on disk, so re-running is cheap and only redoes missing work.
Usage: python scripts/build_dataset.py [--quick]
  --quick  uses only the first ~120 ABO candidates and `dataset.quick_sources` clean sources;
           outputs go to data/manifests/*_quick.csv and results/quick/ (full results untouched).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import load_config, set_seed
from shelfready.data.curate import contact_sheet, curate
from shelfready.data.fetch_abo import fetch_abo
from shelfready.data.fetch_finegrain import fetch_finegrain
from shelfready.data.split import assign_splits
from shelfready.data.stats import dataset_stats, defect_examples_figure
from shelfready.data.synth_defects import generate_all
from shelfready.io import read_image
from shelfready.versions import run_metadata

HOLDOUT_COLS = (["image_id", "image_path", "source", "border_white_hint"] + [f"D{i:02d}" for i in range(1, 11)]
                + ["cutoff", "labelled", "labeller", "labelled_date", "notes"])


def write_holdout(fg: pd.DataFrame, man: Path) -> None:
    """Template + holdout manifest (never overwrites labels that already exist)."""
    pd.DataFrame(columns=HOLDOUT_COLS).to_csv(man / "real_holdout_template.csv", index=False)
    path = man / "real_holdout.csv"
    old = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=HOLDOUT_COLS)
    imgs = fg.drop_duplicates("image_id")
    new = imgs[~imgs["image_id"].isin(old["image_id"])]
    add = pd.DataFrame({"image_id": new["image_id"], "image_path": new["image_path"], "source": "finegrain",
                        "border_white_hint": new["border_white_fraction"].round(3), "labelled": False})
    out = pd.concat([old, add], ignore_index=True)[HOLDOUT_COLS]
    out.to_csv(path, index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    tag = "_quick" if args.quick else ""
    man = ROOT / cfg["paths"]["manifests"]
    res = ROOT / cfg["paths"]["results"] / ("quick" if args.quick else "")
    fig = ROOT / cfg["paths"]["figures"] / ("quick" if args.quick else "")
    dcfg = cfg["defects"]
    ctx = {"profile_min_longest_side": cfg["profile"]["resolution"]["min_longest_side"]}

    print("[1/6] download (cached)")
    fg = fetch_finegrain(ROOT, cfg["sources"]["finegrain"]["parquet_url"], man / "finegrain.csv")
    abo_cfg = dict(cfg["sources"]["abo"])
    target = cfg["dataset"]["target_clean_images"]
    if args.quick:  # quick: only the first 120 candidates are downloaded (same seeded sample, so cache is shared)
        abo_cfg["n_candidates_download"] = 120
        target = cfg["dataset"]["quick_sources"]
    cand = fetch_abo(ROOT / "data" / "raw", abo_cfg, seed,
                     man / ("abo_candidates_quick.csv" if args.quick else "abo_candidates.csv"))
    if args.quick:
        cand = cand.head(120)

    print("[2/6] curate + GT masks + clean references")
    curated = curate(cand, ROOT, cfg, target, seed)
    curated.to_csv(man / f"curation{tag}.csv", index=False)
    clean = curated[curated["kept"]].copy()

    print("[3/6] group split by source")
    split = assign_splits(clean["source_id"].tolist(), cfg["split"], seed)
    clean["split"] = clean["source_id"].map(split)
    clean.to_csv(man / f"clean{tag}.csv", index=False)

    print("[4/6] synthesise defects")
    synth = generate_all(clean, ROOT, dcfg, cfg["dataset"]["variants_per_source"], seed, ctx)
    synth["split"] = synth["source_id"].map(split)
    synth.to_csv(man / f"synthetic{tag}.csv", index=False)
    write_holdout(fg, man)

    print("[5/6] stats")
    stats = dataset_stats(curated, clean, synth, fg, dcfg["active"])
    res.mkdir(parents=True, exist_ok=True)
    (res / "dataset_stats.json").write_text(json.dumps({"meta": run_metadata(seed), **stats}, indent=2),
                                            encoding="utf-8")

    print("[6/6] figures")
    # Example source: a mid-lightness product so every defect is visible
    ex = clean.iloc[(clean["product_mean_L"] - 55).abs().argsort().iloc[0]]
    defect_examples_figure(read_image(ROOT / ex["clean_path"]),
                           cv2.imread(str(ROOT / ex["mask_path"]), cv2.IMREAD_GRAYSCALE),
                           dcfg, ctx, fig / "defect_examples.png", seed)
    kept_s = clean.sample(min(40, len(clean)), random_state=seed)
    contact_sheet([ROOT / p for p in kept_s["raw_path"]], kept_s["product_type"].tolist(),
                  fig / "curation_kept.png")
    rej = curated[~curated["kept"] & (curated["reject_reason"] != "over_target")]
    rej_s = rej.sample(min(40, len(rej)), random_state=seed)
    contact_sheet([ROOT / p for p in rej_s["raw_path"]], rej_s["reject_reason"].tolist(),
                  fig / "curation_rejected.png")
    contact_sheet([ROOT / p for p in kept_s["clean_path"]], kept_s["source_id"].str[4:].tolist(),
                  fig / "gt_mask_spotcheck.png", masks=[ROOT / p for p in kept_s["mask_path"]])
    print(json.dumps({k: stats[k] for k in ("curation", "sources_per_split", "synthetic_images_per_split")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
