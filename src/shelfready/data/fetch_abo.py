"""Download a category-balanced sample of Amazon Berkeley Objects (ABO) main images.

ABO is licensed CC BY 4.0 (https://amazon-berkeley-objects.s3.amazonaws.com/index.html).
Single images are fetched from the public S3 bucket, so the 110 GB archive is never needed.
"""

from __future__ import annotations

import gzip
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

USER_AGENT = "shelfready-course-project/0.1"


def _download(url: str, dest: Path, timeout: int = 60) -> bool:
    """Fetch `url` to `dest` unless it already exists (cache). Returns True on success."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except Exception as e:  # network errors are recorded, not fatal
        print(f"  download failed: {url} ({e})")
        return False


def load_abo_metadata(raw_dir: Path, cfg: dict) -> pd.DataFrame:
    """Main image of every listing, joined with image size. Downloads metadata (~12 MB) if missing."""
    base = cfg["base_url"]
    meta = raw_dir / "metadata"
    _download(f"{base}/images/metadata/images.csv.gz", meta / "images.csv.gz")
    rows = []
    for name in cfg["listings_files"]:
        _download(f"{base}/listings/metadata/{name}", meta / name)
        with gzip.open(meta / name, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if "main_image_id" not in d:
                    continue
                names = [n["value"] for n in d.get("item_name", []) if n.get("language_tag", "").startswith("en")]
                rows.append({
                    "item_id": d["item_id"],
                    "image_id": d["main_image_id"],
                    "product_type": d.get("product_type", [{}])[0].get("value", "UNKNOWN"),
                    "item_name": names[0] if names else "",
                })
    listings = pd.DataFrame(rows).drop_duplicates("image_id")
    images = pd.read_csv(meta / "images.csv.gz")
    df = listings.merge(images, on="image_id")
    df["longest"] = df[["height", "width"]].max(axis=1)
    return df


def sample_candidates(df: pd.DataFrame, n: int, max_per_type: int, min_longest: int, seed: int) -> pd.DataFrame:
    """Seeded, category-balanced sample: round-robin over product types, at most `max_per_type` each."""
    rng = np.random.default_rng(seed)
    df = df[df["longest"] >= min_longest]
    per_type = {
        t: g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).head(max_per_type)
        for t, g in df.groupby("product_type")
    }
    picked, depth = [], 0
    while len(picked) < n and depth < max_per_type:
        for t in sorted(per_type):
            g = per_type[t]
            if depth < len(g):
                picked.append(g.iloc[depth])
                if len(picked) >= n:
                    break
        depth += 1
    return pd.DataFrame(picked).reset_index(drop=True)


def fetch_abo(raw_root: Path, cfg: dict, seed: int, manifest_path: Path) -> pd.DataFrame:
    """Sample candidates, download them (cached) and write the candidates manifest."""
    raw_dir = raw_root / "abo"
    df = load_abo_metadata(raw_dir, cfg)
    cand = sample_candidates(df, cfg["n_candidates"], cfg["max_per_product_type"], cfg["min_longest_side"], seed)
    if cfg.get("n_candidates_download"):  # --quick: same seeded sample, only its first rows are fetched
        cand = cand.head(cfg["n_candidates_download"])
    cand["url"] = cfg["base_url"] + "/images/original/" + cand["path"]
    cand["local_path"] = [str(Path("data/raw/abo/images") / f"{i}.jpg") for i in cand["image_id"]]
    root = raw_root.parents[1]
    with ThreadPoolExecutor(cfg["download_workers"]) as ex:
        ok = list(tqdm(ex.map(lambda r: _download(r[0], root / r[1]), zip(cand["url"], cand["local_path"])),
                       total=len(cand), desc="ABO images"))
    cand["downloaded"] = ok
    cand["licence"] = "CC BY 4.0"
    cand["accessed"] = date.today().isoformat()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(manifest_path, index=False)
    return cand
