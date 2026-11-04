"""Group split by clean source ID: all variants of one product stay in one split (no leakage)."""

from __future__ import annotations

import numpy as np


def assign_splits(source_ids: list[str], ratios: dict[str, float], seed: int) -> dict[str, str]:
    """Map each source ID to 'train' / 'val' / 'test' with the given ratios (seeded, order-independent)."""
    ids = sorted(set(source_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(ratios["train"] * n))
    n_val = int(round(ratios["val"] * n))
    out = {}
    for i, sid in enumerate(ids):
        out[sid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return out
