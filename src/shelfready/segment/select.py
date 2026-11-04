"""The segmenter used by inspection: hybrid of S1 (classical) and S3 (U²-Net-p), τ chosen on val."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from shelfready.config import PROJECT_ROOT, load_config
from shelfready.segment.classical import segment_classical
from shelfready.segment.confidence import mask_confidence
from shelfready.segment.learned import segment_learned
from shelfready.segment.postprocess import iou


@lru_cache(maxsize=1)
def hybrid_settings() -> dict:
    """S1 config + τ from results/segmenter_choice.json (written by select_segmenter.py); config defaults otherwise."""
    seg = load_config()["segmentation"]
    path = PROJECT_ROOT / "results" / "segmenter_choice.json"
    if path.exists():
        choice = json.loads(path.read_text(encoding="utf-8"))
        return {"s1": choice["s1_config"], "s3": seg["s3"], "tau": choice["tau"]}
    return {"s1": seg["s1"], "s3": seg["s3"], "tau": 0.7}


def segment_for_inspection(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Hybrid mask + segmentation info (agreement, which method was used, confidence)."""
    s = hybrid_settings()
    m1 = segment_classical(rgb, s["s1"])
    m3 = segment_learned(rgb, s["s3"])
    agree = iou(m1, m3)
    use_s1 = agree >= s["tau"]
    mask = m1 if use_s1 else m3
    conf = mask_confidence(mask, [m3 if use_s1 else m1])
    return mask, {"seg_agreement": agree, "seg_used_s1": float(use_s1), "seg_confidence": conf["score"],
                  "seg_solidity": conf["solidity"], "seg_components": float(conf["n_components"]),
                  "seg_edge_contact": conf["edge_contact"]}
