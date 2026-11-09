"""Inspection: image → segmentation → product-aware measurements → deployed model → verdict + violations.

The deployed decision model, its threshold and the clean-catalogue reference values come from
data/models/inspector.joblib (written by scripts/eval_decision.py, chosen on validation).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from shelfready.colorspace import rgb_to_lab
from shelfready.config import PROJECT_ROOT, load_config
from shelfready.decide.verdict import CODES, NAMES, verdict
from shelfready.io import WorkingImage, make_working_copy
from shelfready.measure.border import measure_border
from shelfready.measure.jpeg import jpeg_severity, measure_jpeg
from shelfready.measure.pipeline import measure_all
from shelfready.segment.select import segment_for_inspection

# Per defect: rule id, the key measurement shown as evidence, its unit, evidence map, seller message
RULE_INFO = {
    "D01": ("QLT-BLUR", "sharp_lapvar_edge", "Laplacian variance (edge band)", "sharpness",
            "The product is out of focus. Re-shoot with the camera steady and focused on the product."),
    "D02": ("QLT-NOISE", "noise_sigma_bg", "noise σ (0–255) on background", "noise",
            "The photo is grainy. Use more light or a lower ISO setting."),
    "D03": ("QLT-EXPO", "exp_meanL_product", "mean L* of product", "clipping",
            "The product is too dark or too bright. Adjust exposure or lighting."),
    "D04": ("QLT-CONTRAST", "con_p5_95_product", "L* 5–95% spread of product", "clipping",
            "The product looks flat and washed out. Improve lighting contrast."),
    "D05": ("CLR-CAST", "cast_chroma_bg", "background chroma √(a*²+b*²)", "background",
            "The photo has a colour cast. Set the camera's white balance or use neutral light."),
    "D06": ("BG-01", "bg_white_frac_bg", "share of background pixels within ΔE 3 of white", "background",
            "The background is not pure white. Re-shoot on plain white or accept the auto-fixed version."),
    "D07": ("FRM-01", "frame_fill_product", "product longest side / image longest side", "framing",
            "The product is too small, off-centre or cut off. Fill most of the frame with the whole product."),
    "D08": ("RES-01", "res_longest", "longest side (px) of the upload", "framing",
            "The image resolution is too low. Upload a larger original photo."),
    "D09": ("CNT-TEXT", "text_stroke_bg", "stroke density on background", "text",
            "Text, logos or watermarks are not allowed on the main image. Upload a clean photo."),
    "D10": ("CNT-BORDER", "border_width_mean", "detected border width (px)", "border",
            "Remove the frame or border around the photo."),
    # D11 is a calibrated rule (results/jpeg_check.json), not part of the trained model
    "D11": ("QLT-JPEG", "jpeg_quality_est", "estimated JPEG quality (0–100)", "jpeg",
            "The photo is heavily JPEG-compressed. Upload the original or a higher-quality export."),
}
JPEG_UNITS = {"jpeg_quality_est": "estimated JPEG quality (0–100)", "jpeg_blockiness": "8×8 grid blockiness ratio (1 = none)"}
JPEG_CODE = "D11"


@dataclass
class Inspection:
    profile_name: str
    verdict: str
    violations: list[dict]
    scores: dict
    severities: dict
    flags: dict
    features: dict
    cutoff: bool
    mask: np.ndarray
    wi: WorkingImage
    artefacts: dict = field(repr=False, default_factory=dict)


@lru_cache(maxsize=1)
def jpeg_rule() -> dict | None:
    """D11 threshold, severity cut points and fix method, calibrated on val by scripts/eval_jpeg.py.
    None (check disabled) until that script has run. SHELFREADY_JPEG_RULE overrides the path (quick runs)."""
    import os
    path = Path(os.environ.get("SHELFREADY_JPEG_RULE", PROJECT_ROOT / "results" / "jpeg_check.json"))
    return json.loads(path.read_text(encoding="utf-8"))["deployed_rule"] if path.exists() else None


@lru_cache(maxsize=1)
def load_bundle(path: str | None = None) -> dict:
    import joblib
    return joblib.load(Path(path) if path else PROJECT_ROOT / "data" / "models" / "inspector.joblib")


def segment_with_border_guard(wi: WorkingImage) -> tuple[np.ndarray, dict, dict]:
    """If a coloured frame is detected, segment only the inside of it (a frame breaks the background estimate)."""
    rgb = wi.rgb
    b = measure_border(rgb, rgb_to_lab(rgb), wi.gray)
    w = int(round(b["border_width_mean"])) + 2 if b["border_sides"] >= 3 else 0
    if w and 2 * w < min(rgb.shape[:2]) - 32:
        inner, info = segment_for_inspection(np.ascontiguousarray(rgb[w:-w, w:-w]))
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[w:-w, w:-w] = inner
        return mask, info, b
    mask, info = segment_for_inspection(rgb)
    return mask, info, b


def model_scores(bundle: dict, feats: pd.DataFrame, rgb: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-defect scores and severities from the deployed model."""
    model = bundle["model"]
    if bundle["kind"] == "rules":
        return model.predict_scores(feats), model.predict_severity(feats)
    X = feats.reindex(columns=[c for c in bundle["columns"] if not c.startswith("pca_")])
    if bundle["feature_set"] == "fusion":
        from shelfready.decide.embeddings import embed_arrays
        p = bundle["pca"].transform(embed_arrays([rgb]))
        X = pd.concat([X, pd.DataFrame(p, index=X.index, columns=[f"pca_{i}" for i in range(p.shape[1])])], axis=1)
    X = X[bundle["columns"]]
    return model.predict_scores(X), model.predict_severity(X)


def inspect(rgb_original: np.ndarray, profile: dict, bundle: dict | None = None) -> Inspection:
    """Full inspection of one image under one profile."""
    import time
    cfg = load_config()
    bundle = bundle or load_bundle()
    t0 = time.perf_counter()
    wi = make_working_copy(rgb_original, cfg["preprocess"]["working_longest_side"])
    t1 = time.perf_counter()
    mask, seg_info, _ = segment_with_border_guard(wi)
    t2 = time.perf_counter()
    feats, art = measure_all(wi, mask)
    jf, jart = measure_jpeg(rgb_original, with_map=True)  # on the ORIGINAL: resizing smears the 8×8 grid
    feats.update(jf)
    art["jpeg_map"] = jart["jpeg_map"] if wi.scale == 1.0 else cv2.resize(
        jart["jpeg_map"], wi.rgb.shape[1::-1], interpolation=cv2.INTER_AREA)
    t3 = time.perf_counter()
    row = pd.DataFrame([{**seg_info, **feats}])
    scores, sev = model_scores(bundle, row, wi.rgb)
    t4 = time.perf_counter()
    art["timings_ms"] = {"preprocess": (t1 - t0) * 1e3, "segment": (t2 - t1) * 1e3,
                         "measure": (t3 - t2) * 1e3, "decide": (t4 - t3) * 1e3}
    t = bundle["threshold"]
    flags = {c: bool(scores.at[0, c] >= t) for c in CODES}
    sevs = {c: int(sev.at[0, c]) if flags[c] else 0 for c in CODES}
    rule = jpeg_rule()
    sevs[JPEG_CODE] = jpeg_severity(feats, rule)
    flags[JPEG_CODE] = sevs[JPEG_CODE] > 0
    cutoff = bool(feats["frame_edge_product"] > bundle["cutoff_edge"])
    v = verdict(sevs, profile, cutoff)
    checks = profile["checks"]
    violations = []
    scores_out = {c: float(scores.at[0, c]) for c in CODES}
    scores_out[JPEG_CODE] = float(feats[rule["feature"]]) if rule else float("nan")
    for c in CODES + [JPEG_CODE]:
        if not (c in checks and flags[c] and checks[c]["enforce"] and sevs[c] >= checks[c]["min_sev"]):
            continue
        rule_id, key, unit, ev, msg = RULE_INFO[c]
        if c == JPEG_CODE:
            key, unit = rule["feature"], JPEG_UNITS[rule["feature"]]
            lo, hi = rule["clean_range_1_99pct"]
            score, thr = scores_out[c], rule["threshold"]
        else:
            lo, _, hi = bundle["clean_quantiles"].get(key, [np.nan] * 3)
            score, thr = scores_out[c], t
        fixable = sevs[c] <= checks[c]["fix_max_sev"] and not (c == "D07" and cutoff)
        if c == "D06" and seg_info["seg_confidence"] < cfg["fix"]["min_mask_confidence"]:
            fixable = False
        violations.append({
            "rule_id": rule_id, "defect": NAMES[c], "code": c, "severity": sevs[c],
            "measured": float(feats.get(key, np.nan)), "unit": unit,
            "clean_reference_range_1_99pct": [float(lo), float(hi)],
            "model_score": float(score), "threshold": float(thr),
            "evidence": ev, "fixable": bool(fixable), "seller_message": msg})
    if any(not x["fixable"] for x in violations):
        v = "REJECT"
    return Inspection(profile.get("name", ""), v, violations, scores_out,
                      sevs, flags, {**seg_info, **feats}, cutoff, mask, wi, art)
