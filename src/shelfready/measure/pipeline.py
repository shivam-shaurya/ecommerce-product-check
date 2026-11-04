"""Run every measurement on one image + mask → a flat feature dict (global and product-aware)."""

from __future__ import annotations

import numpy as np

from shelfready.colorspace import rgb_to_lab
from shelfready.io import WorkingImage
from shelfready.measure.background import measure_background
from shelfready.measure.border import measure_border
from shelfready.measure.color import measure_color
from shelfready.measure.exposure import measure_exposure
from shelfready.measure.framing import measure_framing
from shelfready.measure.noise import measure_noise
from shelfready.measure.regions import make_regions
from shelfready.measure.resolution import measure_resolution
from shelfready.measure.sharpness import measure_sharpness
from shelfready.measure.text import measure_text


def measure_all(wi: WorkingImage, mask: np.ndarray) -> tuple[dict, dict]:
    """All checks of PROJECT_BRIEF §8.3. Returns (features, artefacts for evidence maps)."""
    rgb, gray = wi.rgb, wi.gray
    lab = rgb_to_lab(rgb)
    # ΔE76 from pure white, reused by background and framing checks
    de_white = np.sqrt((lab[..., 0] - 100.0) ** 2 + lab[..., 1] ** 2 + lab[..., 2] ** 2)
    reg = make_regions(mask)
    f: dict = {}
    f.update(measure_sharpness(gray, reg))
    f.update(measure_noise(gray, reg))
    f.update(measure_exposure(lab, rgb, reg))
    f.update(measure_color(lab, reg))
    f.update(measure_background(de_white, lab, reg))
    f.update(measure_framing(mask, de_white))
    f.update(measure_resolution(wi.original.shape, gray, reg))
    text_f, boxes = measure_text(gray, reg)
    f.update(text_f)
    f.update(measure_border(rgb, lab, gray))
    return f, {"lab": lab, "de_white": de_white, "regions": reg, "text_boxes": boxes}


# Which features are the BASELINE (global) and which the IMPROVED (product-aware) set — used by C1.
GLOBAL_PREFIX_EXCEPTIONS = ("res_", "border_")  # same in both sets: they are not region-dependent


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    """Split feature names into 'global' and 'product_aware' sets for the baseline-vs-improved comparison."""
    shared = [c for c in columns if c.startswith(GLOBAL_PREFIX_EXCEPTIONS)]
    glob = [c for c in columns if c.endswith("_global") and c not in shared]
    aware = [c for c in columns if not c.endswith("_global") and c not in shared and c.split("_")[0] in
             ("sharp", "noise", "exp", "con", "cast", "bg", "frame", "text")]
    return {"global": glob + shared, "product_aware": aware + shared}
