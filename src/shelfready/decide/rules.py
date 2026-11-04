"""B0 / B1: one hand-chosen measure per defect + a threshold learned from CLEAN training images.

Each rule turns its measure into an "unusualness" score: the share of clean training images that
score lower (empirical CDF). 0.99 means "more extreme than 99% of clean photos". One operating
threshold t on this common scale then trades defect recall against false rejects for all rules.
B0 uses whole-image (global) measures; B1 the product-aware ones — the only difference (C1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from shelfready.decide.verdict import CODES

# defect → (feature, direction). 'high': defect raises the measure; 'low': lowers it; 'two': either way.
RULES_B0 = {
    "D01": ("sharp_lapvar_global", "low"), "D02": ("noise_sigma_global", "high"),
    "D03": ("exp_meanL_global", "two"), "D04": ("con_rms_global", "low"),
    "D05": ("cast_chroma_global", "high"), "D06": ("bg_white_frac_global", "low"),
    "D07": ("frame_fill_global", "low"), "D08": ("res_longest", "low"),
    "D09": ("text_area_global", "high"), "D10": ("border_width_mean", "high"),
}
RULES_B1 = {
    "D01": ("sharp_lapvar_edge", "low"), "D02": ("noise_sigma_bg", "high"),
    "D03": ("exp_meanL_product", "two"), "D04": ("con_rms_product", "low"),
    "D05": ("cast_chroma_bg", "high"), "D06": ("bg_white_frac_bg", "low"),
    "D07": ("frame_fill_product", "low"), "D08": ("res_longest", "low"),
    "D09": ("text_area_bg", "high"), "D10": ("border_width_mean", "high"),
}


class RuleSet:
    """Fit on training data; `predict_scores` gives per-defect scores in [0, 1]; `predict_severity` 1..3."""

    def __init__(self, spec: dict[str, tuple[str, str]]):
        self.spec = spec
        self.clean_ref: dict[str, np.ndarray] = {}
        self.median: dict[str, float] = {}
        self.sev_cuts: dict[str, np.ndarray] = {}

    def _raw(self, df: pd.DataFrame, code: str) -> np.ndarray:
        """Oriented measure: larger = more defective."""
        feat, direction = self.spec[code]
        x = df[feat].to_numpy(float)
        if direction == "low":
            return -x
        if direction == "two":
            return np.abs(x - self.median[code])
        return x

    def fit(self, train: pd.DataFrame) -> "RuleSet":
        clean = train[train["n_defects"] == 0]
        for code, (feat, direction) in self.spec.items():
            if direction == "two":
                self.median[code] = float(clean[feat].median())
            self.clean_ref[code] = np.sort(self._raw(clean, code))
            # Severity cut-points: midpoints between the median raw score of each severity (single-defect images)
            single = train[(train["n_defects"] == 1) & (train[code] > 0)]
            meds = [np.median(self._raw(single[single[code] == s], code)) for s in (1, 2, 3)
                    if (single[code] == s).any()]
            self.sev_cuts[code] = np.array([(a + b) / 2 for a, b in zip(meds, meds[1:])])
        return self

    def predict_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for code in CODES:
            ref = self.clean_ref[code]
            # Empirical CDF of the clean distribution: share of clean images with a lower score
            out[code] = np.searchsorted(ref, self._raw(df, code), side="left") / len(ref)
        return pd.DataFrame(out, index=df.index)

    def predict_severity(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: 1 + np.searchsorted(self.sev_cuts[c], self._raw(df, c)) for c in CODES},
                            index=df.index).clip(1, 3)
