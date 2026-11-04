"""Decision-layer tests: verdict policy, rule thresholds from clean data, calibration."""

import numpy as np
import pandas as pd
import pytest

from shelfready.config import load_profile
from shelfready.decide.calibrate import choose_threshold, decision_metrics, operating_curve
from shelfready.decide.rules import RuleSet
from shelfready.decide.verdict import CODES, verdict

STRICT, FASHION, LIFESTYLE = (load_profile(n) for n in ("strict_white_bg", "fashion_catalog", "secondary_lifestyle"))


def sev(**kw):
    return {c: kw.get(c, 0) for c in CODES}


# ---------------------------------------------------------------- verdict policy
def test_clean_image_passes():
    assert verdict(sev(), STRICT) == "PASS"


def test_fixable_defect_is_auto_fix():
    assert verdict(sev(D06=3, D05=2), STRICT) == "AUTO_FIX"


def test_text_is_always_rejected():
    for p in (STRICT, FASHION, LIFESTYLE):
        assert verdict(sev(D09=1), p) == "REJECT"


def test_severe_blur_rejected_mild_blur_fixed():
    assert verdict(sev(D01=1), STRICT) == "AUTO_FIX"
    assert verdict(sev(D01=2), STRICT) == "REJECT"


def test_cutoff_framing_rejected():
    assert verdict(sev(D07=1), STRICT, cutoff=True) == "REJECT"
    assert verdict(sev(D07=1), STRICT, cutoff=False) == "AUTO_FIX"


def test_same_image_different_profiles():
    s = sev(D06=1)  # faint off-white background
    assert verdict(s, STRICT) == "AUTO_FIX"
    assert verdict(s, FASHION) == "PASS"      # mild off-white allowed in the catalogue profile
    assert verdict(sev(D06=3, D07=2), LIFESTYLE) == "PASS"  # background/framing not checked


# ---------------------------------------------------------------- rules
def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        s = int(rng.integers(0, 4)) if i % 2 else 0
        rows.append({"n_defects": int(s > 0), "D01": s, **{c: 0 for c in CODES if c != "D01"},
                     # sharpness falls with severity; other features are noise
                     "f_sharp": 100 - 25 * s + rng.normal(0, 5), **{f"f_{c}": rng.normal() for c in CODES[1:]}})
    return pd.DataFrame(rows)


def _spec():
    return {"D01": ("f_sharp", "low"), **{c: (f"f_{c}", "high") for c in CODES[1:]}}


def test_rule_scores_are_clean_quantiles():
    df = _toy()
    rs = RuleSet(_spec()).fit(df)
    sc = rs.predict_scores(df)
    clean = df["n_defects"] == 0
    assert sc.loc[clean, "D01"].between(0, 1).all()
    assert sc.loc[df["D01"] == 3, "D01"].mean() > 0.99  # severe blur is more extreme than ~all clean images


def test_rule_severity_ordering():
    df = _toy()
    rs = RuleSet(_spec()).fit(df)
    s = rs.predict_severity(df)["D01"]
    assert s[df["D01"] == 3].mean() > s[df["D01"] == 1].mean()


# ---------------------------------------------------------------- calibration
def test_metrics_known_values():
    truth = pd.DataFrame({c: [True, False, False, False] if c == "D01" else [False] * 4 for c in CODES})
    pred = truth.copy()
    pred.loc[2, "D02"] = True  # one false alarm on a clean image
    m = decision_metrics(pred, truth, clean=np.array([False, True, True, True]))
    assert m["defect_recall"] == 1.0 and m["false_reject_rate"] == pytest.approx(1 / 3)
    assert m["per_defect"]["D01"]["f1"] == 1.0 and m["per_defect"]["D02"]["f1"] == 0.0


def test_threshold_respects_false_reject_budget():
    df = _toy()
    rs = RuleSet(_spec()).fit(df)
    sc = rs.predict_scores(df)
    clean = (df["n_defects"] == 0).to_numpy()
    curve = operating_curve(sc, df[CODES] > 0, clean)
    t = choose_threshold(curve, 0.05)
    assert curve.loc[curve["t"] == t, "false_reject_rate"].iloc[0] <= 0.05
