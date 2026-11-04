"""Operating-point calibration and decision metrics.

Definitions (used everywhere in the project):
  macro-F1        mean over the 10 defects of the per-defect F1 (defect present vs absent)
  defect recall   share of defective images that get at least one flag (not PASS-ed silently)
  false reject    share of CLEAN images that get at least one flag (seller friction)
Calibration: one threshold t on the per-defect scores, chosen on VALIDATION to maximise macro-F1
subject to false-reject rate ≤ budget. The whole (recall, false reject) curve is kept for plots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from shelfready.decide.verdict import CODES


def flags(scores: pd.DataFrame, t: float) -> pd.DataFrame:
    return scores >= t


def decision_metrics(pred: pd.DataFrame, truth: pd.DataFrame, clean: np.ndarray) -> dict:
    """Macro-F1, per-defect P/R/F1, defect recall and false-reject rate for boolean predictions."""
    per = {}
    for c in CODES:
        y, p = truth[c].to_numpy(bool), pred[c].to_numpy(bool)
        per[c] = {"precision": float(precision_score(y, p, zero_division=0)),
                  "recall": float(recall_score(y, p, zero_division=0)),
                  "f1": float(f1_score(y, p, zero_division=0)), "support": int(y.sum())}
    any_flag = pred.any(axis=1).to_numpy()
    defective = ~clean
    return {"macro_f1": float(np.mean([v["f1"] for v in per.values()])),
            "defect_recall": float(any_flag[defective].mean()) if defective.any() else float("nan"),
            "false_reject_rate": float(any_flag[clean].mean()) if clean.any() else float("nan"),
            "per_defect": per}


def operating_curve(scores: pd.DataFrame, truth: pd.DataFrame, clean: np.ndarray,
                    grid: np.ndarray | None = None) -> pd.DataFrame:
    """Metrics for every threshold on the grid."""
    if grid is None:
        grid = np.unique(np.concatenate([np.linspace(0, 1, 201), 1 - np.logspace(-4, -1, 40)]))
    rows = []
    for t in grid:
        m = decision_metrics(flags(scores, t), truth, clean)
        rows.append({"t": float(t), "macro_f1": m["macro_f1"], "defect_recall": m["defect_recall"],
                     "false_reject_rate": m["false_reject_rate"]})
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame, frr_budget: float) -> float:
    """Highest macro-F1 with false-reject ≤ budget (ties → lower FRR); if none qualifies, the lowest FRR."""
    ok = curve[curve["false_reject_rate"] <= frr_budget]
    if ok.empty:
        return float(curve.sort_values(["false_reject_rate", "macro_f1"], ascending=[True, False])["t"].iloc[0])
    return float(ok.sort_values(["macro_f1", "false_reject_rate"], ascending=[False, True])["t"].iloc[0])
