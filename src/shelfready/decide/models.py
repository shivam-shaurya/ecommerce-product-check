"""Learned decision models.

M1: gradient boosting (LightGBM) on DIP features — one 4-class model (severity 0..3) per defect.
M2: frozen CNN embeddings + logistic regression — one 4-class model per defect.
M3: fusion — gradient boosting on DIP features + PCA-compressed embeddings.
All expose: fit(X_train, Y_train, X_val, Y_val), predict_scores(X) → P(defect) per code,
predict_severity(X) → most likely severity 1..3, and (M1/M3) feature importances.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shelfready.decide.verdict import CODES


def _proba4(model, X) -> np.ndarray:
    """Class probabilities for classes 0..3, filling classes missing from training with 0."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), 4))
    out[:, model.classes_.astype(int)] = p
    return out


class PerDefectModel:
    """A separate 4-class classifier (severity 0 = absent … 3 = severe) for every defect."""

    def __init__(self, factory):
        self.factory = factory
        self.models: dict = {}

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame, X_val=None, Y_val=None) -> "PerDefectModel":
        for c in CODES:
            m = self.factory()
            y = Y[c].to_numpy(int)
            if len(np.unique(y)) < 2:  # e.g. tiny --quick subsets: no positives → always predict "absent"
                from sklearn.dummy import DummyClassifier
                self.models[c] = DummyClassifier(strategy="most_frequent").fit(X, y)
                continue
            if X_val is not None and type(m).__name__ == "LGBMClassifier":
                import lightgbm as lgb
                yv = Y_val[c].to_numpy(int)
                seen = np.isin(yv, np.unique(y))  # early stopping may only use classes seen in training
                if seen.sum() >= 2 and len(np.unique(yv[seen])) >= 2:
                    m.fit(X, y, eval_X=(X_val[seen],), eval_y=(yv[seen],),
                          callbacks=[lgb.early_stopping(30, verbose=False)])
                else:
                    m.fit(X, y)
            else:
                m.fit(X, y)
            self.models[c] = m
        return self

    def predict_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        """P(defect present) = 1 − P(severity 0)."""
        return pd.DataFrame({c: 1 - _proba4(self.models[c], X)[:, 0] for c in CODES}, index=X.index)

    def predict_severity(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: 1 + _proba4(self.models[c], X)[:, 1:].argmax(axis=1) for c in CODES}, index=X.index)

    def importances(self, columns: list[str]) -> pd.Series:
        """Total split gain per feature, summed over the 10 defect models (explainability of M1)."""
        tot = pd.Series(0.0, index=columns)
        for m in self.models.values():
            if hasattr(m, "booster_"):
                tot += pd.Series(m.booster_.feature_importance("gain"), index=columns)
        return tot.sort_values(ascending=False)


def gbm_factory(seed: int):
    import lightgbm as lgb

    def make():
        return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                  random_state=seed, deterministic=True, force_row_wise=True, verbose=-1)
    return make


def logreg_factory(seed: int):
    def make():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced",
                                                                  random_state=seed))
    return make
