"""Marker-only baseline BM and the post-hoc outcome variant c3b of S11 (protocol section 6h, v1.8a).

- c3b = c1 and ``marker_announced`` = 0 and ``marker_comparison_pending`` = 0: c3 without removing the addenda after
  BI-RADS 0 / prior-film retrieval (whose planned share was only 0.594 in audit stage 2). Defined after the stage-2
  result, derived here from the frozen c1 column and the F5 flags; never a selection criterion, never a model input.
- BM: logistic regression on the four F5 flags (L2, C = 1, lbfgs, as B2), no tuning. A reference queue only: it shows
  how much of the lead of the text models over B1 is planned-marker detection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import checkpoints as CK
from .baselines import fit_counting
from .settings import B2_C, B2_MAX_ITER, F5_COLUMNS

MARKERS_VERSION = "BM-S11-v1"
C3B = "c3b"
C3B_DEFINITION = "has_unplanned_addendum = 1 and marker_announced = 0 and marker_comparison_pending = 0"
BM_OUTCOMES = {"has_addendum": "reference", "has_unplanned_addendum": "c1", C3B: C3B}


def c3b_labels(df: pd.DataFrame) -> np.ndarray:
    return ((df["has_unplanned_addendum"] == 1) & (df["marker_announced"] == 0)
            & (df["marker_comparison_pending"] == 0)).to_numpy().astype("int8")


def nesting(df: pd.DataFrame, c3b: np.ndarray) -> dict:
    """Counts that must be zero: c3b outside c1, and c3 outside c3b (c3 also removes BI-RADS 0 / retrieval)."""
    c1 = df["has_unplanned_addendum"].to_numpy()
    c3 = df["has_unannounced_unplanned_addendum"].to_numpy()
    return {"c3b_not_in_c1": int(((c3b == 1) & (c1 == 0)).sum()), "c3_not_in_c3b": int(((c3 == 1) & (c3b == 0)).sum())}


def score_bm(train, test, outcome, seed):
    model = LogisticRegression(C=B2_C, solver="lbfgs", max_iter=B2_MAX_ITER)
    fit_counting(model, train[F5_COLUMNS].astype(float), train[outcome], "BM")
    return model.predict_proba(test[F5_COLUMNS].astype(float))[:, 1]


def bm_coefficients(df: pd.DataFrame, outcome: str) -> dict:
    """Coefficients of BM fitted once on all training reports (description only; scores are out-of-fold)."""
    model = LogisticRegression(C=B2_C, solver="lbfgs", max_iter=B2_MAX_ITER)
    fit_counting(model, df[F5_COLUMNS].astype(float), df[outcome], "BM")
    return {"intercept": round(float(model.intercept_[0]), 4),
            **{c: round(float(v), 4) for c, v in zip(F5_COLUMNS, model.coef_[0])}}


def find_run_dir(processed: Path, kind: str, fold_hash: str, order_hash: str, settings: dict, debug: bool) -> Path | None:
    """The checkpoint folder of a run with these settings; if the settings key differs only because of the machine
    (e.g. another LightGBM version), the single folder with the same kind, folds and report order."""
    exact = processed / "model_runs" / f"{kind}_{fold_hash[:12]}_{order_hash[:12]}_{CK.settings_key(settings)}_{'debug' if debug else 'full'}"
    if exact.is_dir():
        return exact
    matches = sorted((processed / "model_runs").glob(f"{kind}_{fold_hash[:12]}_{order_hash[:12]}_*_{'debug' if debug else 'full'}"))
    return matches[0] if len(matches) == 1 else None
