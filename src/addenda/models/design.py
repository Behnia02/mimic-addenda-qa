"""Design matrices and exam-rate encodings (notebook 05: 3.1 and 4.5; notebook 07: 4.1).

- ``design``: B2 inputs for the logistic regressions (one-hot exam with rare exams merged, spline for age, scaled
  numerics, flags); F5 and F7 as switches. Transformers are fitted on training rows only by the caller.
- ``design_rate``: the same inputs with the exam replaced by the logit of its smoothed out-of-fold rate (B2-rate).
- ``exam_rate_nested``: the rate for training rows from the other training folds only, for held-out rows from all
  training folds (exactly B1's score), so no row sees its own label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from addenda.features import prior_report_group

from .settings import AGE_CAP, F5_COLUMNS, LANGUAGE_COLUMNS, RARE_EXAM_MIN, SMOOTHING_M


def as_category(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("missing").astype(str)


def exam_lines_group(n: pd.Series) -> pd.Series:
    n = pd.to_numeric(n, errors="coerce")
    return pd.Series(np.select([n.isna() | (n <= 0), n == 1, n == 2], ["unknown", "1", "2"], default="3plus"), index=n.index)


def design(frame: pd.DataFrame, use_f5: bool, use_f7: bool):
    """B2 inputs and an unfitted ColumnTransformer."""
    X = pd.DataFrame(index=frame.index)
    X["main_exam_name"] = as_category(frame["main_exam_name"])
    X["exam_lines"] = exam_lines_group(frame["n_regular_exam_lines"])
    X["time_block"] = as_category(frame["time_block"])
    comparison = as_category(frame["comparison_category"])
    X["comparison"] = comparison.where(comparison != "pending", "none")      # pending is part of F5
    categorical = ["exam_lines", "time_block", "comparison"]
    X["age"] = frame["age_at_report"].astype(float).clip(upper=AGE_CAP)
    scaled = ["rel_log_length", "n_core_sections"]
    for column in scaled:
        X[column] = frame[column].astype(float)
    binary = ["weak_struct"] + LANGUAGE_COLUMNS + (F5_COLUMNS if use_f5 else [])
    for column in binary:
        X[column] = frame[column].astype(float)
    if use_f7:
        X["prior_group"] = prior_report_group(frame["n_prior_reports"].astype("int64")).astype(str)
        categorical = categorical + ["prior_group"]
    transformer = ColumnTransformer([
        ("exam", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_EXAM_MIN), ["main_exam_name"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("age", make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=5, degree=3, include_bias=False)), ["age"]),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), scaled),
        ("bin", "passthrough", binary),
    ])
    return X, transformer


def smoothed_rate(exam_fit: pd.Series, y_fit: pd.Series, exam_target: pd.Series, m: float = SMOOTHING_M) -> np.ndarray:
    """Smoothed outcome rate per exam learned on (exam_fit, y_fit), mapped to exam_target; unseen exams get the prior."""
    prior = y_fit.mean()
    stats = y_fit.groupby(exam_fit).agg(["sum", "count"])
    rate = (stats["sum"] + m * prior) / (stats["count"] + m)
    return exam_target.map(rate).fillna(prior).to_numpy(dtype=np.float64)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def exam_rate_nested(train: pd.DataFrame, test: pd.DataFrame, outcome: str) -> tuple[np.ndarray, np.ndarray]:
    """Logit of the exam rate: training rows from the other training folds only, held-out rows from all training folds."""
    exam_train, exam_test = as_category(train["main_exam_name"]), as_category(test["main_exam_name"])
    y = train[outcome].astype(float)
    inner_folds = train["fold"].to_numpy()
    inner = np.empty(len(train))
    for j in np.unique(inner_folds):
        own = inner_folds == j
        inner[own] = smoothed_rate(exam_train[~own], y[~own], exam_train[own])
    return logit(inner), logit(smoothed_rate(exam_train, y, exam_test))


def design_rate(frame: pd.DataFrame, exam_logit, use_f5: bool, use_f7: bool):
    """B2 inputs with the exam replaced by one standardised column: the logit of its out-of-fold rate."""
    X, transformer = design(frame, use_f5, use_f7)
    X = X.drop(columns="main_exam_name")
    X["exam_rate"] = exam_logit
    steps = [step for step in transformer.transformers if step[0] != "exam"] + [("exam_rate", StandardScaler(), ["exam_rate"])]
    return X, ColumnTransformer(steps)
