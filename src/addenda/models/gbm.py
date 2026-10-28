"""Gradient boosting (LightGBM) for the review queue: structured inputs (notebook 06) and with text (notebook 07).

- Configurations: a fixed list drawn once with the global seed from the grid (protocol P10, section 6b).
- Nested selection per outcome and outer fold k: configurations fitted on the three inner training folds with early
  stopping on the inner fold (k + 1) mod 5, chosen by inner recall at 3 % (AUPRC breaks ties), refitted on the four
  training folds with trees x 4/3. A second variant uses the winning configuration with interaction constraints:
  ``additive`` (every input alone) for the structured GBM, ``text separate`` (B3 score alone, the rest together) with text.
- Input groups: refits without a group and with the group alone (same configuration, trees by early stopping).
- Text inputs: cross-fitted B3 score and exam rate (section 6e): for outer fold k, a training report in fold j gets the
  score of the model trained without folds k and j; the held-out fold gets the main B3 run.
"""

from __future__ import annotations

import warnings
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .design import as_category, exam_lines_group, logit, smoothed_rate
from .metrics import rank_order, topk_counts
from .settings import AGE_CAP, CAPACITIES, N_FOLDS, F5_COLUMNS, GBM_EARLY_STOP, GBM_FIXED, GBM_GRID, GBM_N_CONFIGS, LANGUAGE_COLUMNS, SEED

TEXT_COLUMNS = ("b3_logit", "exam_rate_logit")


def draw_configs(seed: int = SEED, grid: dict = GBM_GRID, n: int = GBM_N_CONFIGS) -> list:
    rng = np.random.default_rng(seed)
    all_configs = [dict(zip(grid, values)) for values in product(*grid.values())]
    return [all_configs[i] for i in rng.choice(len(all_configs), size=n, replace=False)]


def category_levels(df: pd.DataFrame) -> dict:
    """Category coding fixed once from the codes present (no outcome information), identical in every fold."""
    return {
        "main_exam_name": sorted(df["main_exam_name"].astype("string").fillna("missing").unique()),
        "exam_lines": ["1", "2", "3plus", "unknown"],
        "time_block": sorted(df["time_block"].astype("string").fillna("missing").unique()),
        "comparison": sorted(set(df["comparison_category"].astype("string").fillna("missing").replace("pending", "none").unique())),
    }


def design_gbm(frame: pd.DataFrame, use_f5: bool, levels: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=frame.index)
    X["main_exam_name"] = pd.Categorical(frame["main_exam_name"].astype("string").fillna("missing"), categories=levels["main_exam_name"])
    X["exam_lines"] = pd.Categorical(exam_lines_group(frame["n_regular_exam_lines"]), categories=levels["exam_lines"])
    X["time_block"] = pd.Categorical(frame["time_block"].astype("string").fillna("missing"), categories=levels["time_block"])
    comparison = frame["comparison_category"].astype("string").fillna("missing").replace("pending", "none")
    X["comparison"] = pd.Categorical(comparison, categories=levels["comparison"])
    X["age"] = frame["age_at_report"].astype(float).clip(upper=AGE_CAP)
    for column in ["rel_log_length", "n_core_sections", "weak_struct"] + LANGUAGE_COLUMNS + (F5_COLUMNS if use_f5 else []):
        X[column] = frame[column].astype(float)
    return X


def topk_recall(y, score, seed: int, capacity: float = 0.03) -> float:
    y = np.asarray(y, dtype=float)
    order = rank_order(score, seed)
    tp, _, positives, _ = topk_counts(y[order], np.ones(len(y)), CAPACITIES)
    return float(tp[CAPACITIES.index(capacity)] / positives)


def fit_gbm(X_train, y_train, X_valid, y_valid, params: dict, constraints=None, n_estimators=None):
    settings = {**GBM_FIXED, **params, "random_state": SEED}
    if n_estimators is not None:
        settings["n_estimators"] = n_estimators
    if constraints is not None:
        settings["interaction_constraints"] = constraints
    model = lgb.LGBMClassifier(**settings)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The argument 'eval_set'")      # newer LightGBM: rename only
        if X_valid is None:
            model.fit(X_train, y_train)
        else:
            model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="binary_logloss",
                      callbacks=[lgb.early_stopping(GBM_EARLY_STOP, verbose=False)])
    return model


def additive_constraints(X: pd.DataFrame) -> list:
    return [[i] for i in range(X.shape[1])]


def text_separate_constraints(X: pd.DataFrame) -> list:
    b3 = list(X.columns).index("b3_logit")
    return [[b3], [i for i in range(X.shape[1]) if i != b3]]


def nested_fold(X_all: pd.DataFrame, y_all, folds, fold: int, configs: list, second, constraints_of, label: str):
    """Nested selection for one outer fold. Returns ({"full": scores, second: scores}, choice, fitted full model).

    ``second=None`` fits the full variant only (used by the S3 sensitivity run).
    """
    inner = (fold + 1) % N_FOLDS
    is_test, is_inner = folds == fold, folds == inner
    is_inner_train, is_train = ~is_test & ~is_inner, ~is_test
    X_it, y_it, X_iv, y_iv = X_all[is_inner_train], y_all[is_inner_train], X_all[is_inner], y_all[is_inner]
    trials = []
    for i, params in enumerate(configs):
        model = fit_gbm(X_it, y_it, X_iv, y_iv, params)
        score = model.predict_proba(X_iv, num_iteration=model.best_iteration_)[:, 1]
        trials.append({"config": i, "best_iteration": int(model.best_iteration_),
                       "inner_recall@3": topk_recall(y_iv, score, SEED + inner),
                       "inner_auprc": float(average_precision_score(y_iv, score))})
    best = max(trials, key=lambda t: (t["inner_recall@3"], t["inner_auprc"]))
    params = configs[best["config"]]
    n_full = max(1, int(round(best["best_iteration"] * 4 / 3)))
    full = fit_gbm(X_all[is_train], y_all[is_train], None, None, params, n_estimators=n_full)
    scores = {"full": full.predict_proba(X_all[is_test])[:, 1]}
    choice = {"outcome": label, "fold": int(fold), "config": best["config"], **params, "trees_full": n_full}
    if second is not None:                                   # second variant: same configuration, constrained
        constraints = constraints_of(X_all)
        second_inner = fit_gbm(X_it, y_it, X_iv, y_iv, params, constraints=constraints)
        n_second = max(1, int(round(second_inner.best_iteration_ * 4 / 3)))
        other = fit_gbm(X_all[is_train], y_all[is_train], None, None, params, constraints=constraints, n_estimators=n_second)
        scores[second] = other.predict_proba(X_all[is_test])[:, 1]
        choice[f"trees_{second.replace(' ', '_')}"] = n_second
    choice["inner_recall@3_best"] = round(100 * best["inner_recall@3"], 2)
    return scores, choice, full


def group_refits(X_all: pd.DataFrame, y_all, folds, fold: int, params: dict, groups: dict) -> dict:
    """Scores of the held-out fold for each group: without the group and with the group alone (notebook 06, 7.2)."""
    inner = (fold + 1) % N_FOLDS
    is_test, is_inner = folds == fold, folds == inner
    is_inner_train, is_train = ~is_test & ~is_inner, ~is_test
    scores = {}
    for group, columns in groups.items():
        if columns is None:
            columns = [c for c in X_all.columns if c not in TEXT_COLUMNS]
        if not set(columns) <= set(X_all.columns):
            continue                                              # F5 is not an input under c3
        for variant, cols in (("without", [c for c in X_all.columns if c not in columns]), ("alone", list(columns))):
            inner_model = fit_gbm(X_all.loc[is_inner_train, cols], y_all[is_inner_train], X_all.loc[is_inner, cols], y_all[is_inner], params)
            n_trees = max(1, int(round(inner_model.best_iteration_ * 4 / 3)))
            model = fit_gbm(X_all.loc[is_train, cols], y_all[is_train], None, None, params, n_estimators=n_trees)
            scores[f"{variant}|{group}"] = model.predict_proba(X_all.loc[is_test, cols])[:, 1]
    return scores


STRUCTURED_GROUPS = {
    "exam": ["main_exam_name"], "exam lines": ["exam_lines"], "age": ["age"], "time block (F6)": ["time_block"],
    "length and structure (F1, F2)": ["rel_log_length", "n_core_sections", "weak_struct"],
    "comparison (F3)": ["comparison"], "language flags (F4)": LANGUAGE_COLUMNS, "planned markers (F5)": F5_COLUMNS,
}
TEXT_GROUPS = {
    "B3 score": ["b3_logit"], "exam rate": ["exam_rate_logit"], "exam (category)": ["main_exam_name"],
    "all structured inputs (B2 set)": None, "planned markers (F5)": F5_COLUMNS,
    "length and structure (F1, F2)": ["rel_log_length", "n_core_sections", "weak_struct"], "language flags (F4)": LANGUAGE_COLUMNS,
}


def shap_shares(booster: lgb.Booster, X: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value (TreeSHAP, pred_contrib) per input, in percent of the total."""
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    mean_abs = pd.Series(np.abs(contrib).mean(axis=0), index=X.columns)
    return 100 * mean_abs / mean_abs.sum()


def text_inputs(outer: int, outcome: str, df: pd.DataFrame, folds, b3_heldout: np.ndarray, cross: dict):
    """Cross-fitted B3 score and exam rate (both logits) for every report, as seen by outer fold ``outer``."""
    b3, rate = np.full(len(df), np.nan), np.full(len(df), np.nan)
    y = df[outcome].astype(float)
    exam = as_category(df["main_exam_name"])
    for fold in sorted(np.unique(folds)):
        rows = folds == fold
        if fold == outer:
            b3[rows] = b3_heldout[rows]
            fit = folds != outer
        else:
            b3[rows] = cross[(outer, int(fold))][outcome]
            fit = (folds != outer) & (folds != fold)
        rate[rows] = smoothed_rate(exam[fit], y[fit], exam[rows])
    if np.isnan(b3).any() or np.isnan(rate).any():
        raise RuntimeError("missing text inputs")
    return logit(b3), logit(rate)
