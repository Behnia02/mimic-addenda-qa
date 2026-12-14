"""B0, B1, B2, B2-rate in grouped cross-validation, and the drop-one ablation of F7 / F5 (notebook 05, chapters 3-4).

Every scorer takes (train, test, outcome, seed) and returns scores for the test rows; it never sees test labels.
Convergence warnings of the logistic regressions are counted, not hidden.
"""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .design import as_category, design, design_rate, exam_rate_nested, smoothed_rate
from .metrics import capacity_metrics
from .settings import B2_C, B2_MAX_ITER, CAPACITIES, F5_OUTCOMES, OUTCOMES

CONVERGENCE: Counter = Counter()


def fit_counting(model, X, y, key: str, sample_weight=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if sample_weight is None:
            model.fit(X, y)
        else:
            model.fit(X, y, sample_weight=sample_weight)
    CONVERGENCE[key] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model


def score_b0(train, test, outcome, seed):
    return np.random.default_rng(seed).random(len(test))


def score_b1(train, test, outcome, seed):
    return smoothed_rate(as_category(train["main_exam_name"]), train[outcome], as_category(test["main_exam_name"]))


def make_b2(use_f5=False, use_f7=False):
    key = f"B2 f5={use_f5} f7={use_f7}"

    def score_b2(train, test, outcome, seed):
        X_train, transformer = design(train, use_f5, use_f7)
        X_test, _ = design(test, use_f5, use_f7)
        model = Pipeline([("prep", transformer), ("lr", LogisticRegression(C=B2_C, solver="lbfgs", max_iter=B2_MAX_ITER))])
        fit_counting(model, X_train, train[outcome], key)
        return model.predict_proba(X_test)[:, 1]
    return score_b2


def make_b2_rate(use_f5=False, use_f7=False):
    def score_b2_rate(train, test, outcome, seed):
        rate_train, rate_test = exam_rate_nested(train, test, outcome)
        X_train, transformer = design_rate(train, rate_train, use_f5, use_f7)
        X_test, _ = design_rate(test, rate_test, use_f5, use_f7)
        model = Pipeline([("prep", transformer), ("lr", LogisticRegression(C=B2_C, solver="lbfgs", max_iter=B2_MAX_ITER))])
        fit_counting(model, X_train, train[outcome], "B2-rate")
        return model.predict_proba(X_test)[:, 1]
    return score_b2_rate


def run_cv(df, folds, name: str, scorer, outcomes, seed: int, oof: dict | None = None) -> list:
    """Fold rows for every outcome; out-of-fold scores are stored in ``oof[(name, outcome)]`` if ``oof`` is given."""
    rows = []
    for outcome in outcomes:
        scores = np.full(len(df), np.nan) if oof is not None else None
        for fold in sorted(np.unique(folds)):
            is_test = folds == fold
            train, test = df[~is_test], df[is_test]
            score = scorer(train, test, outcome, seed + int(fold))
            if scores is not None:
                scores[is_test] = score
            rows.append({"model": name, "outcome": OUTCOMES[outcome], "fold": int(fold),
                         **capacity_metrics(test[outcome], score, seed + int(fold))})
        if oof is not None:
            oof[(name, outcome)] = scores
    return rows


def ablation(df, folds, seed: int) -> list:
    """Drop-one ablation (spec section 3.1): full set vs full set without F7 / without F5, per outcome."""
    rows = []
    for outcome, label in OUTCOMES.items():
        full_f5 = outcome in F5_OUTCOMES
        full = run_cv(df, folds, "B2 full", make_b2(full_f5, True), [outcome], seed)
        candidates = [("F7", make_b2(full_f5, False))] + ([("F5", make_b2(False, True))] if full_f5 else [])
        for group, scorer in candidates:
            without = run_cv(df, folds, f"B2 full without {group}", scorer, [outcome], seed)
            rows.append(ablation_decision(group, label, full, without))
    return rows


def ablation_decision(group: str, label: str, full: list, without: list) -> dict:
    """Keep a group if mean dAUPRC > 0, dAUPRC > 0 in >= 4 folds and precision at every capacity not lower in >= 4 folds."""
    d_auprc = np.array([w["auprc"] - wo["auprc"] for w, wo in zip(full, without)])
    not_lower = {f: int(sum(w[f"tp@{f}"] >= wo[f"tp@{f}"] for w, wo in zip(full, without))) for f in CAPACITIES}
    keep = bool(d_auprc.mean() > 0 and (d_auprc > 0).sum() >= 4 and all(v >= 4 for v in not_lower.values()))
    return {"group": group, "outcome": label, "mean_dAUPRC": round(float(d_auprc.mean()), 5),
            "folds_AUPRC_up": int((d_auprc > 0).sum()),
            **{f"folds_prec@{int(round(f * 100))}_not_lower": v for f, v in not_lower.items()}, "keep": keep}


def selected_b2(ablation_rows: list) -> dict:
    decision = {(r["group"], r["outcome"]): r["keep"] for r in ablation_rows}
    return {o: {"use_f5": bool(decision.get(("F5", label), False)) and o in F5_OUTCOMES,
                "use_f7": bool(decision[("F7", label)])} for o, label in OUTCOMES.items()}
