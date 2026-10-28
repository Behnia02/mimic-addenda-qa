"""Top-k capacity metrics for a review queue (protocol P3-P5) and pooled, small-cell-safe summaries.

One definition is used everywhere (point estimates, bootstrap, tuning): reports are ranked by score, ties are
broken by a seeded random key (never by row order), and the queue holds k = capacity x n reports, where k may be
fractional (the last report counts with its fraction). Metrics are computed per fold and pooled by summing counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from addenda.small_cells import MIN_CELL, SUPPRESSED

from .settings import CAPACITIES


def show(n, min_cell: int = MIN_CELL) -> str:
    """A count for display: "0", "<10" for 1-9, otherwise with thousands separators."""
    n = int(round(float(n)))
    return "0" if n == 0 else (SUPPRESSED if n < min_cell else f"{n:,}")


def rate_or_hidden(num, den, min_cell: int = MIN_CELL):
    """A percentage, shown only if numerator and denominator are both at least ``min_cell``."""
    if round(float(num)) < min_cell or round(float(den)) < min_cell:
        return SUPPRESSED
    return round(100 * float(num) / float(den), 2)


def rank_order(score, seed: int) -> np.ndarray:
    """Indices that sort ``score`` descending; ties broken by a random key drawn with ``seed``."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=np.float64)))


def topk_counts(y_sorted, w_sorted, capacities=CAPACITIES):
    """True positives and k at each capacity for reports already in queue order, with report weights.

    Returns (tp, k, total positives, total weight). k = capacity x total weight may be fractional.
    """
    y_sorted = np.asarray(y_sorted, dtype=np.float64)
    w_sorted = np.asarray(w_sorted, dtype=np.float64)
    cum_n = np.cumsum(w_sorted, dtype=np.float64)
    cum_tp = np.cumsum(w_sorted * y_sorted, dtype=np.float64)
    n_total = cum_n[-1]
    tp, k = np.empty(len(capacities)), np.empty(len(capacities))
    for i, f in enumerate(capacities):
        k[i] = f * n_total
        j = int(np.searchsorted(cum_n, k[i], side="left"))
        before_n = cum_n[j - 1] if j > 0 else 0.0
        before_tp = cum_tp[j - 1] if j > 0 else 0.0
        tp[i] = before_tp + (k[i] - before_n) * y_sorted[j]
    return tp, k, cum_tp[-1], n_total


def capacity_metrics(y, score, seed: int, capacities=CAPACITIES) -> dict:
    """Counts for one fold: n, positives P, AUPRC, and k and true positives at each capacity."""
    y = np.asarray(y, dtype=np.float64)
    order = rank_order(score, seed)
    tp, k, positives, n = topk_counts(y[order], np.ones(len(y)), capacities)
    out = {"n": int(n), "P": int(positives), "auprc": float(average_precision_score(y, score))}
    for i, f in enumerate(capacities):
        out[f"k@{f}"] = float(k[i])
        out[f"tp@{f}"] = float(tp[i])
    return out


def fold_rows(model: str, outcome_label: str, y, score, folds, seed: int) -> list:
    """``capacity_metrics`` for every fold of an out-of-fold score (seed + fold for the tie key)."""
    y, score, folds = np.asarray(y), np.asarray(score), np.asarray(folds)
    return [{"model": model, "outcome": outcome_label, "fold": int(f),
             **capacity_metrics(y[folds == f], score[folds == f], seed + int(f))}
            for f in sorted(np.unique(folds))]


def summarise(rows: list, capacities=CAPACITIES) -> pd.DataFrame:
    """Pool the folds (sum of top-k counts) into one table; rates hidden if a count is below 10."""
    r = pd.DataFrame(rows)
    out = []
    for (model, outcome), g in r.groupby(["model", "outcome"], sort=False):
        P, n = int(g["P"].sum()), int(g["n"].sum())
        for f in capacities:
            tp, k = float(g[f"tp@{f}"].sum()), float(g[f"k@{f}"].sum())
            precision, recall, prevalence = rate_or_hidden(tp, k), rate_or_hidden(tp, P), rate_or_hidden(P, n)
            hidden = SUPPRESSED in (precision, prevalence)
            out.append({"model": model, "outcome": outcome, "capacity_%": int(round(f * 100)),
                        "precision_%": precision, "recall_%": recall,
                        "lift": SUPPRESSED if hidden else round((tp / k) / (P / n), 2),
                        "ceiling_precision_%": SUPPRESSED if prevalence == SUPPRESSED else round(min(100.0, 100 * P / n / f), 1),
                        "mean_AUPRC": round(float(g["auprc"].mean()), 4)})
    return pd.DataFrame(out)


def entry_rule(rows: list, reference: str = "B1 exam-name", models=None) -> list:
    """Folds in which recall at 3 % is not below the reference (protocol section 3 entry rule)."""
    per_fold = pd.DataFrame(rows)
    per_fold["recall@3"] = per_fold["tp@0.03"] / per_fold["P"]
    pivot = per_fold.pivot_table(index=["outcome", "fold"], columns="model", values="recall@3")
    models = [m for m in pivot.columns if m != reference] if models is None else models
    return [{"model": m, "outcome": label, "folds_recall@3_not_below_B1": int((g[m] >= g[reference]).sum())}
            for m in models for label, g in pivot.groupby(level="outcome")]
