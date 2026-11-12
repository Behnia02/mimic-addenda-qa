"""Capacity curves and reporting metrics for a review queue (protocol section 6k; reporting only, no selection).

Same queue definition as everywhere else (protocol P5): reports ranked by score within each fold, ties broken by a
random key drawn with seed + fold, k = capacity x reports (fractional), counts pooled over the five folds. The
patient-level bootstrap uses the same draws as ``addenda.models.bootstrap`` (``default_rng(seed)``, one patient-weight
vector per draw, shared by every fold), so intervals line up with the other results files.

Metrics per outcome:
- on a grid of capacities (``GRID``, 0.1 % steps up to 100 %): recall, precision, lift = precision / prevalence, and
  NNR = reports reviewed per addendum found = k / tp = 100 / precision;
- the smallest capacity on that grid whose pooled recall reaches 25 / 50 / 75 % ("review share needed");
- AUROC and AUPRC per fold (mean and range), point estimates only. AUROC is secondary: with about 1 % positives most
  negatives are easy and inflate it (claim register L4); it is never a selection criterion.

Pure functions; no file access, no text.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import rank_order

GRID = np.round(np.arange(1, 1001) / 1000, 3)            # 0.1 % ... 100 %
TABLE_CAPACITIES = tuple(range(1, 21))                    # rows of the published table, in %
RECALL_TARGETS = (25, 50, 75)                             # review share needed to find this share of the addenda


def curve_counts(y_sorted, w_sorted, capacities=GRID):
    """Vectorised ``metrics.topk_counts``: (tp, k, positives, total weight) at every capacity, fractional k (P5)."""
    y_sorted = np.asarray(y_sorted, dtype=np.float64)
    w_sorted = np.asarray(w_sorted, dtype=np.float64)
    cum_n = np.cumsum(w_sorted)
    cum_tp = np.cumsum(w_sorted * y_sorted)
    n_total = cum_n[-1]
    k = np.asarray(capacities, dtype=np.float64) * n_total
    j = np.minimum(np.searchsorted(cum_n, k, side="left"), len(cum_n) - 1)
    before_n = np.where(j > 0, cum_n[j - 1], 0.0)
    before_tp = np.where(j > 0, cum_tp[j - 1], 0.0)
    tp = before_tp + (k - before_n) * y_sorted[j]
    return tp, k, cum_tp[-1], n_total


def fold_orders(score, folds, seed: int) -> dict:
    """Queue order (row indices) of every fold, ranked as in the evaluation."""
    score, folds = np.asarray(score, dtype=np.float64), np.asarray(folds)
    return {int(f): np.flatnonzero(folds == f)[rank_order(score[folds == f], seed + int(f))] for f in np.unique(folds)}


def pooled_counts(orders: dict, y, weights_of_rows, capacities=GRID):
    """Counts pooled over folds for one weighting of the reports (all ones for the point estimate)."""
    y = np.asarray(y, dtype=np.float64)
    tp = np.zeros(len(capacities))
    k = np.zeros(len(capacities))
    positives = total = 0.0
    for order in orders.values():
        t, kk, p, n = curve_counts(y[order], weights_of_rows[order], capacities)
        tp, k, positives, total = tp + t, k + kk, positives + p, total + n
    return tp, k, positives, total


def needed_share(recall_pct: np.ndarray, target: float, capacities=GRID) -> float:
    """Smallest capacity (%) on the grid whose recall reaches ``target`` %; NaN if none does."""
    hit = np.flatnonzero(recall_pct >= target - 1e-9)
    return float(100 * capacities[hit[0]]) if len(hit) else float("nan")


def curve_with_intervals(score, y, folds, subject_codes, n_subjects: int, n_boot: int, seed: int,
                         capacities=GRID) -> dict:
    """Point estimates and percentile 95 % intervals of recall, precision, lift and NNR on the grid, and the review
    share needed for each recall target. Returns arrays in percent (NNR in reports)."""
    y = np.asarray(y, dtype=np.float64)
    codes = np.asarray(subject_codes)
    orders = fold_orders(score, folds, seed)

    def measures(tp, k, positives, total):
        recall = 100 * tp / positives
        precision = 100 * tp / k
        prevalence = positives / total
        with np.errstate(divide="ignore", invalid="ignore"):
            nnr = np.where(tp > 0, k / tp, np.nan)
        return {"recall": recall, "precision": precision, "lift": precision / (100 * prevalence), "nnr": nnr,
                "needed": np.array([needed_share(recall, t, capacities) for t in RECALL_TARGETS])}

    tp, k, positives, total = pooled_counts(orders, y, np.ones(len(y)), capacities)
    point = measures(tp, k, positives, total)
    point_counts = {"tp": tp, "k": k, "positives": positives, "reports": total}
    rng = np.random.default_rng(seed)
    draws = {name: np.empty((n_boot,) + value.shape) for name, value in point.items()}
    for b in range(n_boot):
        patient_weights = np.bincount(rng.integers(0, n_subjects, n_subjects), minlength=n_subjects)
        drawn = measures(*pooled_counts(orders, y, patient_weights[codes].astype(np.float64), capacities))
        for name, value in drawn.items():
            draws[name][b] = value
    with warnings.catch_warnings():                      # NNR is undefined where a draw has no true positive
        warnings.simplefilter("ignore", RuntimeWarning)
        low = {name: np.nanpercentile(d, 2.5, axis=0) for name, d in draws.items()}
        high = {name: np.nanpercentile(d, 97.5, axis=0) for name, d in draws.items()}
    return {"point": point, "low": low, "high": high, "counts": point_counts}


def ranking_metrics(score, y, folds) -> dict:
    """AUROC and AUPRC per fold: mean, minimum and maximum over the folds (point estimates)."""
    score, y, folds = np.asarray(score), np.asarray(y), np.asarray(folds)
    auroc, auprc = [], []
    for f in np.unique(folds):
        mask = folds == f
        auroc.append(roc_auc_score(y[mask], score[mask]))
        auprc.append(average_precision_score(y[mask], score[mask]))
    summary = lambda v: [round(float(np.mean(v)), 4), round(float(np.min(v)), 4), round(float(np.max(v)), 4)]  # noqa: E731
    return {"AUROC_mean_min_max": summary(auroc), "AUPRC_mean_min_max": summary(auprc)}
