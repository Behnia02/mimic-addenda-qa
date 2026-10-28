"""Patient-level paired bootstrap of capacity metrics (protocol P11).

Patients are resampled with replacement (all reports of a patient move together); every model is evaluated on the
same resample (paired). The queue order of each model is fixed per fold (same tie key as the point estimate); a
resample only changes the report weights, so k and the true positives are recomputed with ``topk_counts``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import rank_order, topk_counts
from .settings import CAPACITIES


def subject_codes(subject_id) -> tuple[np.ndarray, int]:
    codes, labels = pd.factorize(pd.Series(subject_id))
    return codes.astype(np.int64), len(labels)


def prepare_ranking(score, y, folds, codes, seed: int) -> list:
    """Per fold: patient codes and labels in queue order."""
    score, y, folds = np.asarray(score), np.asarray(y, dtype=np.float64), np.asarray(folds)
    parts = []
    for fold in sorted(np.unique(folds)):
        idx = np.flatnonzero(folds == fold)
        order = idx[rank_order(score[idx], seed + int(fold))]
        parts.append((codes[order], y[order]))
    return parts


def weighted_capacity(parts, weights, capacities=CAPACITIES) -> np.ndarray:
    """Precision and recall (in %) at each capacity for patient weights; rows: precision, recall."""
    tp, k_total, positives = np.zeros(len(capacities)), np.zeros(len(capacities)), 0.0
    for subjects, y in parts:
        tp_f, k_f, p_f, _ = topk_counts(y, weights[subjects].astype(np.float64), capacities)
        tp, k_total, positives = tp + tp_f, k_total + k_f, positives + p_f
    return np.vstack([100 * tp / k_total, 100 * tp / positives])


def bootstrap_models(rankings: dict, n_subjects: int, n_boot: int, seed: int, capacities=CAPACITIES):
    """Point estimates and ``n_boot`` paired draws for every model; arrays of shape (2, capacities)."""
    rng = np.random.default_rng(seed)
    ones = np.ones(n_subjects)
    point = {m: weighted_capacity(p, ones, capacities) for m, p in rankings.items()}
    draws = {m: np.empty((n_boot, 2, len(capacities))) for m in rankings}
    for b in range(n_boot):
        weights = np.bincount(rng.integers(0, n_subjects, n_subjects), minlength=n_subjects)
        for m, p in rankings.items():
            draws[m][b] = weighted_capacity(p, weights, capacities)
    return point, draws


def interval(point, draws) -> tuple[float, float, float]:
    """(estimate, 2.5 % percentile, 97.5 % percentile), rounded to 2 decimals."""
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return round(float(point), 2), round(float(lo), 2), round(float(hi), 2)


METRICS = ("precision_%", "recall_%")


def paired_table(scores: dict, y, folds, codes, n_subjects: int, outcome_label: str, models: list, pairs: list,
                 n_boot: int, seed: int, capacities=CAPACITIES, with_levels: bool = True) -> list:
    """Bootstrap rows for one outcome: interval per model (optional) and per pair (a - b), as in notebook 05, 7.2."""
    rankings = {m: prepare_ranking(scores[m], y, folds, codes, seed) for m in models}
    point, draws = bootstrap_models(rankings, n_subjects, n_boot, seed, capacities)
    rows = []
    for m_i, metric in enumerate(METRICS):
        for c_i, f in enumerate(capacities):
            row = {"outcome": outcome_label, "capacity_%": int(round(f * 100)), "metric": metric}
            if with_levels:
                for m in models:
                    row[m] = interval(point[m][m_i, c_i], draws[m][:, m_i, c_i])
            for a, b in pairs:
                est, lo, hi = interval(point[a][m_i, c_i] - point[b][m_i, c_i], draws[a][:, m_i, c_i] - draws[b][:, m_i, c_i])
                row[f"{a} - {b}"] = (est, lo, hi)
                row[f"{a} - {b} excludes 0"] = bool(lo > 0 or hi < 0)
            rows.append(row)
    return rows
