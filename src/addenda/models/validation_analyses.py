"""Descriptive analyses of the selected model on an evaluation split (protocol section 6v).

Nothing here selects a model, a weight or a threshold. Every function works on arrays that are already aligned (one row
per report of the evaluation split), uses the queue of protocol P5 (descending score, seeded random tie-break,
k = capacity x reports with a fractional last report) and the patient-level bootstrap of P11 (one multiplicity per
patient and draw, ``default_rng(seed)``, the same sequence of draws as scripts/20, so intervals are paired across
models and analyses). Pure functions: no file access, no text, nothing printed.
"""

from __future__ import annotations

import warnings

import numpy as np

LABELS = ("reference", "c1", "c3")
MIN_CELL = 10
SUPPRESSED = "<10"
REPORT_MIN_POSITIVES = 100
INTERPRET_MIN_POSITIVES = 300
UNINFORMATIVE_LEVELS = ("not_recorded", "no_admission", "unknown", "missing", "Missing", "nan", "")
NB_WEIGHTS = (0.01, 0.02, 0.05, 0.1, 0.2)
CURVE_CAPACITIES = tuple(range(1, 21))
CALIBRATION_BINS = 10
RISK_THRESHOLDS = (0.01, 0.02, 0.03, 0.05, 0.10)


def rank_order(score, seed: int) -> np.ndarray:
    """Descending score, ties broken by a random key drawn with ``seed`` (as scripts/20 and P5)."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=np.float64)))


def queue_cut(cum_n: np.ndarray, capacity: float) -> tuple[int, float]:
    """(j, frac): the queue holds reports 0..j-1 whole and ``frac`` (in weight units) of report j."""
    k = capacity * cum_n[-1]
    j = int(np.searchsorted(cum_n, k, side="left"))
    j = min(j, len(cum_n) - 1)
    return j, k - (cum_n[j - 1] if j > 0 else 0.0)


def hide(n):
    """A count for publication: 0, "<10" for 1 to 9, otherwise the rounded count."""
    n = float(n)
    if n < 0.5:
        return 0
    return SUPPRESSED if n < MIN_CELL - 0.5 else int(round(n))


def evidence(positives: float) -> str:
    """Reading level of a group by its positives (analysis specification, section 10)."""
    if positives < REPORT_MIN_POSITIVES:
        return "not reported (fewer than 100 positives)"
    return "indicative (100 to 299 positives)" if positives < INTERPRET_MIN_POSITIVES else "interpreted (300 or more positives)"


def patient_draws(subject_code: np.ndarray, n_boot: int, seed: int):
    """Report weights of every bootstrap draw (generator): patients drawn with replacement, all reports of a patient
    move together; the same sequence as scripts/20 and addenda.models.curves for the same seed and subject codes."""
    codes = np.asarray(subject_code, dtype=np.int64)
    n_subjects = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_subjects, n_subjects), minlength=n_subjects)
        yield w[codes].astype(np.float64)


class Queue:
    """The ranked queue of one score column within an evaluation mask."""

    def __init__(self, score, seed: int, mask=None):
        score = np.asarray(score, dtype=np.float64)
        idx = np.arange(len(score)) if mask is None else np.flatnonzero(mask)
        self.order = idx[rank_order(score[idx], seed)]

    def counts(self, y, w, capacities, groups: dict | None = None) -> dict:
        """True positives and queue size per capacity, and per group level: queue members, true positives, reports
        and positives of the evaluation set. ``groups`` = {name: (codes, n_levels)}; a code equal to n_levels marks
        a report outside the population of that grouping (it is counted nowhere)."""
        ys = np.asarray(y, dtype=np.float64)[self.order]
        ws = np.asarray(w, dtype=np.float64)[self.order]
        cum_n, cum_tp = np.cumsum(ws), np.cumsum(ws * ys)
        out = {"tp": np.empty(len(capacities)), "k": np.empty(len(capacities)),
               "positives": float(cum_tp[-1]), "reports": float(cum_n[-1]), "groups": {}}
        cuts = []
        for i, f in enumerate(capacities):
            j, frac = queue_cut(cum_n, f)
            cuts.append((j, frac))
            out["tp"][i] = (cum_tp[j - 1] if j > 0 else 0.0) + frac * ys[j]
            out["k"][i] = f * cum_n[-1]
        for name, (codes, n_levels) in (groups or {}).items():
            c = np.asarray(codes, dtype=np.int64)[self.order]
            sel = np.empty((len(capacities), n_levels))
            tp = np.empty((len(capacities), n_levels))
            for i, (j, frac) in enumerate(cuts):
                s = np.bincount(c[:j], weights=ws[:j], minlength=n_levels + 1)
                t = np.bincount(c[:j], weights=ws[:j] * ys[:j], minlength=n_levels + 1)
                s[c[j]] += frac
                t[c[j]] += frac * ys[j]
                sel[i], tp[i] = s[:n_levels], t[:n_levels]
            out["groups"][name] = {"selected": sel, "tp": tp,
                                   "reports": np.bincount(c, weights=ws, minlength=n_levels + 1)[:n_levels],
                                   "positives": np.bincount(c, weights=ws * ys, minlength=n_levels + 1)[:n_levels]}
        return out


def rates(counts: dict) -> dict:
    """Recall, precision (%), lift and NNR from ``Queue.counts``; per group recall, precision and selection rate (%)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tp, k = counts["tp"], counts["k"]
        prevalence = counts["positives"] / counts["reports"]
        out = {"recall": 100 * tp / counts["positives"], "precision": 100 * tp / k,
               "lift": (tp / k) / prevalence, "nnr": np.where(tp > 0, k / tp, np.nan), "groups": {}}
        for name, g in counts["groups"].items():
            out["groups"][name] = {"recall": 100 * g["tp"] / g["positives"],
                                   "precision": 100 * g["tp"] / g["selected"],
                                   "selection_rate": 100 * g["selected"] / g["reports"]}
    return out


def net_benefit(tp, k, positives, reports, weight: float):
    """Net benefit per 100 reports of reviewing the queue: (TP - weight x FP) / n x 100. ``weight`` is the cost of one
    review without an addendum relative to the benefit of one addendum found (S10)."""
    tp, k = np.asarray(tp, dtype=np.float64), np.asarray(k, dtype=np.float64)
    return 100 * (tp - weight * (k - tp)) / reports


def net_benefit_random(capacities, positives, reports, weight: float):
    tp = np.asarray(capacities, dtype=np.float64) * positives
    return net_benefit(tp, np.asarray(capacities) * reports, positives, reports, weight)


def net_benefit_all(positives, reports, weight: float) -> float:
    return float(100 * (positives - weight * (reports - positives)) / reports)


def bootstrap(fn, subject_code, n_boot: int, seed: int, w_point=None) -> tuple[dict, dict]:
    """Point value and draws of ``fn(weights) -> {key: array}``; draws stacked along a new first axis."""
    point = fn(np.ones(len(subject_code)) if w_point is None else w_point)
    draws = {key: np.empty((n_boot,) + np.shape(value)) for key, value in point.items()}
    for b, w in enumerate(patient_draws(subject_code, n_boot, seed)):
        value = fn(w)
        for key in draws:
            draws[key][b] = value[key]
    return point, draws


def interval(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)


def cell(point, draws, digits: int = 2) -> list | str:
    """[estimate, low, high] rounded; "not estimable" when the point estimate is undefined."""
    point = float(point)
    if not np.isfinite(point):
        return "not estimable"
    lo, hi = interval(np.asarray(draws, dtype=np.float64))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return [round(point, digits), "no interval", "no interval"]
    return [round(point, digits), round(float(lo), digits), round(float(hi), digits)]


def reference_level(levels: list, reports: np.ndarray) -> int | None:
    """The largest informative level (analysis specification, section 10); None if every level is uninformative."""
    informative = [i for i, lv in enumerate(levels) if str(lv) not in UNINFORMATIVE_LEVELS]
    if not informative:
        return None
    return max(informative, key=lambda i: reports[i])


def encode(values, levels: list | None = None, inside=None) -> tuple[np.ndarray, list]:
    """Integer codes of a column; reports outside ``inside`` get the code len(levels) (outside the population)."""
    import pandas as pd

    values = pd.Series(values).astype(str)
    if levels is None:
        levels = sorted(values.unique())
    lookup = {lv: i for i, lv in enumerate(levels)}
    codes = values.map(lookup).to_numpy()
    if np.isnan(codes.astype(np.float64)).any():
        raise ValueError("a value is not among the levels")
    codes = codes.astype(np.int64)
    if inside is not None:
        codes = np.where(np.asarray(inside, dtype=bool), codes, len(levels))
    return codes, list(levels)


# ---------------------------------------------------------------- calibration (descriptive, S-cal)

def fit_isotonic(score_train, y_train):
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
    model.fit(np.asarray(score_train, dtype=np.float64), np.asarray(y_train, dtype=np.float64))
    return model


def reliability(pred, y, n_bins: int = CALIBRATION_BINS) -> list:
    """Equal-count bins of the predicted risk (bin 1 = lowest): mean predicted and observed rate (%), reports and
    positives (small counts hidden)."""
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    order = np.argsort(pred, kind="mergesort")
    rows = []
    for b, idx in enumerate(np.array_split(order, n_bins)):
        positives = float(y[idx].sum())
        rows.append({"bin": f"{b + 1} of {n_bins}", "mean_predicted_%": round(100 * float(pred[idx].mean()), 3),
                     "observed_%": round(100 * positives / len(idx), 3) if positives >= MIN_CELL - 0.5 else SUPPRESSED
                     if positives > 0 else 0.0,
                     "reports": hide(len(idx)), "positives": hide(positives)})
    return rows


def calibration_summary(pred, y) -> dict:
    """Brier score, expected calibration error over the equal-count bins (percentage points), and calibration in
    the large (mean predicted minus observed rate, percentage points)."""
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    order = np.argsort(pred, kind="mergesort")
    ece = sum(len(idx) * abs(pred[idx].mean() - y[idx].mean()) for idx in np.array_split(order, CALIBRATION_BINS)) / len(y)
    return {"brier": round(float(np.mean((pred - y) ** 2)), 6), "ece_points": round(100 * float(ece), 3),
            "mean_predicted_minus_observed_points": round(100 * float(pred.mean() - y.mean()), 3)}


def expected_in_queue(pred, y, score, seed: int, capacities) -> list:
    """Expected addenda in the queue (sum of predicted risks) against the observed ones, per capacity."""
    order = rank_order(score, seed)
    pred, y = np.asarray(pred, dtype=np.float64)[order], np.asarray(y, dtype=np.float64)[order]
    cum_n = np.arange(1, len(y) + 1, dtype=np.float64)
    cum_pred, cum_y = np.cumsum(pred), np.cumsum(y)
    rows = []
    for f in capacities:
        j, frac = queue_cut(cum_n, f)
        expected = (cum_pred[j - 1] if j > 0 else 0.0) + frac * pred[j]
        observed = (cum_y[j - 1] if j > 0 else 0.0) + frac * y[j]
        rows.append({"capacity_%": int(round(100 * f)), "expected": hide(expected), "observed": hide(observed),
                     "expected_over_observed": round(float(expected / observed), 3) if observed >= MIN_CELL else "not shown"})
    return rows


# ---------------------------------------------------------------- threshold rule (protocol 6y D, descriptive)

def threshold_rates(pred, y, w, thresholds=RISK_THRESHOLDS) -> dict:
    """Share of reports reviewed, recall and precision (%) when every report with a calibrated risk of at least the
    threshold is reviewed (protocol 6y D); weighted by the bootstrap weights ``w``."""
    pred, y, w = (np.asarray(a, dtype=np.float64) for a in (pred, y, w))
    out = {"share_reviewed": np.empty(len(thresholds)), "recall": np.empty(len(thresholds)),
           "precision": np.empty(len(thresholds))}
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, t in enumerate(thresholds):
            sel = w * (pred >= t)
            out["share_reviewed"][i] = 100 * sel.sum() / w.sum()
            out["recall"][i] = 100 * (sel * y).sum() / (w * y).sum()
            out["precision"][i] = 100 * (sel * y).sum() / sel.sum() if sel.sum() > 0 else np.nan
    return out
