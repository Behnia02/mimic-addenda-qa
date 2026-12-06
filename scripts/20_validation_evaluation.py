#!/usr/bin/env python3
"""Validation evaluation, phase B of the modelling protocol (amendments 1.8t and 1.8u; round-2 candidates 1.9h).

Reads the validation scores of the four final candidates (phase A, no labels were used) and, only in a logged round,
the validation labels. One run = one round; each round writes one JSON that is never overwritten.

Candidates, in order of complexity (tie rule, 1.8t): B3 < GBM+text < encoder in force < Stacking (family FUS). From
round 2 (1.9h, after 6w and 6x) the encoder in force is RadBERT and the stacking is Stacking (B3 + RadBERT).
Descriptive only, never in the selection, adoption or guard: ENC and Stacking (B3 + ENC), the round-1 encoder and
stacking (6x D), and the 50/50 fusion of B3 and the encoder in force (rank percentiles within validation, no training,
so no extra score file is needed). B1 is not evaluated on validation.
Not in this script: calibration (a separate descriptive step for the selected model only, with a calibration fitted
on train out-of-fold scores; no calibration is fitted on validation labels, because that would change the model that
is tested later. Calibration does not change the ranking, so it does not affect recall at a fixed capacity).

Modes (repository root, encoder environment):
    python scripts/20_validation_evaluation.py --preflight
        Reads NO label. Checks the four score files (same reports, same order, no nulls, expected count) and the
        join with the validation cohort and the fairness groups. Prints counts only.
    python scripts/20_validation_evaluation.py --dry-run
        Uses the TRAIN out-of-fold scores (labels of train are allowed). (1) the metric code reproduces the
        committed CV results within 0.01 points for B3, GBM+text, ENC and Stacking; (2) the whole pipeline (bootstrap,
        selection, fairness guard) runs end to end on fold 0 with few draws. Writes nothing.
    python scripts/20_validation_evaluation.py --round 1
        The real evaluation, planned once. Every round is complete and binding: selection, adoption check and the
        fairness guard all apply in every round. Refuses unless: code and amendments committed, clean tree, previous
        rounds exist, the round number is within the budget, the validation has not been closed and
        results/validation/validation_round<N>.json does not exist. A round after the first needs --reason "text"
        (an amendment-documented change of a candidate, or a documented technical incident); the original round is
        never overwritten and a repeat is not a new opportunity to improve the model.
    python scripts/20_validation_evaluation.py --close-validation
        Reads NO label. Declares the last logged round final: writes results/validation/validation_closed.json with
        that round's decision; no later round is accepted afterwards.

Why no --debug on the validation labels: no evaluation outside a logged round (R5). The evaluation code is tested on
synthetic data (tests/test_validation_evaluation.py) and end to end on train (--dry-run).

Metric (1.8t): recall at 10 % capacity, reference outcome (has_addendum); 3 % and 5 % and C1/C3 are secondary.
Queue = all validation reports ranked by score, k = capacity x n (fractional last report), tie-break by a seeded key.
Paired patient-level bootstrap, 1,000 draws, same draws for every candidate and group. Percentile 95 % intervals.

Selection (1.8t): start with B3; each more complex candidate, in the tie-rule order, replaces the current one only
if the 95 % interval of (candidate - current) at 10 %, reference, lies entirely above 0. The paired difference of
every pair of candidates is reported for all outcomes and capacities.
Adoption check (the development rule: >= 1 point at 3 % with the interval above 0 in at least 2 of the 3 outcomes):
reported for every candidate against B3 as a secondary result. It is NOT binding by default (ADOPTION_BINDING = False),
because the primary metric is recall at 10 %; if the group makes it binding, a candidate that fails it is replaced by B3
and the order of the decision is selection -> adoption -> fairness guard.
Fairness guard (protocol 5, capacity proposed at 10 %): groups sex, age band, race; a group is assessed only with
>= 100 positives; a group is flagged for a candidate if, under BOTH has_addendum and C1, its recall is below 0.8 x the
overall recall and the interval of (group recall - overall recall) is entirely below 0. A candidate fails if any
group is flagged. If the candidate retained after adoption fails: the best-recall
candidate that is adopted, not clearly worse than it (interval of the difference includes 0) and passes replaces it;
if none, it stays and the failure is reported as a finding (unresolved_fairness_violations). The result separates
selected_by_performance, retained_after_adoption, final, guard_passed and the unresolved violations; it makes no
statement about operational use; the guard is a selection safeguard, not a certification of fairness. Language,
insurance and marital status are descriptive. The per-group paired difference against B3 is always reported.
The sequential rule is a conservative selection rule that favours the simpler model; it is not a correction for
multiple comparisons and gives no global control of the error rate.
Closure: the validation is closed explicitly with --close-validation (or by exhausting the budget); the closing record
names the round whose decision is final.

Privacy: scores and labels are read locally; only aggregates are printed or written (positive counts per group are
shown as "<10" below 10). The JSON goes to results/validation/ and is committed only after review and
tests/test_results_no_small_cells.py. Per-report scores never leave the machine.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.models import settings as S  # noqa: E402

SCRIPT_VERSION = "0.2.0"
AMENDMENT_MARKERS = ("1.8t", "1.8u", "1.9h")   # must be in the committed protocol before a real round
PROTOCOL_FILE = "docs/modelling_protocol.md"

LABELS = ("reference", "c1", "c3")
OUTCOME_COLUMNS = {"reference": "has_addendum", "c1": "has_unplanned_addendum",
                   "c3": "has_unannounced_unplanned_addendum"}
SCORE_COLUMNS = [f"score_{label}" for label in LABELS]
CAPACITIES = tuple(S.CAPACITIES)
SELECTION_CAPACITY, SELECTION_OUTCOME = 0.10, "reference"
ADOPTION_CAPACITY, ADOPTION_MIN_POINTS, ADOPTION_MIN_OUTCOMES = 0.03, 1.0, 2
ADOPTION_BINDING = False                   # group decision (amendment): False = the +1 point rule at 3 % is only reported
GUARD_CAPACITY = 0.10                      # proposed: same queue as the selection (amendment)
GUARD_OUTCOMES = ("reference", "c1")
GUARD_MIN_POSITIVES = 100
GUARD_RATIO = 0.8
GUARD_GROUPS = {"sex": "gender", "age": "age_group", "race": "race_group_def"}
DESCRIPTIVE_GROUPS = {"language": "language_group_def", "insurance": "insurance", "marital_status": "marital_status"}
MAX_ROUNDS = 3                             # R4 (proposal)
TIE_SEED = S.SEED                          # P9: global seed for tie keys; validation has no fold, so no + fold
EXPECTED_N = 343_715
MIN_CELL = 10

# Final candidates in tie-rule order. Changing this list is a change of the candidates (R3): amendment first.
# Round 1 (1.8u): B3, GBM+text, ENC (4eae0928eea5), Stacking (B3 + ENC) (168167e0d1fe).
# Round 2 (1.9h): the encoder in force is RadBERT (6w); ModernBERT (6x B), B3 + RadBERT + ModernBERT (6x E) and the
# exam rate in the stacking (6y B) were not adopted on train CV.
ENCODER_NAME = "RadBERT"                   # the encoder candidate
ENCODER_BASE_MODEL = "radbert"             # its base model in scripts/14 (tokenizer of the truncation flag)
CANDIDATES = (
    {"name": "B3", "family": "B3", "file": "b3_final_133ff4e0639e_308acb8807b1_full_validation.parquet"},
    {"name": "GBM+text", "family": "GBM", "file": "gbm_text_final_133ff4e0639e_13d4659c5991_full_validation.parquet"},
    {"name": ENCODER_NAME, "family": "ENC", "file": "encoder_final_133ff4e0639e_abf19e48ca06_full_validation.parquet"},
    {"name": "Stacking", "family": "FUS", "file": "stacking_final_133ff4e0639e_7f1a0f767292_full_validation.parquet"},
)
# Evaluated for description only, after the candidates; never in the selection, the adoption check or the guard.
DESCRIPTIVE_MODELS = (
    {"name": "ENC", "family": "descriptive", "file": "encoder_final_133ff4e0639e_4eae0928eea5_full_validation.parquet"},
    {"name": "Stacking (B3 + ENC)", "family": "descriptive",
     "file": "stacking_final_133ff4e0639e_168167e0d1fe_full_validation.parquet"},
)
DESCRIPTIVE_FUSION = "Fusion 50/50"        # B3 and the encoder candidate, description only (appended last)
TRAIN_ENC_KEY = "db82039a5c32"             # train out-of-fold run of the encoder candidate (dry run, scripts/21)
TRAIN_REFERENCE = ("fusion_stacking_radbert.json",                    # committed CV results of the 6w comparison
                   {ENCODER_NAME: "RadBERT", "Stacking": "Stacking (RadBERT)"})


# ---------------------------------------------------------------- metric core (tested on synthetic data)

def rank_order(score, seed):
    """As scripts/14 and the notebooks: descending score, random tie-break from a seeded key."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=np.float64)))


def queue_cut(cum_n: np.ndarray, capacity: float):
    """(j, k_minus_before): the queue holds reports 0..j-1 whole and the fraction k_minus_before of report j."""
    k = capacity * cum_n[-1]
    j = int(np.searchsorted(cum_n, k, side="left"))
    return j, k - (cum_n[j - 1] if j > 0 else 0.0)


class Prepared:
    """Everything the bootstrap needs, computed once: queue orders per candidate and outcome, labels in queue order,
    group codes in queue order (guard outcomes only)."""

    def __init__(self, y: np.ndarray, subject_code: np.ndarray, scores: dict, group_codes: dict, tie_seed: int,
                 n_selectable: int = None):
        self.y = np.asarray(y, dtype=np.float64)
        self.n = len(self.y)
        self.subject_code = np.asarray(subject_code, dtype=np.int64)
        self.n_subjects = int(self.subject_code.max()) + 1
        self.names = list(scores)
        self.n_sel = len(self.names) if n_selectable is None else n_selectable   # the rest is descriptive only
        self.cols = list(group_codes)
        self.codes = {c: np.asarray(group_codes[c][0], dtype=np.int32) for c in self.cols}
        self.levels = {c: [str(v) for v in group_codes[c][1]] for c in self.cols}
        self.cells = [(c, lv) for c in self.cols for lv in self.levels[c]]
        self.guard_idx = [LABELS.index(o) for o in GUARD_OUTCOMES]
        self.order, self.ys, self.codes_sorted = [], [], []
        for name in self.names:
            orders = [rank_order(scores[name][:, o], tie_seed) for o in range(len(LABELS))]
            self.order.append(orders)
            self.ys.append([self.y[orders[o], o] for o in range(len(LABELS))])
            self.codes_sorted.append({o: {c: self.codes[c][orders[o]] for c in self.cols} for o in self.guard_idx})
        self.positives = {o: {c: np.bincount(self.codes[c], weights=self.y[:, o], minlength=len(self.levels[c]))
                              for c in self.cols} for o in self.guard_idx}
        self.total_positives = self.y.sum(axis=0)
        self.scores = {name: np.asarray(scores[name], dtype=np.float64) for name in self.names}


def one_pass(prep: Prepared, w_report: np.ndarray):
    """Recall (%) per candidate, outcome and capacity, and per candidate, guard outcome and group cell (at the guard
    capacity), with report weights ``w_report`` (ones = point estimate, bootstrap multiplicities = one draw)."""
    nc, no, ncap = len(prep.names), len(LABELS), len(CAPACITIES)
    rec = np.full((nc, no, ncap), np.nan)
    grp = np.full((nc, len(prep.guard_idx), len(prep.cells)), np.nan)
    p_all = [float((w_report * prep.y[:, o]).sum()) for o in range(no)]
    p_grp = {o: {c: np.bincount(prep.codes[c], weights=w_report * prep.y[:, o], minlength=len(prep.levels[c]))
                 for c in prep.cols} for o in prep.guard_idx}
    for ci in range(nc):
        for o in range(no):
            order, ys = prep.order[ci][o], prep.ys[ci][o]
            ws = w_report[order]
            cum_n, cum_tp = np.cumsum(ws), np.cumsum(ws * ys)
            for ki, f in enumerate(CAPACITIES):
                j, frac = queue_cut(cum_n, f)
                tp = (cum_tp[j - 1] if j > 0 else 0.0) + frac * ys[j]
                rec[ci, o, ki] = 100 * tp / p_all[o] if p_all[o] else np.nan
                if o in prep.guard_idx and abs(f - GUARD_CAPACITY) < 1e-12:
                    oi = prep.guard_idx.index(o)
                    wy = ws[:j] * ys[:j]
                    cell = 0
                    for c in prep.cols:
                        codes = prep.codes_sorted[ci][o][c]
                        tp_g = np.bincount(codes[:j], weights=wy, minlength=len(prep.levels[c]))
                        tp_g[codes[j]] += frac * ys[j]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            grp[ci, oi, cell:cell + len(tp_g)] = 100 * tp_g / p_grp[o][c]
                        cell += len(tp_g)
    return rec, grp


def auprc(y: np.ndarray, score: np.ndarray) -> float:
    """AUPRC as in the CV results: scikit-learn average precision on the original scores (tied scores are one threshold)."""
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, score))


def evaluate(prep: Prepared, n_boot: int, seed: int, log=print):
    """Point estimates and ``n_boot`` patient-bootstrap draws (same draws for every candidate and group)."""
    point = one_pass(prep, np.ones(prep.n))
    rng = np.random.default_rng(seed)
    boot_rec = np.empty((n_boot,) + point[0].shape)
    boot_grp = np.empty((n_boot,) + point[1].shape)
    for b in range(n_boot):
        w_subject = np.bincount(rng.integers(0, prep.n_subjects, prep.n_subjects), minlength=prep.n_subjects)
        boot_rec[b], boot_grp[b] = one_pass(prep, w_subject[prep.subject_code].astype(np.float64))
        if (b + 1) % 100 == 0:
            log(f"  bootstrap {b + 1}/{n_boot}")
    ap = np.array([[auprc(prep.y[:, o], prep.scores[name][:, o]) for o in range(len(LABELS))] for name in prep.names])
    return {"point_rec": point[0], "point_grp": point[1], "boot_rec": boot_rec, "boot_grp": boot_grp,
            "point_auprc": ap}


# ---------------------------------------------------------------- decisions (pure functions on the arrays)

def ci(draws: np.ndarray) -> list:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def cap_index(capacity: float) -> int:
    return next(i for i, f in enumerate(CAPACITIES) if abs(f - capacity) < 1e-12)


def paired(res: dict, a: int, b: int, o: int, k: int) -> dict:
    """Recall difference a - b: point estimate, interval, and whether the interval lies entirely above 0."""
    diff = res["boot_rec"][:, a, o, k] - res["boot_rec"][:, b, o, k]
    lo, hi = ci(diff)
    est = float(res["point_rec"][a, o, k] - res["point_rec"][b, o, k])
    return {"estimate": est, "ci": [lo, hi], "above_0": bool(lo > 0)}


def select(res: dict, names: list) -> dict:
    """Tie rule: names are in order of complexity; a later candidate replaces the current one only if the interval
    of (candidate - current) at the selection capacity, reference outcome, is entirely above 0."""
    o, k = LABELS.index(SELECTION_OUTCOME), cap_index(SELECTION_CAPACITY)
    current, steps = 0, []
    for i in range(1, len(names)):
        d = paired(res, i, current, o, k)
        steps.append({"candidate": names[i], "against": names[current], **d, "replaces": bool(d["above_0"])})
        if d["above_0"]:
            current = i
    return {"selected": names[current], "selected_index": current, "steps": steps}


def adoption(res: dict, selected: int, baseline: int = 0) -> dict:
    k = cap_index(ADOPTION_CAPACITY)
    if selected == baseline:
        return {"adopted": False, "reason": "the selected candidate is the baseline", "per_outcome": []}
    rows, passed = [], 0
    for o, label in enumerate(LABELS):
        d = paired(res, selected, baseline, o, k)
        ok = d["estimate"] >= ADOPTION_MIN_POINTS and d["above_0"]
        passed += ok
        rows.append({"outcome": label, **d, "passes": bool(ok)})
    return {"capacity_%": int(round(100 * ADOPTION_CAPACITY)), "adopted": passed >= ADOPTION_MIN_OUTCOMES,
            "outcomes_passing": passed, "per_outcome": rows}


def hide(n):
    return "<%d" % MIN_CELL if 0 < n < MIN_CELL else int(n)


def guard_table(res: dict, prep: Prepared) -> tuple:
    """Rows for every candidate, guard outcome and group of the guard groups, and the failing groups per candidate."""
    k = cap_index(GUARD_CAPACITY)
    rows, failing = [], {name: [] for name in prep.names[:prep.n_sel]}
    guard_cols = set(GUARD_GROUPS.values())
    for ci_, name in enumerate(prep.names[:prep.n_sel]):
        flags = {}
        for cell, (col, level) in enumerate(prep.cells):
            if col not in guard_cols:
                continue
            for oi, o in enumerate(prep.guard_idx):
                li = prep.levels[col].index(level)
                positives = float(prep.positives[o][col][li])
                eligible = positives >= GUARD_MIN_POSITIVES
                overall = float(res["point_rec"][ci_, o, k])
                group = float(res["point_grp"][ci_, oi, cell])
                row = {"candidate": name, "group": col, "level": level, "outcome": LABELS[o],
                       "positives": hide(positives), "assessed": bool(eligible)}
                if eligible:
                    gap = res["boot_grp"][:, ci_, oi, cell] - res["boot_rec"][:, ci_, o, k]
                    lo, hi = ci(gap)
                    breach = bool(group < GUARD_RATIO * overall and hi < 0)
                    row.update({"recall_group_%": round(group, 2), "recall_overall_%": round(overall, 2),
                                "ratio": round(group / overall, 3) if overall else None,
                                "gap_ci_%": [round(lo, 2), round(hi, 2)], "breach": breach})
                    flags.setdefault((col, level), []).append(breach)
                rows.append(row)
        for (col, level), values in flags.items():
            if len(values) == len(GUARD_OUTCOMES) and all(values):
                failing[name].append(f"{col}={level}")
    return rows, failing


def descriptive_vs_baseline(res: dict, prep: Prepared, candidate: int, baseline: int = 0) -> list:
    """Per group (guard and descriptive) paired difference of group recall, candidate - baseline, at the guard capacity."""
    rows = []
    for cell, (col, level) in enumerate(prep.cells):
        for oi, o in enumerate(prep.guard_idx):
            li = prep.levels[col].index(level)
            positives = float(prep.positives[o][col][li])
            if positives < GUARD_MIN_POSITIVES:
                continue
            diff = res["boot_grp"][:, candidate, oi, cell] - res["boot_grp"][:, baseline, oi, cell]
            lo, hi = ci(diff)
            rows.append({"group": col, "level": level, "outcome": LABELS[o], "positives": hide(positives),
                         "difference_%": [round(float(res["point_grp"][candidate, oi, cell]
                                                      - res["point_grp"][baseline, oi, cell]), 2),
                                          round(lo, 2), round(hi, 2)]})
    return rows


def adopted_indices(res: dict, n_sel: int) -> set:
    """Candidates allowed as the final one: B3 always, the others only if they meet the adoption rule against B3."""
    if not ADOPTION_BINDING:
        return set(range(n_sel))
    return {0} | {i for i in range(1, n_sel) if adoption(res, i)["adopted"]}


def final_choice(res: dict, prep: Prepared, selected: int, failing: dict, binding: bool = True, adopted: set = None) -> dict:
    """Selection -> adoption -> guard. ``binding`` is True in every real round; False only reports the guard."""
    names = prep.names[:prep.n_sel]
    adopted = set(range(len(names))) if adopted is None else adopted
    o, k = LABELS.index(SELECTION_OUTCOME), cap_index(SELECTION_CAPACITY)
    kept = selected if selected in adopted else 0
    out = {"selected_by_performance": names[selected], "retained_after_adoption": names[kept],
           "adoption_changed_the_selection": kept != selected, "guard_binding": binding,
           "guard_failures_of_retained": failing[names[kept]]}
    final, text, extra = kept, "the retained candidate passes the guard", {}
    if failing[names[kept]]:
        if not binding:
            text = "the retained candidate fails the guard; the guard was not binding"
        else:
            text = ("no candidate within the interval passes the guard; the retained one stays and the failure is "
                    "reported as a finding")
            ranked = sorted((i for i in range(len(names)) if i != kept and i in adopted),
                            key=lambda i: -res["point_rec"][i, o, k])
            for i in ranked:
                d = paired(res, kept, i, o, k)                 # retained - candidate
                if d["ci"][0] <= 0 and not failing[names[i]]:  # not clearly worse, and passes the guard
                    final, text, extra = i, "fallback: next candidate within the interval of the retained one that " \
                                            "passes the guard", {"fallback_difference": d}
                    break
    return {**out, "final": names[final], "guard_passed": not failing[names[final]],
            "unresolved_fairness_violations": failing[names[final]], "outcome": text, **extra}


def analyse(res: dict, prep: Prepared, binding: bool = True) -> dict:
    names = prep.names[:prep.n_sel]
    selection = select(res, names)
    rows, failing = guard_table(res, prep)
    adopted = adopted_indices(res, prep.n_sel)
    choice = final_choice(res, prep, selection["selected_index"], failing, binding, adopted)
    chosen = names.index(choice["final"])
    return {"selection": selection,
            "adoption_vs_B3": {"binding": ADOPTION_BINDING,
                               "per_candidate": {names[i]: adoption(res, i) for i in range(1, len(names))}},
            "fairness_guard": {"capacity_%": int(round(100 * GUARD_CAPACITY)), "rows": rows,
                               "failing_groups": failing, "decision": choice},
            "per_group_difference_vs_B3": {"candidate": names[chosen],
                                           "rows": descriptive_vs_baseline(res, prep, chosen)
                                           if chosen != 0 else []}}


def result_rows(res: dict, names: list, n_sel: int = None) -> dict:
    """Recall with intervals per candidate, outcome, capacity, and the paired difference for every pair of candidates
    (the later, more complex one minus the earlier one). Names after the first n_sel are descriptive only."""
    recall, pairs = [], []
    for i, name in enumerate(names):
        for o, label in enumerate(LABELS):
            for k, f in enumerate(CAPACITIES):
                lo, hi = ci(res["boot_rec"][:, i, o, k])
                recall.append({"candidate": name, "outcome": label, "capacity_%": int(round(100 * f)),
                               "recall_%": [round(float(res["point_rec"][i, o, k]), 2), round(lo, 2), round(hi, 2)]})
    for j in range(1, len(names)):
        for i in range(j):
            for o, label in enumerate(LABELS):
                for k, f in enumerate(CAPACITIES):
                    d = paired(res, j, i, o, k)
                    pairs.append({"pair": f"{names[j]} - {names[i]}", "outcome": label, "capacity_%": int(round(100 * f)),
                                  "recall_%_difference": [round(d["estimate"], 2)] + [round(v, 2) for v in d["ci"]]})
    auprc = [{"candidate": name, "outcome": label, "AUPRC": round(float(res["point_auprc"][i, o]), 4)}
             for i, name in enumerate(names) for o, label in enumerate(LABELS)]
    descriptive = list(names[n_sel:]) if n_sel is not None else ([DESCRIPTIVE_FUSION] if DESCRIPTIVE_FUSION in names else [])
    return {"recall": recall, "paired_differences": pairs, "AUPRC_point_estimate": auprc,
            "descriptive_only": descriptive}


def rank_fusion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fixed 50/50 mean of the rank percentiles (average ranks for ties) within the array, per outcome column
    (as tools/encoder_diagnostics.py)."""
    from scipy.stats import rankdata

    n = a.shape[0]
    return 0.5 * rankdata(a, axis=0) / n + 0.5 * rankdata(b, axis=0) / n


# ---------------------------------------------------------------- data (labels are read only by validation_frame)

def encode_groups(frame, columns: list) -> dict:
    out = {}
    for col in columns:
        if frame[col].isna().any():
            raise SystemExit(f"fairness group {col} has missing values")
        codes, levels = frame[col].astype(str).factorize(sort=True)
        out[col] = (codes.astype(np.int32), list(levels))
    return out


def read_scores(processed: Path, candidates=CANDIDATES, expected_n: int = EXPECTED_N):
    """Validation scores of the candidates: {name: (n, 3)}, and the common note_id array. Stops on any mismatch."""
    import pandas as pd

    scores, ids = {}, None
    for c in candidates:
        path = processed / "scores" / c["file"]
        if not path.is_file():
            raise SystemExit(f"{c['file']} is missing in {processed / 'scores'}")
        table = pd.read_parquet(path)
        lacking = [x for x in ["note_id"] + SCORE_COLUMNS if x not in table.columns]
        if lacking:
            raise SystemExit(f"{c['file']} lacks columns {lacking}")
        note = table["note_id"].astype(str).to_numpy()
        if len(note) != expected_n or len(set(note)) != expected_n:
            raise SystemExit(f"{c['name']}: {len(note):,} rows or duplicate note_id (expected {expected_n:,} unique)")
        if ids is None:
            ids = note
        elif not np.array_equal(ids, note):
            raise SystemExit(f"{c['name']}: reports or their order differ from {candidates[0]['name']}")
        if "split" in table.columns and set(table["split"].astype(str)) != {"validation"}:
            raise SystemExit(f"{c['name']}: the split column is not 'validation' for every report")
        values = table[SCORE_COLUMNS].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise SystemExit(f"{c['name']}: null or non-finite scores")
        scores[c["name"]] = values
        del table
    return scores, ids


def validation_frame(processed: Path, note_ids: np.ndarray, with_labels: bool):
    """Validation cohort in the order of the score files: subject_id, the group columns and, only if with_labels,
    the three outcomes. Without labels no label column is read at all."""
    import pandas as pd
    from addenda.models import data as D

    f = D.files(processed)
    labels = list(OUTCOME_COLUMNS.values())
    ds = D.read(f["dataset"], ["note_id", "subject_id"] + ([labels[0], labels[1]] if with_labels else []))
    split = D.read(f["split"], ["subject_id", "split"])
    clean = D.read(f["clean"], ["note_id", "addendum_only_report"])
    groups = D.read(processed / "fairness_groups.parquet",
                    ["note_id"] + list(GUARD_GROUPS.values()) + list(DESCRIPTIVE_GROUPS.values()))
    ds["subject_id"], split["subject_id"] = ds["subject_id"].astype(str), split["subject_id"].astype(str)
    df = ds.merge(split, on="subject_id", how="left", validate="many_to_one")
    df = df[df["split"] == "validation"]
    df = df.merge(clean, on="note_id", how="left", validate="one_to_one")
    df = df[df["addendum_only_report"] == 0].drop(columns=["split", "addendum_only_report"])
    df = df.merge(groups, on="note_id", how="left", validate="one_to_one")
    if with_labels:
        c3 = D.read(f["c3"], ["note_id", labels[2]])
        df = df.merge(c3, on="note_id", how="left", validate="one_to_one")
    df["note_id"] = df["note_id"].astype(str)
    if set(df["note_id"]) != set(note_ids) or len(df) != len(note_ids):
        raise SystemExit("the validation cohort is not exactly the reports of the score files")
    df = df.set_index("note_id").loc[note_ids].reset_index()
    if with_labels:
        for column in labels:
            if not df[column].isin([0, 1]).all():
                raise SystemExit(f"{column} is not binary in validation")
    return df


# ---------------------------------------------------------------- provenance and round control

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def round_path(round_no: int, root: Path = REPO_ROOT) -> Path:
    return root / "results" / "validation" / f"validation_round{round_no}.json"


def closure_path(root: Path = REPO_ROOT) -> Path:
    return root / "results" / "validation" / "validation_closed.json"


def last_round(root: Path = REPO_ROOT) -> int:
    numbers = [m for m in range(1, MAX_ROUNDS + 1) if round_path(m, root).is_file()]
    return max(numbers) if numbers else 0


def closing_payload(root: Path = REPO_ROOT) -> dict:
    """What the closing record says: the last logged round is final, with its decision."""
    n = last_round(root)
    if not n:
        raise SystemExit("no round is logged yet; nothing to close")
    data = json.loads(round_path(n, root).read_text(encoding="utf-8"))
    return {"closed_after_round": n, "date_utc": datetime.now(timezone.utc).date().isoformat(),
            "final_decision": data["fairness_guard"]["decision"], "candidates": data["candidates"]}


def check_round(round_no: int, root: Path = REPO_ROOT, max_rounds: int = MAX_ROUNDS) -> None:
    """R4/R5: within the budget, rounds in order, no round written twice."""
    if not 1 <= round_no <= max_rounds:
        raise SystemExit(f"round {round_no}: the budget is {max_rounds} rounds (R4)")
    missing = [m for m in range(1, round_no) if not round_path(m, root).is_file()]
    if missing:
        raise SystemExit(f"round {round_no}: rounds {missing} are not logged yet (R5)")
    if closure_path(root).exists():
        raise SystemExit("the validation was closed (validation_closed.json); no later round is accepted")
    if round_path(round_no, root).exists():
        raise SystemExit(f"{round_path(round_no, root).name} already exists; results of a round are never overwritten (R5)")


def amendment_committed() -> dict:
    text = git("show", f"HEAD:{PROTOCOL_FILE}")
    return {m: m in text for m in AMENDMENT_MARKERS}


def all_models():
    """Candidates first (the selection uses only these), then the descriptive models."""
    return tuple(CANDIDATES) + tuple(DESCRIPTIVE_MODELS)


def candidate_keys(candidates=CANDIDATES) -> list:
    return [{"name": c["name"], "family": c["family"], "file": c["file"]} for c in candidates]


# ---------------------------------------------------------------- modes

def mode_preflight(processed: Path) -> int:
    scores, ids = read_scores(processed, all_models())
    print(f"scores: {len(CANDIDATES)} candidates and {len(DESCRIPTIVE_MODELS)} descriptive models "
          f"({', '.join(scores)}), {len(ids):,} reports each, same reports and order, no nulls")
    df = validation_frame(processed, ids, with_labels=False)
    print("validation cohort matches the score files (no label column was read)")
    codes = encode_groups(df, list(GUARD_GROUPS.values()) + list(DESCRIPTIVE_GROUPS.values()))
    for name, col in {**GUARD_GROUPS, **DESCRIPTIVE_GROUPS}.items():
        counts = np.bincount(codes[col][0])
        print(f"  {name} ({col}): {len(codes[col][1])} levels, smallest level {int(counts.min()):,} reports")
    print(f"subjects: {df['subject_id'].nunique():,}")
    print("Nothing about individual reports was printed.")
    return 0


def mode_round(args, processed: Path) -> int:
    from addenda.models import results as R

    check_round(args.round)
    if args.round > 1 and not (args.reason or "").strip():
        sys.exit("A round after the first needs --reason (amendment-documented change or technical incident).")
    markers = amendment_committed()
    if not all(markers.values()):
        sys.exit(f"Stopped: the committed protocol lacks the amendments {[m for m, ok in markers.items() if not ok]} "
                 "(they must be committed before any validation label is read).")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/20_validation_evaluation.py", SCRIPT_VERSION)
    R.assert_full_run_allowed(prov)
    scores, ids = read_scores(processed, all_models())
    df = validation_frame(processed, ids, with_labels=True)               # the only place validation labels are read
    y = df[list(OUTCOME_COLUMNS.values())].to_numpy(dtype=np.float64)
    subject_code = df["subject_id"].factorize()[0]
    codes = encode_groups(df, list(GUARD_GROUPS.values()) + list(DESCRIPTIVE_GROUPS.values()))
    scores[DESCRIPTIVE_FUSION] = rank_fusion(scores["B3"], scores[ENCODER_NAME])   # description only, no training
    assert list(scores)[:len(CANDIDATES)] == [c["name"] for c in CANDIDATES]
    prep = Prepared(y, subject_code, scores, codes, TIE_SEED, n_selectable=len(CANDIDATES))
    print(f"round {args.round}: {prep.n:,} reports, {prep.n_subjects:,} patients, candidates {prep.names}")
    res = evaluate(prep, S.N_BOOT, S.SEED)
    payload = {"round": args.round, "guard_binding": True, "reason_for_repeat": (args.reason or None),
               "date_utc": datetime.now(timezone.utc).date().isoformat(), "candidates": candidate_keys(),
               "descriptive_models": candidate_keys(DESCRIPTIVE_MODELS) + [{"name": DESCRIPTIVE_FUSION,
                                                                            "family": "descriptive", "file": None}],
               "metric": f"recall at {int(100 * SELECTION_CAPACITY)} %, {SELECTION_OUTCOME} outcome",
               "design": {"tie_seed": TIE_SEED, "n_boot": S.N_BOOT, "guard_capacity": GUARD_CAPACITY,
                          "guard_groups": GUARD_GROUPS, "descriptive_groups": DESCRIPTIVE_GROUPS,
                          "guard_min_positives": GUARD_MIN_POSITIVES, "guard_ratio": GUARD_RATIO,
                          "max_rounds": MAX_ROUNDS, "adoption_binding": ADOPTION_BINDING,
                          "descriptive_fusion": DESCRIPTIVE_FUSION, "amendments_committed": markers},
               "validation": {"reports": prep.n, "patients": prep.n_subjects,
                              "positives": {label: int(prep.total_positives[o]) for o, label in enumerate(LABELS)}},
               "results": result_rows(res, prep.names, prep.n_sel), **analyse(res, prep, True),
               "note": "recall estimates over rounds are optimistic (the same validation labels are reused, R7)"}
    path = R.write_results(round_path(args.round), payload, prov=prov, settings=S.settings_dict(),
                           data_versions={"validation_scores": {c["name"]: c["file"] for c in all_models()}},
                           fold_hash=S.EXPECTED_FOLD_HASH_PREFIX, debug=False, overwrite=False)
    print(f"written: {path}")
    print("Review the JSON and run tests/test_results_no_small_cells.py before committing it.")
    print("Nothing about individual reports was printed.")
    return 0


def mode_close() -> int:
    from addenda.models import results as R

    if closure_path().exists():
        sys.exit("The validation is already closed.")
    payload = closing_payload()
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/20_validation_evaluation.py", SCRIPT_VERSION)
    R.write_results(closure_path(), payload, prov=prov, settings=S.settings_dict(), data_versions={},
                    fold_hash=S.EXPECTED_FOLD_HASH_PREFIX, debug=False, overwrite=False)
    print(f"validation closed after round {payload['closed_after_round']}; final decision: "
          f"{payload['final_decision']['final']}")
    return 0


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_point_rates(prep_scores: dict, cohort_fold: np.ndarray, y: np.ndarray, n_folds: int) -> dict:
    """Pooled point recall and precision (%) of the CV with this module's queue code: per fold, the queue of the fold
    (seed SEED + fold, as the committed results), summed over folds. {(label, capacity_%): (recall, precision)}."""
    tp = np.zeros((len(LABELS), len(CAPACITIES)))
    kk = np.zeros_like(tp)
    positives = np.zeros(len(LABELS))
    for fold in range(n_folds):
        member = np.flatnonzero(cohort_fold == fold)
        for o in range(len(LABELS)):
            order = rank_order(prep_scores[fold][:, o], S.SEED + fold)
            ys = y[member[order], o]
            cum_n, cum_tp = np.cumsum(np.ones(len(ys))), np.cumsum(ys)
            for ki, f in enumerate(CAPACITIES):
                j, frac = queue_cut(cum_n, f)
                tp[o, ki] += (cum_tp[j - 1] if j > 0 else 0.0) + frac * ys[j]
                kk[o, ki] += f * len(ys)
            positives[o] += ys.sum()
    return {(label, int(round(100 * f))): (100 * tp[o, ki] / positives[o], 100 * tp[o, ki] / kk[o, ki])
            for o, label in enumerate(LABELS) for ki, f in enumerate(CAPACITIES)}


def check_recall_rows(rates: dict, rows: list, model: str, tolerance: float = 0.01) -> list:
    """Compare pooled recall with rows {model, outcome, capacity_%, recall_%: [estimate, lo, hi]}."""
    problems = []
    for r in (r for r in rows if r["model"] == model):
        key = (r["outcome"], int(r["capacity_%"]))
        if key in rates and abs(rates[key][0] - float(r["recall_%"][0])) > tolerance + 1e-9:
            problems.append(f"{model} {key}: recomputed {rates[key][0]:.2f}, committed {r['recall_%'][0]}")
    return problems


def train_oof_scores(processed: Path) -> tuple:
    """Train out-of-fold scores per fold of the four candidates: B3, GBM+text, the encoder candidate and the stacking
    (frozen design of 6r, truncation flag of the encoder's own tokenizer). Used by --dry-run and by scripts/21."""
    diag = load_module("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    stack_tool = load_module("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")
    bc, ft = diag.load_tools()
    cohort = ft.Cohort(processed, debug=False)
    b3 = bc.scores_from_npz(processed / "model_runs" / diag.B3_RUN, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    gbm = bc.scores_from_npz(processed / "model_runs" / diag.GT_RUN, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    run, enc_files = diag.encoder_names(TRAIN_ENC_KEY)
    meta = json.loads((processed / "dev_checkpoints" / run / "fold0_meta.json").read_text(encoding="utf-8"))
    if meta["settings"].get("base_model") != ENCODER_BASE_MODEL:
        raise SystemExit(f"{run} was not trained with base model {ENCODER_BASE_MODEL}")
    enc = diag.encoder_scores([processed / "scores" / enc_files.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    ft.apply_options(base_model=ENCODER_BASE_MODEL)                       # tokenizer of the encoder candidate
    lengths = diag.token_lengths(processed, cohort, ft, processed / "diagnostics")
    stack, _ = stack_tool.stacked_scores(cohort, b3, enc, lengths > ft.MAX_LENGTH - 2, ft.N_FOLDS)
    train = {"B3": b3, "GBM+text": gbm, ENCODER_NAME: enc, "Stacking": stack}
    assert list(train) == [c["name"] for c in CANDIDATES]
    return cohort, train, ft.N_FOLDS


def mode_dry_run(processed: Path) -> int:
    """Train only. 1) reproduce the committed CV recall; 2) run the whole pipeline on fold 0 with few draws."""
    import pandas as pd

    diag = load_module("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    bc, ft = diag.load_tools()
    cohort, train, n_folds = train_oof_scores(processed)
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")
    problems = []
    reference_file, reference_names = TRAIN_REFERENCE
    committed = json.loads((REPO_ROOT / "results" / "models" / reference_file).read_text(encoding="utf-8"))
    for name, per_fold in train.items():
        rates = train_point_rates(per_fold, cohort.fold, cohort.y.astype(np.float64), n_folds)
        if name == "B3":
            problems += bc.check_against_results(rates, REPO_ROOT / "results" / "models" / "baselines_cv.json", "B3 TF-IDF LR")
        elif name == "GBM+text":
            problems += bc.check_against_results(rates, REPO_ROOT / "results" / "models" / "gbm_text_cv.json", "GBM+text")
        else:
            label = reference_names[name]
            if not any(r.get("model") == label for r in committed["results"]["recall"]):
                problems.append(f"{label} not found in {reference_file}")
            problems += check_recall_rows(rates, committed["results"]["recall"], label)
        print(f"recomputed CV recall for {name}")
    if problems:
        sys.exit("The metric code does not reproduce the committed CV results:\n  " + "\n  ".join(problems))
    print(f"check: {', '.join(train)} reproduce the committed CV recall within 0.01 points")

    members = np.flatnonzero(cohort.fold == 0)
    groups = pd.read_parquet(processed / "fairness_groups.parquet",
                             columns=["note_id"] + list(GUARD_GROUPS.values()) + list(DESCRIPTIVE_GROUPS.values()))
    frame = pd.DataFrame({"note_id": cohort.note_id[members]}).merge(groups, on="note_id", how="left", validate="one_to_one")
    codes = encode_groups(frame, list(GUARD_GROUPS.values()) + list(DESCRIPTIVE_GROUPS.values()))
    subject = cohort.subject_code[members]
    prep = Prepared(cohort.y[members].astype(np.float64), pd.factorize(subject)[0],
                    {name: per_fold[0] for name, per_fold in train.items()}, codes, TIE_SEED)
    res = evaluate(prep, 20, S.SEED)
    summary = analyse(res, prep, binding=True)
    print(f"pipeline smoke test on fold 0 ({prep.n:,} reports, 20 draws): selected {summary['selection']['selected']}, "
          f"guard failing {summary['fairness_guard']['failing_groups']}")
    print("Dry run on train labels only: nothing written. Nothing about individual reports was printed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="no labels: check score files and cohort")
    mode.add_argument("--dry-run", action="store_true", help="train only: reproduce CV results, run the pipeline")
    mode.add_argument("--round", type=int, help="real evaluation of this validation round (1..%d)" % MAX_ROUNDS)
    mode.add_argument("--close-validation", action="store_true",
                      help="no labels: declare the last logged round final; no later round is accepted")
    ap.add_argument("--reason", default=None,
                    help="required for a round after the first: the amendment-documented change or technical incident")
    args = ap.parse_args()
    if args.reason is not None and args.round is None:
        ap.error("--reason only with --round")
    if args.close_validation:
        return mode_close()
    from addenda.config import load_config

    processed = Path(load_config().processed)
    if args.preflight:
        return mode_preflight(processed)
    if args.dry_run:
        return mode_dry_run(processed)
    return mode_round(args, processed)


if __name__ == "__main__":
    sys.exit(main())
