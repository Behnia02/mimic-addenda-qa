#!/usr/bin/env python3
"""Descriptive analyses of the selected model on validation (protocol section 6v), later on test.

Nothing in this script selects a model, a weight, a threshold or a capacity. It reads the scores that the final fits
(scripts 16 to 19) wrote for the evaluation split, the labels of that split and the fairness groups, and writes one
results JSON with:

  Capacities: 10 % is the primary capacity (team decision, protocol 6v); 3 % and 5 % are exploratory and always
  reported alongside; the curves of 1 to 20 % are the robustness check.

  main          recall, precision, lift at 3 / 5 / 10 % for every candidate, the 50/50 fusion and B1 (exam-name
                queue, rates learned on all of train), with the paired differences of the selected model against B1
                and B3 and of B3 against B1 (hypothesis P1); AUROC and AUPRC (point estimates)
  curves        recall, precision, lift and NNR at 1 to 20 %, and the review share needed for 25 / 50 / 75 % recall
                (protocol 6n), with intervals
  fairness      analysis specification section 10, for the selected model, B3 and B1: per group of sex, age band,
                race, insurance, marital status and language, recall, precision and selection rate at 3 / 5 / 10 %
                under all three outcomes, the gap to the overall recall and to the largest informative group, the
                difference to B1 and B3, AUROC / AUPRC; for all reports and for reports with a linked stay only.
                Groups below 100 positives are not reported, 100 to 299 are indicative, 300 or more interpreted
  S5-A          the same per-level table for the patient's anchor-year group and the modality group (global queue;
                stability over periods and modalities, not a temporal validation)
  S6            queue rebuilt on the reports that are not short (fewer than 20 words excluded, decision C2)
  S7            label noise: negatives with an inline addendum block (plain header of rule C1, found on the raw
                text, or "Addendum" + dash in the cleaned text, protocol 6g tier T1) counted as positives
  S11           c3b labels (c3 without removing the addenda after BI-RADS 0 / prior retrieval), c3 scores
  S10           decision curve: net benefit per 100 reports at 1 to 20 % for cost weights 0.01 to 0.2, against B1,
                random review and reviewing everything
  calibration   descriptive only, for the selected model: isotonic regression fitted on the train out-of-fold
                scores (never on evaluation labels), reliability table, Brier score, expected versus observed addenda
                in the queue. Calibration does not change the ranking, so it changes no recall.

  Only on test and in the dry run (protocol 6y; never on validation):
  threshold_rule_6y_D   every report with a calibrated risk of at least 1 / 2 / 3 / 5 / 10 % is reviewed: share of
                reports reviewed, recall and precision with intervals, and the reviewed share by period and modality
  addendum_types_6y_C   recall per WP0 addendum type (primary type, rules of src/addenda/addendum_types.py) at 3 / 5 /
                10 % for the selected model, the other candidates and B1, and the exploratory outcome error-type
                addenda (narrow: correction, dictation, laterality) with intervals

Modes (repository root, encoder environment, on the machine that holds the scores):
    python scripts/21_validation_analyses.py --dry-run
        Train only: fold 0 of the train out-of-fold scores plays the evaluation split (B1 rates and the calibration
        are learned on folds 1 to 4). Runs every analysis end to end with 20 draws. Reads no validation label and
        writes nothing.
    python scripts/21_validation_analyses.py --split validation --round 1
        The descriptive analyses of the model selected in validation round 1. Refuses unless the round JSON exists,
        the amendment 1.8w (section 6v) is committed, the tree is clean and the output does not exist yet.
    python scripts/21_validation_analyses.py --split test
        Only after the validation is closed (results/validation/validation_closed.json) and the test scores exist.

Privacy: report text is read only to set the S7 flag and is never stored or printed; only aggregates are written;
counts below 10 are shown as "<10".
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.models import settings as S  # noqa: E402
from addenda.models import validation_analyses as A  # noqa: E402

SCRIPT_VERSION = "0.2.0"
AMENDMENT_MARKER = "| 1.8w |"
AMENDMENT_6Y = "| 1.9c |"
NARROW_TYPES = ("correction", "dictation", "laterality")
LABELS = A.LABELS
OUTCOME_COLUMNS = {"reference": "has_addendum", "c1": "has_unplanned_addendum", "c3": "has_unannounced_unplanned_addendum"}
CAPACITIES = tuple(S.CAPACITIES)
CURVE_GRID = np.round(np.arange(1, 601) / 1000, 3)
TABLE_INDEX = [int(round(c * 10)) - 1 for c in A.CURVE_CAPACITIES]
RECALL_TARGETS = (25, 50, 75)
FAIRNESS_GROUPS = {"sex": "gender", "age": "age_group", "race": "race_group_def", "insurance": "insurance",
                   "marital_status": "marital_status", "language": "language_group_def"}
S5_GROUPS = {"period": "anchor_year_group", "modality": "modality_group"}
DESCRIPTIVE_FUSION = "Fusion 50/50"
B1 = "B1 exam-name"
DRY_BOOT = 20
CAPACITY_ROLES = {"primary_capacity_%": 10.0, "exploratory_capacities_%": [3.0, 5.0],
                  "robustness": "capacity curves 1 to 20 %",
                  "decision": "team decision 2026-11-22 (protocol 6v): hypothesis P1, fairness and sensitivity analyses "
                              "are read at 10 %"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V20 = load_module("validation_evaluation", REPO_ROOT / "scripts" / "20_validation_evaluation.py")


# ---------------------------------------------------------------- the analyses (no file access)

class Data:
    """Everything the analyses need, aligned by report: scores {model: (n, 3)}, labels (n, 3), c3b labels and c3b
    scores, subject codes, group columns, flags, and the calibration inputs."""

    def __init__(self, scores: dict, y: np.ndarray, c3b: np.ndarray, c3b_scores: dict, subject_code: np.ndarray,
                 frame, inline: np.ndarray, calibration: dict, final: str, tie_seed: int):
        self.scores, self.y, self.c3b, self.c3b_scores = scores, np.asarray(y, dtype=np.float64), c3b, c3b_scores
        self.subject_code = np.asarray(subject_code, dtype=np.int64)
        self.frame, self.inline, self.calibration = frame, np.asarray(inline, dtype=bool), calibration
        self.final, self.tie_seed, self.n = final, tie_seed, len(self.y)


def queues(data: Data, models: list) -> dict:
    """One global queue per model and outcome (the main scores, all reports)."""
    return {(m, o): A.Queue(data.scores[m][:, o], data.tie_seed) for m in models for o in range(len(LABELS))}


def main_analysis(data: Data, models: list, n_boot: int, seed: int) -> dict:
    """Recall, precision and lift at 3 / 5 / 10 % with intervals; paired differences for the hypothesis P1."""
    q = queues(data, models)

    def fn(w):
        rec = np.empty((len(models), len(LABELS), len(CAPACITIES)))
        prec, lift = np.empty_like(rec), np.empty_like(rec)
        for i, m in enumerate(models):
            for o in range(len(LABELS)):
                r = A.rates(q[(m, o)].counts(data.y[:, o], w, CAPACITIES))
                rec[i, o], prec[i, o], lift[i, o] = r["recall"], r["precision"], r["lift"]
        return {"recall": rec, "precision": prec, "lift": lift}

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    rows = []
    for i, m in enumerate(models):
        for o, label in enumerate(LABELS):
            for k, f in enumerate(CAPACITIES):
                rows.append({"model": m, "outcome": label, "capacity_%": int(round(100 * f)),
                             **{f"{key}_%" if key != "lift" else key: A.cell(point[key][i, o, k], draws[key][:, i, o, k])
                                for key in ("recall", "precision", "lift")}})
    pairs = [(data.final, B1), ("B3", B1), (data.final, "B3")]
    if "ENC" in models:
        pairs.append(("ENC", B1))
    paired = []
    for a, b in pairs:
        ia, ib = models.index(a), models.index(b)
        for o, label in enumerate(LABELS):
            for k, f in enumerate(CAPACITIES):
                diff = draws["recall"][:, ia, o, k] - draws["recall"][:, ib, o, k]
                paired.append({"pair": f"{a} - {b}", "outcome": label, "capacity_%": int(round(100 * f)),
                               "recall_%_difference": A.cell(point["recall"][ia, o, k] - point["recall"][ib, o, k], diff)})
    ranking = []
    from sklearn.metrics import average_precision_score, roc_auc_score
    for m in models:
        for o, label in enumerate(LABELS):
            ranking.append({"model": m, "outcome": label,
                            "AUROC": round(float(roc_auc_score(data.y[:, o], data.scores[m][:, o])), 4),
                            "AUPRC": round(float(average_precision_score(data.y[:, o], data.scores[m][:, o])), 4)})
    return {"rows": rows, "paired": paired, "ranking_point_estimates": ranking}


def curve_analysis(data: Data, models: list, n_boot: int, seed: int) -> dict:
    """Protocol 6n on the evaluation split: 1 to 20 % (rows) and the review share needed for 25 / 50 / 75 % recall."""
    from addenda.models.curves import curve_counts, needed_share

    orders = {(m, o): A.rank_order(data.scores[m][:, o], data.tie_seed) for m in models for o in range(len(LABELS))}

    def fn(w):
        out = {key: np.empty((len(models), len(LABELS), len(A.CURVE_CAPACITIES))) for key in ("recall", "precision", "lift", "nnr")}
        out["needed"] = np.empty((len(models), len(LABELS), len(RECALL_TARGETS)))
        for i, m in enumerate(models):
            for o in range(len(LABELS)):
                order = orders[(m, o)]
                tp, k, positives, total = curve_counts(data.y[order, o], w[order], CURVE_GRID)
                recall = 100 * tp / positives
                precision = 100 * tp / k
                with np.errstate(divide="ignore", invalid="ignore"):
                    nnr = np.where(tp > 0, k / tp, np.nan)
                out["recall"][i, o] = recall[TABLE_INDEX]
                out["precision"][i, o] = precision[TABLE_INDEX]
                out["lift"][i, o] = precision[TABLE_INDEX] / (100 * positives / total)
                out["nnr"][i, o] = nnr[TABLE_INDEX]
                out["needed"][i, o] = [needed_share(recall, t, CURVE_GRID) for t in RECALL_TARGETS]
        return out

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    rows, needed = [], []
    for i, m in enumerate(models):
        for o, label in enumerate(LABELS):
            for c, cap in enumerate(A.CURVE_CAPACITIES):
                rows.append({"model": m, "outcome": label, "capacity_%": cap,
                             "recall_%": A.cell(point["recall"][i, o, c], draws["recall"][:, i, o, c]),
                             "precision_%": A.cell(point["precision"][i, o, c], draws["precision"][:, i, o, c]),
                             "lift": A.cell(point["lift"][i, o, c], draws["lift"][:, i, o, c]),
                             "nnr": A.cell(point["nnr"][i, o, c], draws["nnr"][:, i, o, c], 1)})
            for t, target in enumerate(RECALL_TARGETS):
                needed.append({"model": m, "outcome": label, "recall_target_%": float(target),
                               "review_share_needed_%": A.cell(point["needed"][i, o, t], draws["needed"][:, i, o, t], 1)})
    return {"grid": "0.1 % steps up to 60 %; not estimable where the target is not reached within 60 %", "rows": rows, "needed": needed}


def group_codes(frame, columns: dict, inside=None) -> dict:
    out = {}
    for name, col in columns.items():
        if frame[col].isna().any():
            raise SystemExit(f"group column {col} has missing values")
        codes, levels = A.encode(frame[col].to_numpy(), inside=inside)
        out[name] = (codes, levels)
    return out


def group_analysis(data: Data, models: list, columns: dict, populations: dict, n_boot: int, seed: int,
                   with_ranking: bool = True) -> list:
    """Per group level: recall, precision, selection rate; gap to overall and to the largest informative level;
    difference of the first model to the others (recall). One global queue per model and outcome."""
    q = queues(data, models)
    pops = {p: group_codes(data.frame, columns, inside) for p, inside in populations.items()}
    keys = [(p, name) for p in pops for name in columns]

    def fn(w):
        out = {}
        for i, m in enumerate(models):
            for o in range(len(LABELS)):
                for p in pops:
                    groups = {name: (codes, len(levels)) for name, (codes, levels) in pops[p].items()}
                    counts = q[(m, o)].counts(data.y[:, o], w, CAPACITIES, groups)
                    r = A.rates(counts)
                    inside_rec = {}
                    for name in columns:
                        g = counts["groups"][name]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            inside_rec[name] = 100 * g["tp"].sum(axis=1) / g["positives"].sum()
                        for key in ("recall", "precision", "selection_rate"):
                            out[(m, o, p, name, key)] = r["groups"][name][key]
                        out[(m, o, p, name, "overall")] = inside_rec[name]
        return out

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    point_counts = {}
    for p in pops:
        for name, (codes, levels) in pops[p].items():
            for o in range(len(LABELS)):
                n_lv = len(levels)
                point_counts[(p, name, o)] = (np.bincount(codes, minlength=n_lv + 1)[:n_lv],
                                              np.bincount(codes, weights=data.y[:, o], minlength=n_lv + 1)[:n_lv])
    rows = []
    first = models[0]
    for p, name in keys:
        codes, levels = pops[p][name]
        for o, label in enumerate(LABELS):
            reports, positives = point_counts[(p, name, o)]
            ref = A.reference_level(levels, reports)
            for li, level in enumerate(levels):
                row = {"population": p, "group": name, "level": level, "outcome": label,
                       "reports": A.hide(reports[li]), "positives": A.hide(positives[li]),
                       "reading": A.evidence(positives[li]),
                       "reference_level": levels[ref] if ref is not None else None}
                if positives[li] < A.REPORT_MIN_POSITIVES:
                    rows.append(row)
                    continue
                per_cap = []
                for k, f in enumerate(CAPACITIES):
                    entry = {"capacity_%": int(round(100 * f))}
                    for m in models:
                        prefix = "" if m == first else f"{m}: "
                        for key in ("recall", "precision", "selection_rate"):
                            entry[f"{prefix}{key}_%"] = A.cell(point[(m, o, p, name, key)][k, li],
                                                                draws[(m, o, p, name, key)][:, k, li])
                    rec_p, rec_d = point[(first, o, p, name, "recall")], draws[(first, o, p, name, "recall")]
                    ov_p, ov_d = point[(first, o, p, name, "overall")], draws[(first, o, p, name, "overall")]
                    entry["gap_to_overall_points"] = A.cell(rec_p[k, li] - ov_p[k], rec_d[:, k, li] - ov_d[:, k])
                    entry["ratio_to_overall"] = round(float(rec_p[k, li] / ov_p[k]), 3) if ov_p[k] else None
                    if ref is not None and ref != li and positives[ref] >= A.REPORT_MIN_POSITIVES:
                        entry["gap_to_reference_level_points"] = A.cell(rec_p[k, li] - rec_p[k, ref],
                                                                        rec_d[:, k, li] - rec_d[:, k, ref])
                    for m in models[1:]:
                        mp, md = point[(m, o, p, name, "recall")], draws[(m, o, p, name, "recall")]
                        entry[f"recall_difference_{first} - {m}_points"] = A.cell(rec_p[k, li] - mp[k, li],
                                                                                   rec_d[:, k, li] - md[:, k, li])
                    per_cap.append(entry)
                row["by_capacity"] = per_cap
                if with_ranking:
                    row.update(level_ranking(data, first, o, codes == li))
                rows.append(row)
    return rows


def level_ranking(data: Data, model: str, o: int, mask: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, s = data.y[mask, o], data.scores[model][mask, o]
    if y.min() == y.max():
        return {}
    return {"AUROC_within_level": round(float(roc_auc_score(y, s)), 4),
            "AUPRC_within_level": round(float(average_precision_score(y, s)), 4)}


def compare_analysis(data: Data, models: list, y: np.ndarray, scores: dict, mask, n_boot: int, seed: int,
                     pairs: list) -> dict:
    """Recall and precision of ``models`` for labels ``y`` (n, outcomes) and scores {model: (n, outcomes)} on the
    queue restricted to ``mask``; paired recall differences for ``pairs``."""
    n_out = y.shape[1]
    q = {(m, o): A.Queue(scores[m][:, o], data.tie_seed, mask) for m in models for o in range(n_out)}

    def fn(w):
        rec = np.empty((len(models), n_out, len(CAPACITIES)))
        prec = np.empty_like(rec)
        for i, m in enumerate(models):
            for o in range(n_out):
                r = A.rates(q[(m, o)].counts(y[:, o], w, CAPACITIES))
                rec[i, o], prec[i, o] = r["recall"], r["precision"]
        return {"recall": rec, "precision": prec}

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    labels = LABELS if n_out == len(LABELS) else ("c3b",)
    rows, paired = [], []
    for i, m in enumerate(models):
        for o, label in enumerate(labels):
            for k, f in enumerate(CAPACITIES):
                rows.append({"model": m, "outcome": label, "capacity_%": int(round(100 * f)),
                             "recall_%": A.cell(point["recall"][i, o, k], draws["recall"][:, i, o, k]),
                             "precision_%": A.cell(point["precision"][i, o, k], draws["precision"][:, i, o, k])})
    for a, b in pairs:
        ia, ib = models.index(a), models.index(b)
        for o, label in enumerate(labels):
            for k, f in enumerate(CAPACITIES):
                paired.append({"pair": f"{a} - {b}", "outcome": label, "capacity_%": int(round(100 * f)),
                               "recall_%_difference": A.cell(point["recall"][ia, o, k] - point["recall"][ib, o, k],
                                                             draws["recall"][:, ia, o, k] - draws["recall"][:, ib, o, k])})
    return {"rows": rows, "paired": paired}


def s6_analysis(data: Data, n_boot: int, seed: int) -> dict:
    models = [data.final, "B3", B1]
    keep = data.frame["short_report"].to_numpy() == 0
    out = compare_analysis(data, models, data.y, data.scores, keep, n_boot, seed, [(data.final, B1), (data.final, "B3")])
    out["excluded_reports"] = A.hide((~keep).sum())
    out["excluded_positives"] = {label: A.hide(data.y[~keep, o].sum()) for o, label in enumerate(LABELS)}
    out["definition"] = "short_report = 1 (fewer than 20 words, decision C2) removed from the evaluation set; " \
                        "the queue is rebuilt on the remaining reports (k = capacity x remaining reports)"
    return out


def s7_analysis(data: Data, n_boot: int, seed: int) -> dict:
    models = [data.final, "B3", B1]
    y7 = np.maximum(data.y, data.inline[:, None].astype(np.float64))
    out = compare_analysis(data, models, y7, data.scores, None, n_boot, seed, [(data.final, B1), (data.final, "B3")])
    out["relabelled_negatives"] = {label: A.hide(((data.y[:, o] == 0) & data.inline).sum())
                                   for o, label in enumerate(LABELS)}
    out["definition"] = ("negatives with an inline addendum block counted as positives under every outcome: plain C1 "
                         "(R1) header on the raw text, or 'Addendum' + dash in the cleaned text (protocol 6g, T1)")
    return out


def s11_analysis(data: Data, n_boot: int, seed: int) -> dict:
    models = [data.final, "B3", B1]
    scores = {m: np.asarray(data.c3b_scores[m], dtype=np.float64)[:, None] for m in models}
    out = compare_analysis(data, models, data.c3b[:, None].astype(np.float64), scores, None, n_boot, seed,
                           [(data.final, B1), (data.final, "B3")])
    out["positives"] = A.hide(data.c3b.sum())
    out["definition"] = ("c3b = c1 and not announced and no comparison pending (protocol 6h); the selected model and "
                         "B3 use their c3 scores, B1 the exam rates of c3b learned on train")
    return out


def s10_analysis(data: Data, n_boot: int, seed: int) -> dict:
    """Net benefit per 100 reports at 1 to 20 % for every cost weight (point), the best capacity per weight, and the
    paired difference to B1 at 3 / 5 / 10 % with intervals."""
    models = [data.final, "B3", B1]
    caps = np.array(A.CURVE_CAPACITIES) / 100.0
    q = queues(data, models)

    def fn(w):
        tp = np.empty((len(models), len(LABELS), len(caps)))
        k = np.empty_like(tp)
        n = np.empty(len(LABELS))
        for i, m in enumerate(models):
            for o in range(len(LABELS)):
                c = q[(m, o)].counts(data.y[:, o], w, caps)
                tp[i, o], k[i, o], n[o] = c["tp"], c["k"], c["reports"]
        return {"tp": tp, "k": k, "n": n}

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    curves, best, paired = [], [], []
    for o, label in enumerate(LABELS):
        positives, reports = float(data.y[:, o].sum()), float(data.n)
        for wt in A.NB_WEIGHTS:
            nb = {m: A.net_benefit(point["tp"][i, o], point["k"][i, o], positives, reports, wt) for i, m in enumerate(models)}
            nb["random review"] = A.net_benefit_random(caps, positives, reports, wt)
            for c, cap in enumerate(A.CURVE_CAPACITIES):
                curves.append({"outcome": label, "cost_weight": wt, "capacity_%": cap,
                               **{f"net_benefit_{m}": round(float(v[c]), 4) for m, v in nb.items()}})
            best.append({"outcome": label, "cost_weight": wt,
                         "review_everything": round(A.net_benefit_all(positives, reports, wt), 4),
                         **{f"best_capacity_%_{m}": float(A.CURVE_CAPACITIES[int(np.argmax(v))]) for m, v in nb.items()},
                         **{f"best_net_benefit_{m}": round(float(np.max(v)), 4) for m, v in nb.items()}})
            for target in CAPACITIES:
                c = A.CURVE_CAPACITIES.index(int(round(100 * target)))
                i_f, i_b = models.index(data.final), models.index(B1)

                def nb_diff(tp, k, n):
                    return (A.net_benefit(tp[..., i_f, o, c], k[..., i_f, o, c], 0, n[..., o], wt)
                            - A.net_benefit(tp[..., i_b, o, c], k[..., i_b, o, c], 0, n[..., o], wt))
                paired.append({"outcome": label, "cost_weight": wt, "capacity_%": int(round(100 * target)),
                               "net_benefit_difference_" + f"{data.final} - {B1}":
                                   A.cell(nb_diff(point["tp"], point["k"], point["n"]),
                                          nb_diff(draws["tp"], draws["k"], draws["n"]), 4)})
    return {"definition": "net benefit = (TP - w x FP) / n x 100 per 100 reports; w = cost of one review without an "
                          "addendum relative to the benefit of one addendum found (Vickers and Elkin 2006)",
            "curves": curves, "best": best, "paired": paired}


def calibration_analysis(data: Data) -> dict:
    """Descriptive: isotonic regression fitted on train out-of-fold scores of the selected model, applied to the
    evaluation scores. The raw probability is the logistic output of the stacker (only for Stacking)."""
    from scipy.special import expit

    out = {"model": data.final, "fitted_on": "train out-of-fold scores (all five folds); no evaluation label is used",
           "per_outcome": []}
    for o, label in enumerate(LABELS):
        model = A.fit_isotonic(data.calibration["score"][:, o], data.calibration["y"][:, o])
        score = data.scores[data.final][:, o]
        calibrated = model.predict(score)
        entry = {"outcome": label, "calibrated": {**A.calibration_summary(calibrated, data.y[:, o]),
                                                  "reliability": A.reliability(calibrated, data.y[:, o]),
                                                  "queue": A.expected_in_queue(calibrated, data.y[:, o], score,
                                                                               data.tie_seed, CAPACITIES)}}
        if data.final == "Stacking":
            raw = expit(score)
            entry["raw_stacker_probability"] = {**A.calibration_summary(raw, data.y[:, o]),
                                                "reliability": A.reliability(raw, data.y[:, o])}
        out["per_outcome"].append(entry)
    return out


def threshold_analysis(data: Data, n_boot: int, seed: int) -> dict:
    """Protocol 6y D: review every report whose calibrated risk (isotonic, fitted on the train out-of-fold scores of
    the selected model) reaches a threshold. Descriptive; no threshold is chosen."""
    thresholds = A.RISK_THRESHOLDS
    preds = []
    for o in range(len(LABELS)):
        model = A.fit_isotonic(data.calibration["score"][:, o], data.calibration["y"][:, o])
        preds.append(model.predict(data.scores[data.final][:, o]))

    def fn(w):
        parts = [A.threshold_rates(preds[o], data.y[:, o], w, thresholds) for o in range(len(LABELS))]
        return {key: np.stack([p[key] for p in parts]) for key in ("share_reviewed", "recall", "precision")}

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    rows = []
    for o, label in enumerate(LABELS):
        for i, t in enumerate(thresholds):
            reviewed = float((preds[o] >= t).sum())
            rows.append({"outcome": label, "risk_threshold_%": round(100 * t, 1), "reports_reviewed": A.hide(reviewed),
                         **{f"{key}_%": A.cell(point[key][o, i], draws[key][:, o, i])
                            for key in ("share_reviewed", "recall", "precision")}})
    spread = []
    for group, column in S5_GROUPS.items():
        values = data.frame[column].astype(str).to_numpy()
        for level in sorted(set(values)):
            mask = values == level
            for o, label in enumerate(LABELS):
                for t in thresholds:
                    spread.append({"grouping": group, "level": level, "outcome": label,
                                   "risk_threshold_%": round(100 * t, 1), "reports": A.hide(mask.sum()),
                                   "share_reviewed_%": round(100 * float((preds[o][mask] >= t).mean()), 2)
                                   if mask.sum() >= A.MIN_CELL else A.SUPPRESSED})
    return {"model": data.final, "calibration": "isotonic regression on the train out-of-fold scores of the model",
            "reading": "an operating rule, not a validated rule; each threshold corresponds to some review share",
            "rows": rows, "share_reviewed_by_level": spread}


def types_analysis(data: Data, models: list, n_boot: int, seed: int) -> dict:
    """Protocol 6y C: recall per WP0 primary type, and the exploratory outcome error-type addenda (narrow)."""
    types = data.types
    y_ref = data.y[:, 0]
    rows = []
    for m in models:
        q = A.Queue(data.scores[m][:, 0], data.tie_seed)
        for t in sorted(set(types[y_ref == 1])):
            y_t = ((types == t) & (y_ref == 1)).astype(np.float64)
            c = q.counts(y_t, np.ones(data.n), CAPACITIES)
            for k, f in enumerate(CAPACITIES):
                found, n = float(c["tp"][k]), float(c["positives"])
                hidden = any(0 < round(v) < A.MIN_CELL for v in (found, n - found))
                rows.append({"model": m, "type": t, "capacity_%": int(round(100 * f)), "positives": A.hide(n),
                             "found": A.SUPPRESSED if hidden else A.hide(found),
                             "recall_in_type_%": A.SUPPRESSED if hidden else round(100 * found / n, 2)})
    narrow = (np.isin(types, NARROW_TYPES) & (y_ref == 1)).astype(np.float64)
    queues_ref = {m: A.Queue(data.scores[m][:, 0], data.tie_seed) for m in models}

    def fn(w):
        rec = np.empty((len(models), len(CAPACITIES)))
        for i, m in enumerate(models):
            rec[i] = A.rates(queues_ref[m].counts(narrow, w, CAPACITIES))["recall"]
        return {"recall": rec}

    point, draws = A.bootstrap(fn, data.subject_code, n_boot, seed)
    narrow_rows = [{"model": m, "capacity_%": int(round(100 * f)), "positives": A.hide(narrow.sum()),
                    "recall_%": A.cell(point["recall"][i, k], draws["recall"][:, i, k])}
                   for i, m in enumerate(models) for k, f in enumerate(CAPACITIES)]
    return {"scores": "reference-trained scores of every model", "types_version": data.types_version,
            "narrow_definition": "linked addendum whose primary type is " + ", ".join(NARROW_TYPES),
            "status": "exploratory; never decisive; describes how well a queue finds this type",
            "per_type": rows, "error_type_narrow": narrow_rows}


def run_all(data: Data, candidates: list, n_boot: int, seed: int, log=print, extras: bool = False) -> dict:
    t0 = time.time()
    models = [data.final] + [c for c in candidates if c != data.final] + [DESCRIPTIVE_FUSION, B1]
    models = [m for m in models if m in data.scores]
    payload = {}
    steps = (("main", lambda: main_analysis(data, models, n_boot, seed)),
             ("curves", lambda: curve_analysis(data, [m for m in models if m != DESCRIPTIVE_FUSION], n_boot, seed)),
             ("fairness", lambda: group_analysis(data, [data.final, "B3", B1], FAIRNESS_GROUPS,
                                                 {"all reports": None,
                                                  "reports with a linked stay": data.frame["has_linked_stay"].to_numpy() == 1},
                                                 n_boot, seed)),
             ("S5_A_period_and_modality", lambda: group_analysis(data, [data.final, "B3", B1], S5_GROUPS,
                                                                 {"all reports": None}, n_boot, seed)),
             ("S6_short_reports_excluded", lambda: s6_analysis(data, n_boot, seed)),
             ("S7_label_noise", lambda: s7_analysis(data, n_boot, seed)),
             ("S11_c3b", lambda: s11_analysis(data, n_boot, seed)),
             ("S10_decision_curve", lambda: s10_analysis(data, n_boot, seed)),
             ("calibration", lambda: calibration_analysis(data)))
    if extras:
        steps += (("threshold_rule_6y_D", lambda: threshold_analysis(data, n_boot, seed)),
                  ("addendum_types_6y_C", lambda: types_analysis(data, [m for m in models if m != DESCRIPTIVE_FUSION],
                                                                 n_boot, seed)))
    for name, step in steps:
        ts = time.time()
        payload[name] = step()
        log(f"{name}: done in {(time.time() - ts) / 60:.1f} min")
    log(f"all analyses in {(time.time() - t0) / 60:.1f} min")
    return payload


# ---------------------------------------------------------------- data (labels are read here only)

def labelled_frame(processed: Path, split: str):
    """Reports of one split (addendum-only excluded) with labels, exam, modality, period, short flag and markers."""
    import pandas as pd
    from addenda.models import data as D

    f = D.files(processed)
    ds = D.read(f["dataset"], ["note_id", "subject_id", "has_addendum", "has_unplanned_addendum", "main_exam_name",
                               "modality_group", "anchor_year_group", "short_report"])
    sp = D.read(f["split"], ["subject_id", "split"])
    clean = D.read(f["clean"], ["note_id", "addendum_only_report"])
    c3 = D.read(f["c3"], ["note_id", "has_unannounced_unplanned_addendum"])
    tf = D.read(f["text_feat"], ["note_id", "marker_announced", "marker_comparison_pending"])
    ds["subject_id"], sp["subject_id"] = ds["subject_id"].astype(str), sp["subject_id"].astype(str)
    df = ds.merge(sp, on="subject_id", how="left", validate="many_to_one")
    df = df[df["split"] == split].drop(columns="split")
    for part in (clean, c3, tf):
        df = df.merge(part, on="note_id", how="left", validate="one_to_one")
    df = df[df["addendum_only_report"] == 0].drop(columns="addendum_only_report")
    df["note_id"] = df["note_id"].astype(str)
    for column in OUTCOME_COLUMNS.values():
        if not df[column].isin([0, 1]).all():
            raise SystemExit(f"{column} is not binary in {split}")
    return df.reset_index(drop=True)


def with_groups(processed: Path, frame):
    from addenda.models import data as D

    groups = D.read(processed / "fairness_groups.parquet",
                    ["note_id"] + list(FAIRNESS_GROUPS.values()) + ["has_linked_stay"])
    groups["note_id"] = groups["note_id"].astype(str)
    out = frame.merge(groups, on="note_id", how="left", validate="one_to_one")
    if out[list(FAIRNESS_GROUPS.values()) + ["has_linked_stay"]].isna().any().any():
        raise SystemExit("some reports have no fairness group")
    return out


def inline_flags(processed: Path, note_ids: np.ndarray) -> np.ndarray:
    """S7 flag per report: plain C1 header on the raw text, or tier T1 on the cleaned text. Text is never stored."""
    from addenda.models import data as D
    from addenda.text import find_addendum_cut_position, normalize_unicode_whitespace

    leak = load_module("leak_check_c1", REPO_ROOT / "tools" / "leak_check_c1.py")
    f = D.files(processed)
    flag = np.zeros(len(note_ids), dtype=bool)
    every = np.ones(len(note_ids), dtype=bool)
    raw = D.TextReader(f["dataset"], note_ids, "text", S.B3_BATCH)
    for pos, texts in raw.batches(every):
        flag[pos] |= [find_addendum_cut_position(normalize_unicode_whitespace(t), "R1") is not None for t in texts]
    clean = D.TextReader(f["clean"], note_ids, S.B3_TEXT_COLUMN, S.B3_BATCH)
    for pos, texts in clean.batches(every):
        flag[pos] |= [bool(leak.T1_RE.search(t)) for t in texts]
    return flag


def b1_scores(train, target) -> np.ndarray:
    """B1 on the evaluation split: smoothed exam rates learned on ``train`` (P7), columns reference, c1, c3, c3b."""
    from addenda.models.design import as_category, smoothed_rate
    from addenda.models.markers import c3b_labels

    train = train.copy()
    train["c3b"] = c3b_labels(train)
    exam_fit, exam_target = as_category(train["main_exam_name"]), as_category(target["main_exam_name"])
    columns = list(OUTCOME_COLUMNS.values()) + ["c3b"]
    return np.column_stack([smoothed_rate(exam_fit, train[c], exam_target) for c in columns])


def train_oof(processed: Path) -> tuple:
    """Train out-of-fold scores of B3, GBM+text, ENC and Stacking per fold, as scripts/20 --dry-run."""
    diag = load_module("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    stack_tool = load_module("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")
    bc, ft = diag.load_tools()
    cohort = ft.Cohort(processed, debug=False)
    b3 = bc.scores_from_npz(processed / "model_runs" / diag.B3_RUN, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    gbm = bc.scores_from_npz(processed / "model_runs" / diag.GT_RUN, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    _, enc_files = diag.encoder_names(V20.TRAIN_ENC_KEY)
    enc = diag.encoder_scores([processed / "scores" / enc_files.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    lengths = diag.token_lengths(processed, cohort, ft, processed / "diagnostics")
    stack, _ = stack_tool.stacked_scores(cohort, b3, enc, lengths > ft.MAX_LENGTH - 2, ft.N_FOLDS)
    return cohort, {"B3": b3, "GBM+text": gbm, "ENC": enc, "Stacking": stack}, ft.N_FOLDS


def pooled(per_fold: dict, cohort, folds) -> tuple[np.ndarray, np.ndarray]:
    """Scores and labels of the given folds, stacked."""
    s, y = [], []
    for f in folds:
        s.append(per_fold[f])
        y.append(cohort.y[np.flatnonzero(cohort.fold == f)])
    return np.vstack(s), np.vstack(y).astype(np.float64)


def evaluation_scores(processed: Path, split: str) -> tuple[dict, np.ndarray]:
    import pandas as pd

    scores, ids = {}, None
    for c in V20.CANDIDATES:
        path = processed / "scores" / c["file"].replace("_validation.parquet", f"_{split}.parquet")
        if not path.is_file():
            raise SystemExit(f"{path.name} is missing in {processed / 'scores'}")
        table = pd.read_parquet(path)
        note = table["note_id"].astype(str).to_numpy()
        if ids is None:
            ids = note
        elif not np.array_equal(ids, note):
            raise SystemExit(f"{c['name']}: reports or their order differ")
        if "split" in table.columns and set(table["split"].astype(str)) != {split}:
            raise SystemExit(f"{c['name']}: the split column is not '{split}' for every report")
        values = table[V20.SCORE_COLUMNS].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise SystemExit(f"{c['name']}: null or non-finite scores")
        scores[c["name"]] = values
    return scores, ids


def build_data(processed: Path, split: str, final: str, calibration_folds=None, eval_fold=None, log=print) -> Data:
    """Data for the evaluation split (validation or test), or for train fold ``eval_fold`` in the dry run."""
    from addenda.models.markers import c3b_labels

    cohort, train_scores, n_folds = train_oof(processed)
    log(f"train out-of-fold scores loaded ({cohort.n:,} reports)")
    train = labelled_frame(processed, "train")
    if eval_fold is None:
        scores, ids = evaluation_scores(processed, split)
        frame = labelled_frame(processed, split)
        b1_train = train
        cal_folds = range(n_folds)
    else:
        members = np.flatnonzero(cohort.fold == eval_fold)
        ids = cohort.note_id[members]
        scores = {name: per_fold[eval_fold] for name, per_fold in train_scores.items()}
        frame = train
        fold_of = dict(zip(cohort.note_id, cohort.fold))
        b1_train = train[train["note_id"].map(fold_of) != eval_fold]
        cal_folds = [f for f in range(n_folds) if f != eval_fold]
    frame = frame.set_index("note_id")
    if not set(ids) <= set(frame.index):
        raise SystemExit("the evaluation reports are not all in the labelled frame")
    frame = with_groups(processed, frame.loc[ids].reset_index())
    if len(frame) != len(ids):
        raise SystemExit("the evaluation frame does not match the score files")
    y = frame[list(OUTCOME_COLUMNS.values())].to_numpy(dtype=np.float64)
    b1 = b1_scores(b1_train, frame)
    scores[B1] = b1[:, :3]
    scores[DESCRIPTIVE_FUSION] = V20.rank_fusion(scores["B3"], scores["ENC"])
    c3b = c3b_labels(frame)
    c3b_scores = {m: scores[m][:, 2] for m in scores if m != B1}
    c3b_scores[B1] = b1[:, 3]
    log("labels, groups and B1 ready; reading text for the S7 flag")
    inline = inline_flags(processed, ids)
    cal_score, cal_y = pooled(train_scores[final], cohort, cal_folds)
    subject_code = frame["subject_id"].factorize()[0]
    return Data(scores, y, c3b, c3b_scores, subject_code, frame, inline, {"score": cal_score, "y": cal_y}, final, S.SEED)


# ---------------------------------------------------------------- modes

def attach_types(processed: Path, data: Data, log=print) -> None:
    """Primary WP0 type of every positive of the evaluation split (negatives: "none"); addendum text only in memory."""
    wp0 = load_module("wp0_addendum_types", REPO_ROOT / "tools" / "wp0_addendum_types.py")
    from addenda import addendum_types as AT

    ids = data.frame["note_id"].astype(str).to_numpy()
    positives = set(ids[data.y[:, 0] == 1])
    typed = wp0.load_types(processed, positives, refresh=False, debug=True, log=log)
    lookup = dict(zip(typed["note_id"].astype(str), typed["primary_type"]))
    data.types = np.array([lookup.get(i, "none") if y == 1 else "none" for i, y in zip(ids, data.y[:, 0])], dtype=object)
    data.types_version = AT.TYPES_VERSION
    untyped = int(sum(1 for i, y in zip(ids, data.y[:, 0]) if y == 1 and i not in lookup))
    if untyped:
        raise SystemExit(f"{A.hide(untyped)} positives have no addendum type (no addendum text?)")


def extras_committed() -> bool:
    text = subprocess.run(["git", "show", f"HEAD:{V20.PROTOCOL_FILE}"], cwd=REPO_ROOT, capture_output=True,
                          text=True, encoding="utf-8").stdout
    return AMENDMENT_6Y in text


def amendment_committed() -> bool:
    text = subprocess.run(["git", "show", f"HEAD:{V20.PROTOCOL_FILE}"], cwd=REPO_ROOT, capture_output=True,
                          text=True, encoding="utf-8").stdout
    return AMENDMENT_MARKER in text


def mode_dry_run(processed: Path) -> int:
    data = build_data(processed, "train", "Stacking", eval_fold=0)
    print(f"dry run on train fold 0: {data.n:,} reports, {int(data.subject_code.max()) + 1:,} patients")
    attach_types(processed, data)
    payload = run_all(data, [c["name"] for c in V20.CANDIDATES], DRY_BOOT, S.SEED, extras=True)
    json.dumps(payload, default=float)
    main = {(r["model"], r["outcome"], r["capacity_%"]): r["recall_%"] for r in payload["main"]["rows"]}
    print(f"check: Stacking recall at 3 %, reference, on fold 0 = {main[('Stacking', 'reference', 3)][0]} %")
    print("Dry run on train labels only: nothing written. Nothing about individual reports was printed.")
    return 0


def mode_evaluate(args, processed: Path) -> int:
    from addenda.models import results as R

    if args.split == "validation":
        round_file = V20.round_path(args.round)
        if not round_file.is_file():
            sys.exit(f"{round_file.name} does not exist: the analyses describe the model selected in a logged round.")
        final = json.loads(round_file.read_text(encoding="utf-8"))["fairness_guard"]["decision"]["final"]
        out = REPO_ROOT / "results" / "validation" / f"validation_analyses_round{args.round}.json"
    else:
        closure = V20.closure_path()
        if not closure.is_file():
            sys.exit("The validation is not closed: the test is run only after closure (protocol 6u).")
        final = json.loads(closure.read_text(encoding="utf-8"))["final_decision"]["final"]
        out = REPO_ROOT / "results" / "test" / "test_analyses.json"
    if out.exists():
        sys.exit(f"{out.name} exists already; it is never overwritten.")
    if not amendment_committed():
        sys.exit("Stopped: amendment 1.8w (protocol section 6v) is not in the committed protocol.")
    extras = args.split == "test"
    if extras and not extras_committed():
        sys.exit("Stopped: amendment 1.9c (protocol section 6y) is not in the committed protocol.")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/21_validation_analyses.py", SCRIPT_VERSION)
    R.assert_full_run_allowed(prov)
    data = build_data(processed, args.split, final)
    print(f"{args.split}: {data.n:,} reports, final model {final}")
    if extras:
        attach_types(processed, data)
    payload = run_all(data, [c["name"] for c in V20.CANDIDATES], S.N_BOOT, S.SEED, extras=extras)
    payload = {"split": args.split, "round": args.round if args.split == "validation" else None, "final_model": final,
               "descriptive_only": True,
               "evaluation_set": {"reports": data.n, "patients": int(data.subject_code.max()) + 1,
                                  "positives": {label: A.hide(data.y[:, o].sum()) for o, label in enumerate(LABELS)}},
               "capacity_roles": CAPACITY_ROLES,
               "design": {"tie_seed": S.SEED, "bootstrap_seed": S.SEED, "n_boot": S.N_BOOT,
                          "groups_not_reported_below_positives": A.REPORT_MIN_POSITIVES,
                          "groups_interpreted_from_positives": A.INTERPRET_MIN_POSITIVES,
                          "cost_weights": list(A.NB_WEIGHTS), "b1": "smoothed exam rates (m = 20) learned on all of train"},
               **payload}
    path = R.write_results(out, payload, prov=prov, settings=S.settings_dict(),
                           data_versions={"scores": {c["name"]: c["file"] for c in V20.CANDIDATES}},
                           fold_hash=S.EXPECTED_FOLD_HASH_PREFIX, debug=False, overwrite=False)
    print(f"written: {path}")
    print("Review the JSON and run tests/test_results_no_small_cells.py before committing it.")
    print("Nothing about individual reports was printed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="train fold 0 only, 20 draws, writes nothing")
    mode.add_argument("--split", choices=["validation", "test"], help="the real descriptive run on this split")
    ap.add_argument("--round", type=int, default=None, help="validation round whose selected model is described")
    args = ap.parse_args()
    if args.split == "validation" and args.round is None:
        ap.error("--split validation needs --round")
    if args.split == "test" and args.round is not None:
        ap.error("--round only with --split validation")
    from addenda.config import load_config

    processed = Path(load_config().processed)
    return mode_dry_run(processed) if args.dry_run else mode_evaluate(args, processed)


if __name__ == "__main__":
    sys.exit(main())
