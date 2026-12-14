#!/usr/bin/env python3
"""Stacked fusion of B3 and ENC on the train CV (protocol section 6r). No base model is trained.

One variant, no tuning (fixed in the protocol before this tool was written):
  - inputs per report and outcome: x_B3 and x_ENC, the within-fold rank percentile of each score,
    u = (average rank - 0.5) / n, transformed to -ln(1 - u), so that the top of the queue is spread out;
    t = 1 if the report has more than 510 tokens (as in section 6i), else 0; and t * x_B3, t * x_ENC;
  - model: logistic regression with intercept on these five inputs, L2 with C = 1,000 (effectively unregularised),
    L-BFGS, no class weights, one model per outcome;
  - cross-fitting: for outer fold k the model is fitted on the reports of the other four folds, with their
    out-of-fold scores and labels, and scores fold k. No label of fold k enters the fit;
  - queue, recall and patient bootstrap as for every model (scripts/14 `components`).

Comparison (paired, same draws): Stacking - ENC, Stacking - Fusion 50/50, Stacking - B3, Stacking - GBM+text, at
3 / 5 / 10 % and the three outcomes. The fitted coefficients per fold and outcome are reported.

Decision (protocol 6r, section 3, P4), written into the output:
  - kept as a FUS candidate only if Stacking - ENC at 3 %, reference, has a 95 % CI entirely above 0;
  - replaces the 50/50 fusion as the reported fusion only if Stacking - Fusion 50/50 at 3 %, reference, has a 95 %
    CI entirely above 0.

Known limitation (protocol 6r): the out-of-fold scores of the four training folds come from base models trained with
fold k in their training data, so the fitted weights may be slightly optimistic for fold k.

Everything is read and checked with the functions of tools/encoder_diagnostics.py (scores, token lengths, components)
and tools/bootstrap_components.py (reproduction checks, paired summaries). Checks before any result (the run stops if
one fails): cohort and hashes; B3 and GBM+text reproduce their committed results within 0.01 points; ENC reproduces
the components of its run exactly; all components line up.

The real run stops unless this tool, tools/encoder_diagnostics.py, tools/bootstrap_components.py and scripts/14 are
committed and unchanged and the committed protocol contains section 6r. --debug uses 50 bootstrap draws, skips that
guard and writes nothing.

Usage (repository root, encoder environment):
    python tools/fusion_stacking.py --debug        # quick check, about 2 min, writes nothing
    python tools/fusion_stacking.py                # real run, about 15 min, no GPU
    python tools/fusion_stacking.py --base-model modernbert --enc-key <ModernBERT run key> --ref-base-model radbert [--debug]
        protocol 6x B: Stacking (B3 + ModernBERT) against Stacking (B3 + RadBERT), each with its own truncation flag;
        ENC reported descriptively; decision as in 6w.
    python tools/fusion_stacking.py --stack3 [--third modernbert] [--debug]
        protocol 6x A: Stacking (B3 + RadBERT + ENC) against Stacking (B3 + RadBERT), same frozen design with one more
        input, truncation flag of the RadBERT tokenizer; decision as in 6w. About 20 min, no GPU.
    python tools/fusion_stacking.py --with-b1 [--base-model <model> --enc-key <key>] [--debug]
        protocol 6y B: the stacking in force (B3 + encoder, frozen design of 6r) against the same stacking with one more
        input, x_B1 (out-of-fold exam rate, rank percentile, no truncation interaction); decision as in 6w. Default
        encoder: RadBERT (run db82039a5c32). About 20 min, no GPU.
    python tools/fusion_stacking.py --base-model radbert --enc-key <key of the RadBERT run> [--debug]
        protocol 6w: Stacking (B3 + RadBERT) against Stacking (B3 + ENC), each with the truncation flag of its own
        tokenizer; decision at recall at 10 % (+1 point, CI above 0, 2 of 3 outcomes). Without --base-model nothing
        changes.

Privacy: reads local scores, labels and token lengths; prints and writes aggregates only (rates, differences and
model coefficients). The JSON goes to <processed>/diagnostics/ (local, not committed); it can be copied to results/
only after review and tests/test_results_no_small_cells.py.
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

TOOL_VERSION = "0.4.1"
PROTOCOL = "docs/modelling_protocol.md"
PROTOCOL_SECTION = "## 6r."
ENC_KEY = "76a8a3eee794"             # ENC with --pos-repeat 2 (protocol 6i-c)
C_VALUE = 1000.0                     # protocol 6r: effectively unregularised
FEATURES = ("x_B3", "x_ENC", "truncated", "truncated * x_B3", "truncated * x_ENC")
DEBUG_N_BOOT = 50
DEFAULT_BASE = "bioclinicalbert"     # scripts/14: the base model of ENC
BASE_LABELS = {"radbert": "RadBERT", "modernbert": "ModernBERT"}
STACKING_ENC_REFERENCE = {3: 45.95, 5: 51.54, 10: 61.09}   # protocol 6r result, recall %, reference outcome
DECISION_6W = {"capacity_%": 10, "min_points": 1.0, "min_outcomes": 2}
RADBERT_KEY = "db82039a5c32"         # RadBERT CV run (protocol 6w, encoder in force)
STACKING_RADBERT_REFERENCE = {3: 47.00, 5: 52.82, 10: 62.34}   # protocol 6w result, recall %, reference outcome
FEATURES_6X = ("x_B3", "x_RadBERT", "x_ENC", "truncated", "truncated * x_B3", "truncated * x_RadBERT",
               "truncated * x_ENC")    # protocol 6x A: the frozen design of 6r with one more encoder input
FEATURES_6Y = ("x_B3", "x_encoder", "x_B1", "truncated", "truncated * x_B3", "truncated * x_encoder")
MODERNBERT_KEY = "1a068e2da9e4"        # protocol 6x B: ModernBERT CV run (not accepted)


def features_6x(third: str = "ENC") -> tuple:
    """Feature names of the three-input design (6x A with ENC, 6x E with ModernBERT)."""
    return tuple(f.replace("ENC", third) for f in FEATURES_6X)


def load_diag():
    spec = importlib.util.spec_from_file_location("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- building blocks (tested on synthetic data)

def rank_feature(scores: np.ndarray) -> np.ndarray:
    """-ln(1 - u), u = (average rank - 0.5) / n within the array, per column. Higher score, higher value."""
    from scipy.stats import rankdata

    scores = np.asarray(scores, dtype=np.float64)
    u = (rankdata(scores, axis=0) - 0.5) / scores.shape[0]
    return -np.log1p(-u)


def design(x_b3: np.ndarray, x_enc: np.ndarray, truncated: np.ndarray) -> np.ndarray:
    """The five inputs of protocol 6r, in the order of FEATURES."""
    t = np.asarray(truncated, dtype=np.float64)
    return np.column_stack([x_b3, x_enc, t, t * x_b3, t * x_enc])


def design_multi(xs: list, truncated: np.ndarray) -> np.ndarray:
    """6r design with any number of score inputs: x_1 .. x_m, t, t * x_1 .. t * x_m. With [x_B3, x_ENC] it equals
    ``design`` (protocol 6x A uses [x_B3, x_RadBERT, x_ENC], see FEATURES_6X)."""
    t = np.asarray(truncated, dtype=np.float64)
    return np.column_stack(list(xs) + [t] + [t * x for x in xs])


def design_b1(x_b3: np.ndarray, x_enc: np.ndarray, x_b1: np.ndarray, truncated: np.ndarray) -> np.ndarray:
    """Protocol 6y B: the inputs of 6r plus x_B1, without an interaction of x_B1 with the truncation flag."""
    t = np.asarray(truncated, dtype=np.float64)
    return np.column_stack([x_b3, x_enc, x_b1, t, t * x_b3, t * x_enc])


def b1_out_of_fold(exam: np.ndarray, y: np.ndarray, fold: np.ndarray, n_folds: int = 5) -> dict:
    """B1 (protocol P7): smoothed exam rate per outcome, learned on the other folds only; {fold: (n_fold, outcomes)}."""
    import pandas as pd
    from addenda.models.design import as_category, smoothed_rate

    exam = as_category(pd.Series(exam))
    out = {}
    for k in range(n_folds):
        test, train = fold == k, fold != k
        out[k] = np.column_stack([smoothed_rate(exam[train].reset_index(drop=True),
                                                pd.Series(y[train, j]),
                                                exam[test].reset_index(drop=True))
                                  for j in range(y.shape[1])])
    return out


def stacked_scores_b1(cohort, b3: dict, enc: dict, b1: dict, truncated: np.ndarray, n_folds: int = 5,
                      c: float = C_VALUE):
    """As ``stacked_scores`` with the design of protocol 6y B (``design_b1``)."""
    n_out = cohort.y.shape[1]
    members = {f: np.flatnonzero(cohort.fold == f) for f in range(n_folds)}
    xb = {f: rank_feature(b3[f]) for f in range(n_folds)}
    xe = {f: rank_feature(enc[f]) for f in range(n_folds)}
    x1 = {f: rank_feature(b1[f]) for f in range(n_folds)}
    out = {f: np.empty((len(members[f]), n_out)) for f in range(n_folds)}
    rows = []
    for k in range(n_folds):
        others = [f for f in range(n_folds) if f != k]
        for j in range(n_out):
            X = np.vstack([design_b1(xb[f][:, j], xe[f][:, j], x1[f][:, j], truncated[members[f]]) for f in others])
            y = np.concatenate([cohort.y[members[f], j] for f in others])
            intercept, w = fit_logistic(X, y, c)
            out[k][:, j] = design_b1(xb[k][:, j], xe[k][:, j], x1[k][:, j], truncated[members[k]]) @ w + intercept
            rows.append((k, j, intercept, w))
    return out, rows


def fit_logistic(X: np.ndarray, y: np.ndarray, c: float = C_VALUE) -> tuple[float, np.ndarray]:
    """Logistic regression with intercept, L2 penalty on the coefficients only (not the intercept), L-BFGS.
    Minimises sum(log-loss) + ||w||^2 / (2 c), the objective of scikit-learn's LogisticRegression(C=c)."""
    from scipy.optimize import minimize
    from scipy.special import expit

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    if not (np.isfinite(X).all() and set(np.unique(y)) <= {0.0, 1.0}) or y.sum() == 0 or y.sum() == n:
        sys.exit("fit_logistic: inputs not finite, labels not 0/1, or only one class.")
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0

    def objective(beta):                 # in the original scale of X; only the optimiser's variables are rescaled
        w = beta[1:] / scale
        b = beta[0] - mean @ w
        z = X @ w + b
        loss = np.sum(np.logaddexp(0.0, z) - y * z) + w @ w / (2 * c)
        resid = expit(z) - y
        grad_w = X.T @ resid + w / c
        grad_b = resid.sum()
        return loss / n, np.concatenate([[grad_b], (grad_w - mean * grad_b) / scale]) / n

    start = np.zeros(p + 1)
    start[0] = np.log(y.mean() / (1 - y.mean()))
    res = minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-9})
    if not res.success and "CONVERGENCE" not in str(res.message).upper():
        sys.exit(f"fit_logistic did not converge: {res.message}")
    w = res.x[1:] / scale
    return float(res.x[0] - mean @ w), w


def stacked_scores(cohort, b3: dict, enc: dict, truncated: np.ndarray, n_folds: int = 5, c: float = C_VALUE):
    """Cross-fitted stacking scores per fold ({fold: (n_fold, outcomes)}) and one coefficient row per fold and outcome.
    The rank features are computed within each fold; the model of fold k never sees a report or label of fold k."""
    n_out = cohort.y.shape[1]
    members = {f: np.flatnonzero(cohort.fold == f) for f in range(n_folds)}
    xb = {f: rank_feature(b3[f]) for f in range(n_folds)}
    xe = {f: rank_feature(enc[f]) for f in range(n_folds)}
    out = {f: np.empty((len(members[f]), n_out)) for f in range(n_folds)}
    rows = []
    for k in range(n_folds):
        others = [f for f in range(n_folds) if f != k]
        for j in range(n_out):
            X = np.vstack([design(xb[f][:, j], xe[f][:, j], truncated[members[f]]) for f in others])
            y = np.concatenate([cohort.y[members[f], j] for f in others])
            intercept, w = fit_logistic(X, y, c)
            out[k][:, j] = design(xb[k][:, j], xe[k][:, j], truncated[members[k]]) @ w + intercept
            rows.append((k, j, intercept, w))
    return out, rows


def stacked_scores_multi(cohort, inputs: list, truncated: np.ndarray, n_folds: int = 5, c: float = C_VALUE):
    """As ``stacked_scores`` with any number of score inputs ({fold: (n_fold, outcomes)} each, B3 first): rank
    features within each fold, fitted on the four other folds, scores the held-out fold."""
    n_out = cohort.y.shape[1]
    members = {f: np.flatnonzero(cohort.fold == f) for f in range(n_folds)}
    xs = [{f: rank_feature(scores[f]) for f in range(n_folds)} for scores in inputs]
    out = {f: np.empty((len(members[f]), n_out)) for f in range(n_folds)}
    rows = []
    for k in range(n_folds):
        others = [f for f in range(n_folds) if f != k]
        for j in range(n_out):
            X = np.vstack([design_multi([x[f][:, j] for x in xs], truncated[members[f]]) for f in others])
            y = np.concatenate([cohort.y[members[f], j] for f in others])
            intercept, w = fit_logistic(X, y, c)
            out[k][:, j] = design_multi([x[k][:, j] for x in xs], truncated[members[k]]) @ w + intercept
            rows.append((k, j, intercept, w))
    return out, rows


def decision_cell(paired: list, pair: str, outcome: str = "reference", capacity: int = 3):
    """[estimate, ci_low, ci_high] of one paired row, and whether its interval lies entirely above 0."""
    row = next(r for r in paired if r["pair"] == pair and r["outcome"] == outcome and r["capacity_%"] == capacity)
    cell = row["recall_%_difference"]
    return cell, (not isinstance(cell, str)) and cell[1] > 0


def decision_6w(paired: list, pair: str, labels) -> dict:
    """Protocol 6w: the replacement encoder is accepted if its stacking beats the stacking with ENC at recall at 10 %
    by at least 1 point with the paired 95 % CI above 0 in at least 2 of the 3 outcomes."""
    cells, passed = {}, []
    for outcome in labels:
        row = next(r for r in paired if r["pair"] == pair and r["outcome"] == outcome
                   and r["capacity_%"] == DECISION_6W["capacity_%"])
        cell = row["recall_%_difference"]
        ok = (not isinstance(cell, str)) and cell[0] >= DECISION_6W["min_points"] and cell[1] > 0
        cells[outcome] = cell
        passed.append(bool(ok))
    return {"metric": "recall at 10 %, three outcomes (protocol 6w)", "pair": pair, "cells": cells,
            "outcomes with at least +1 point and CI above 0": int(sum(passed)),
            "accepted (at least 2 of 3)": sum(passed) >= DECISION_6W["min_outcomes"]}


# ---------------------------------------------------------------- main

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    files = ["tools/fusion_stacking.py", "tools/encoder_diagnostics.py", "tools/bootstrap_components.py",
             "scripts/14_encoder_finetune.py"]
    return {"tool_version": TOOL_VERSION, "code_commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_committed_and_unchanged": all(git("ls-files", f) for f in files)
            and git("status", "--porcelain", "--", *files) == "",
            "protocol_6r_committed": PROTOCOL_SECTION in git("show", f"HEAD:{PROTOCOL}"),
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def reference_run(args) -> tuple:
    """(base model, run key, label) of the reference stacking: ENC by default (6w), RadBERT for 6x B."""
    ref_base = args.ref_base_model
    if ref_base == DEFAULT_BASE:
        return DEFAULT_BASE, args.ref_enc_key or ENC_KEY, "ENC"
    key = args.ref_enc_key or (RADBERT_KEY if ref_base == "radbert" else None)
    if key is None:
        sys.exit(f"--ref-base-model {ref_base} needs --ref-enc-key (the key of its CV run).")
    return ref_base, key, BASE_LABELS.get(ref_base, ref_base)


def run_6w(args) -> int:
    """Protocol 6w / 6x B: stacking with a new encoder against the stacking with the reference encoder (ENC for 6w,
    RadBERT for 6x B; same B3, frozen design of 6r). Each stacking uses the truncation flag of its own encoder."""
    ref_base, ref_key, ref_label = reference_run(args)
    if args.enc_key in (ENC_KEY, ref_key):
        sys.exit("--base-model needs --enc-key of the new encoder run, not the key of the reference encoder.")
    if args.base_model == ref_base:
        sys.exit("--base-model and --ref-base-model are the same.")
    prov = provenance()
    section = "## 6w." if ref_base == DEFAULT_BASE else "## 6x."
    prov[f"protocol_{section[3:-1]}_committed"] = section in git("show", f"HEAD:{PROTOCOL}")
    if not args.debug and not (prov["code_committed_and_unchanged"] and prov[f"protocol_{section[3:-1]}_committed"]):
        sys.exit(f"Stopped: commit the tools, scripts/14 and the protocol (with section {section[3:-1]}) before the real "
                 "run (design recorded before any result).")

    from addenda.config import load_config
    import pandas as pd

    diag = load_diag()
    bc, ft = diag.load_tools()
    if args.debug:
        ft.N_BOOT = DEBUG_N_BOOT
    name = BASE_LABELS.get(args.base_model, args.base_model)
    processed = Path(load_config().processed)
    out_dir = processed / "diagnostics"
    cohort = ft.Cohort(processed, debug=False)
    runs = {ref_label: diag.encoder_names(ref_key), name: diag.encoder_names(args.enc_key)}
    expected_base = {ref_label: None if ref_base == DEFAULT_BASE else ref_base, name: args.base_model}
    if ref_label != "ENC":                                    # ENC reported descriptively (6x B)
        runs["ENC"] = diag.encoder_names(ENC_KEY)
        expected_base["ENC"] = None
    for label, (run, pattern) in runs.items():
        for needed in [processed / "dev_checkpoints" / run] + [processed / "scores" / pattern.format(k=k) for k in range(5)]:
            if not needed.exists():
                sys.exit(f"{needed.name} is missing: the {label} run is not complete on this machine.")
        meta = json.loads((processed / "dev_checkpoints" / run / "fold0_meta.json").read_text())
        if meta["settings"].get("base_model") != expected_base[label]:
            sys.exit(f"{run} was not trained with the base model of {label}.")
        print(f"{label} run: {run}")
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")

    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    gt_dir = processed / "model_runs" / diag.GT_RUN
    bc.check_name_matches(gt_dir, cohort.fold_hash, cohort.order_hash)
    gt = bc.scores_from_npz(gt_dir, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    enc = {label: diag.encoder_scores([processed / "scores" / pattern.format(k=k) for k in range(5)], cohort, bc,
                                      ft.LABELS) for label, (_, pattern) in runs.items()}
    if ref_base != DEFAULT_BASE:
        ft.apply_options(base_model=ref_base)                                   # tokenizer of the reference encoder
    trunc = {ref_label: diag.token_lengths(processed, cohort, ft, out_dir) > ft.MAX_LENGTH - 2}
    trunc_text = {ref_label: f"more than {ft.MAX_LENGTH - 2} tokens, {ft.MODEL_NAME} revision {ft.MODEL_REVISION[:12]}"}
    ref_tokenizer = (ft.MODEL_NAME, ft.MODEL_REVISION)
    ft.apply_options(base_model=args.base_model)                                # tokenizer of the new encoder
    if (ft.MODEL_NAME, ft.MODEL_REVISION) == ref_tokenizer:
        sys.exit("The tokenizer did not change with --base-model.")
    trunc[name] = diag.token_lengths(processed, cohort, ft, out_dir) > ft.MAX_LENGTH - 2
    trunc_text[name] = f"more than {ft.MAX_LENGTH - 2} tokens, {ft.MODEL_NAME} revision {ft.MODEL_REVISION[:12]}"
    print("scores and token lengths read (each encoder with its own tokenizer)")

    stack = {label: stacked_scores(cohort, b3, enc[label], trunc[label], ft.N_FOLDS) for label in (ref_label, name)}
    print(f"stacking models fitted for {ref_label} and for {name} (5 folds x 3 outcomes each)")

    s_new, s_ref, f_new = f"Stacking ({name})", f"Stacking ({ref_label})", f"Fusion 50/50 ({name})"
    comps = {}
    rows = [(s_new, stack[name][0]), (s_ref, stack[ref_label][0]),
            (f_new, {f: diag.rank_fusion(b3[f], enc[name][f]) for f in range(5)})]
    rows += [(label, enc[label]) for label in runs] + [("B3", b3), ("GBM+text", gt)]
    for label, scores in rows:
        print(f"components: {label}")
        comps[label] = diag.fold_components(ft, cohort, scores)

    for label, file, model in (("B3", "baselines_cv.json", "B3 TF-IDF LR"), ("GBM+text", "gbm_text_cv.json", "GBM+text")):
        problems = bc.check_against_results(bc.pooled_rates(comps[label], ft.LABELS, ft.CAPACITIES),
                                            REPO_ROOT / "results" / "models" / file, model)
        if problems:
            sys.exit(f"{label} differs from {file}:\n  " + "\n  ".join(problems))
    print("check: B3 and GBM+text match their committed results within 0.01 points")
    keys = [k for k in bc.COMPONENT_KEYS if not (args.debug and k.startswith("boot_"))]
    for label, (run, _) in runs.items():
        for fold in range(5):
            with np.load(processed / "dev_checkpoints" / run / f"fold{fold}_components.npz", allow_pickle=False) as z:
                for key in keys:
                    if not np.allclose(z[key], comps[label][fold][key], rtol=0, atol=1e-9):
                        sys.exit(f"{label} fold {fold}: {key} differs from the run's components.")
    print("check: every encoder reproduces the components of its run")
    reference = STACKING_ENC_REFERENCE if ref_label == "ENC" else STACKING_RADBERT_REFERENCE if ref_base == "radbert" else None
    _, _, rec, _ = diag.pooled_recall(comps[s_ref])
    if reference is not None:
        for c, f in enumerate(ft.CAPACITIES):
            expected = reference[int(round(100 * f))]
            if abs(rec[0, c] - expected) > 0.01:
                sys.exit(f"{s_ref} at {f:.0%}, reference: {rec[0, c]:.2f} instead of {expected}.")
        print(f"check: {s_ref} reproduces its recorded result (reference, 3 / 5 / 10 %)")
    problems = bc.line_up_problems(comps)
    if problems:
        sys.exit("components do not line up: " + "; ".join(problems))
    print("check: components line up")

    recall, paired = bc.compare_rows({k: comps[k] for k in [s_new, s_ref, f_new] + list(runs) + ["B3", "GBM+text"]})
    _, paired_encoders = bc.compare_rows({k: comps[k] for k in [name] + [l for l in runs if l != name] + ["B3", "GBM+text"]})
    coefficients = [{"fold": k, "outcome": ft.LABELS[j], "intercept": round(b, 4),
                     **{f.replace("ENC", name): round(float(v), 4) for f, v in zip(FEATURES, w)}}
                    for k, j, b, w in stack[name][1]]
    truncation = {label: diag.describe_truncation(cohort, trunc[label], ft.LABELS) for label in (ref_label, name)}
    decision = decision_6w(paired, f"{s_new} - {s_ref}", ft.LABELS)
    if ref_label != "ENC":
        decision["metric"] = "recall at 10 %, three outcomes (protocol 6x B, rule of 6w)"

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    for title, rows_out in ([("recall", recall), (f"paired differences ({s_new} minus each)", paired),
                             (f"paired differences ({name} minus each; diagnostic)", paired_encoders),
                             (f"coefficients of {s_new}", coefficients)]
                            + [(f"truncation, {label} tokenizer", r) for label, r in truncation.items()]):
        print(f"\n== {title}")
        print(pd.DataFrame(rows_out).to_string(index=False))
    print(f"\n== decision (protocol {'6w' if ref_label == 'ENC' else '6x B'})")
    for k, v in decision.items():
        print(f"  {k}: {v}")

    if args.debug:
        print(f"\nDebug run ({DEBUG_N_BOOT} draws): nothing written; intervals are rough and no decision uses them.")
        print("Nothing about individual reports was printed.")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if ref_label == "ENC" else f"_vs_{ref_base}"
    path = out_dir / (f"fusion_stacking_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}_"
                      f"enc{args.enc_key}_{args.base_model}{suffix}.json")
    payload = {"provenance": prov, "protocol": "6w" if ref_label == "ENC" else "6x B",
               "inputs": {"B3": diag.B3_RUN, "GBM+text": diag.GT_RUN, **{label: run for label, (run, _) in runs.items()}},
               "settings": {"seed": ft.SEED, "n_boot": ft.N_BOOT, "capacities": list(ft.CAPACITIES),
                            "features": list(FEATURES), "design": "frozen design of protocol 6r",
                            "reference stacking": s_ref, "truncated": trunc_text,
                            "decision rule": DECISION_6W,
                            "limitation": "training-fold scores come from base models that saw the held-out fold"},
               "results": {"recall": recall, "paired differences": paired, "paired encoders": paired_encoders,
                           "coefficients": coefficients, "truncation": truncation, "decision": decision}}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten (local, not committed): {path}")
    print("Nothing about individual reports was printed.")
    return 0


THIRD_INPUTS = {"enc": ("ENC", None, ENC_KEY, "6x A"), "modernbert": ("ModernBERT", "modernbert", MODERNBERT_KEY, "6x E")}


def run_6x(args) -> int:
    """Protocol 6x A / 6x E: stacking of B3, RadBERT and a third encoder (ENC for 6x A, ModernBERT for 6x E; frozen
    design of 6r with one more input; truncation flag of the RadBERT tokenizer) against the stacking in force,
    B3 + RadBERT (6w). Same decision rule as 6w."""
    third, third_base, third_key, part = THIRD_INPUTS[args.third]
    prov = provenance()
    prov["protocol_6x_committed"] = "## 6x." in git("show", f"HEAD:{PROTOCOL}")
    prov[f"protocol_{part.replace(' ', '_')}_committed"] = part in git("show", f"HEAD:{PROTOCOL}")
    if not args.debug and not (prov["code_committed_and_unchanged"] and prov["protocol_6x_committed"]
                               and prov[f"protocol_{part.replace(' ', '_')}_committed"]):
        sys.exit(f"Stopped: commit the tools, scripts/14 and the protocol (with {part}) before the real run "
                 "(design recorded before any result).")

    from addenda.config import load_config
    import pandas as pd

    diag = load_diag()
    bc, ft = diag.load_tools()
    if args.debug:
        ft.N_BOOT = DEBUG_N_BOOT
    processed = Path(load_config().processed)
    out_dir = processed / "diagnostics"
    cohort = ft.Cohort(processed, debug=False)
    runs = {"RadBERT": diag.encoder_names(RADBERT_KEY), third: diag.encoder_names(third_key)}
    for label, (run, pattern) in runs.items():
        for needed in [processed / "dev_checkpoints" / run] + [processed / "scores" / pattern.format(k=k) for k in range(5)]:
            if not needed.exists():
                sys.exit(f"{needed.name} is missing: the {label} run is not complete on this machine.")
        print(f"{label} run: {run}")
    for label, expected in (("RadBERT", "radbert"), (third, third_base)):
        meta = json.loads((processed / "dev_checkpoints" / runs[label][0] / "fold0_meta.json").read_text())
        if meta["settings"].get("base_model") != expected:
            sys.exit(f"{runs[label][0]} does not have the base model of {label}.")
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")

    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    gt_dir = processed / "model_runs" / diag.GT_RUN
    bc.check_name_matches(gt_dir, cohort.fold_hash, cohort.order_hash)
    gt = bc.scores_from_npz(gt_dir, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    enc = {label: diag.encoder_scores([processed / "scores" / pattern.format(k=k) for k in range(5)], cohort, bc,
                                      ft.LABELS) for label, (_, pattern) in runs.items()}
    ft.apply_options(base_model="radbert")                                   # truncation flag of the encoder in force
    truncated = diag.token_lengths(processed, cohort, ft, out_dir) > ft.MAX_LENGTH - 2
    print(f"scores and token lengths read (truncation flag: {ft.MODEL_NAME}, more than {ft.MAX_LENGTH - 2} tokens)")

    s3, s2 = f"Stacking (B3+RadBERT+{third})", "Stacking (RadBERT)"
    stack3, coef_rows = stacked_scores_multi(cohort, [b3, enc["RadBERT"], enc[third]], truncated, ft.N_FOLDS)
    stack2, _ = stacked_scores(cohort, b3, enc["RadBERT"], truncated, ft.N_FOLDS)
    print(f"stacking models fitted: three inputs ({part}) and B3 + RadBERT (6w), 5 folds x 3 outcomes each")
    features = features_6x(third)

    comps = {}
    for label, scores in ((s3, stack3), (s2, stack2), ("RadBERT", enc["RadBERT"]), (third, enc[third]),
                          ("B3", b3), ("GBM+text", gt)):
        print(f"components: {label}")
        comps[label] = diag.fold_components(ft, cohort, scores)

    for label, file, model in (("B3", "baselines_cv.json", "B3 TF-IDF LR"), ("GBM+text", "gbm_text_cv.json", "GBM+text")):
        problems = bc.check_against_results(bc.pooled_rates(comps[label], ft.LABELS, ft.CAPACITIES),
                                            REPO_ROOT / "results" / "models" / file, model)
        if problems:
            sys.exit(f"{label} differs from {file}:\n  " + "\n  ".join(problems))
    print("check: B3 and GBM+text match their committed results within 0.01 points")
    keys = [k for k in bc.COMPONENT_KEYS if not (args.debug and k.startswith("boot_"))]
    for label, (run, _) in runs.items():
        for fold in range(5):
            with np.load(processed / "dev_checkpoints" / run / f"fold{fold}_components.npz", allow_pickle=False) as z:
                for key in keys:
                    if not np.allclose(z[key], comps[label][fold][key], rtol=0, atol=1e-9):
                        sys.exit(f"{label} fold {fold}: {key} differs from the run's components.")
    print(f"check: RadBERT and {third} reproduce the components of their runs")
    _, _, rec, _ = diag.pooled_recall(comps[s2])
    for c, f in enumerate(ft.CAPACITIES):
        expected = STACKING_RADBERT_REFERENCE[int(round(100 * f))]
        if abs(rec[0, c] - expected) > 0.01:
            sys.exit(f"Stacking (RadBERT) at {f:.0%}, reference: {rec[0, c]:.2f} instead of {expected} (protocol 6w).")
    print("check: Stacking (RadBERT) reproduces the 6w result (reference, 3 / 5 / 10 %)")
    problems = bc.line_up_problems(comps)
    if problems:
        sys.exit("components do not line up: " + "; ".join(problems))
    print("check: components line up")

    recall, paired = bc.compare_rows(comps)
    coefficients = [{"fold": k, "outcome": ft.LABELS[j], "intercept": round(b, 4),
                     **{f: round(float(v), 4) for f, v in zip(features, w)}} for k, j, b, w in coef_rows]
    decision = decision_6w(paired, f"{s3} - {s2}", ft.LABELS)
    decision["metric"] = f"recall at 10 %, three outcomes (protocol {part}, rule of 6w)"

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    for title, rows in (("recall", recall), (f"paired differences ({s3} minus each)", paired),
                        (f"coefficients of {s3}", coefficients)):
        print(f"\n== {title}")
        print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n== decision (protocol {part})")
    for k, v in decision.items():
        print(f"  {k}: {v}")

    if args.debug:
        print(f"\nDebug run ({DEBUG_N_BOOT} draws): nothing written; intervals are rough and no decision uses them.")
        print("Nothing about individual reports was printed.")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (f"fusion_stacking_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}_"
                      f"stack3_enc{RADBERT_KEY}_enc{third_key}.json")
    payload = {"provenance": prov, "protocol": part,
               "inputs": {"B3": diag.B3_RUN, "GBM+text": diag.GT_RUN, "RadBERT": runs["RadBERT"][0],
                          third: runs[third][0]},
               "settings": {"seed": ft.SEED, "n_boot": ft.N_BOOT, "capacities": list(ft.CAPACITIES),
                            "features": list(features),
                            "design": "frozen design of protocol 6r with a third score input",
                            "truncated": f"more than {ft.MAX_LENGTH - 2} tokens, {ft.MODEL_NAME} "
                                         f"revision {ft.MODEL_REVISION[:12]}",
                            "decision rule": DECISION_6W,
                            "limitation": "training-fold scores come from base models that saw the held-out fold"},
               "results": {"recall": recall, "paired differences": paired, "coefficients": coefficients,
                           "decision": decision}}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten (local, not committed): {path}")
    print("Nothing about individual reports was printed.")
    return 0


def run_6y(args) -> int:
    """Protocol 6y B: the stacking in force (B3 + encoder, frozen design of 6r, truncation flag of that encoder) against
    the same stacking with the out-of-fold exam rate as one more input. Same decision rule as 6w."""
    base = "radbert" if args.base_model == DEFAULT_BASE else args.base_model
    key = RADBERT_KEY if args.enc_key == ENC_KEY else args.enc_key
    if base != "radbert" and key == RADBERT_KEY:
        sys.exit("--with-b1 with another --base-model needs --enc-key of that encoder's CV run.")
    prov = provenance()
    prov["protocol_6y_committed"] = "## 6y." in git("show", f"HEAD:{PROTOCOL}")
    if not args.debug and not (prov["code_committed_and_unchanged"] and prov["protocol_6y_committed"]):
        sys.exit("Stopped: commit the tools, scripts/14 and the protocol (with section 6y) before the real run "
                 "(protocol 6y: design recorded before any result).")

    from addenda.config import load_config
    import pandas as pd

    diag = load_diag()
    bc, ft = diag.load_tools()
    if args.debug:
        ft.N_BOOT = DEBUG_N_BOOT
    name = BASE_LABELS.get(base, base)
    processed = Path(load_config().processed)
    out_dir = processed / "diagnostics"
    cohort = ft.Cohort(processed, debug=False)
    run, pattern = diag.encoder_names(key)
    for needed in [processed / "dev_checkpoints" / run] + [processed / "scores" / pattern.format(k=k) for k in range(5)]:
        if not needed.exists():
            sys.exit(f"{needed.name} is missing: the {name} run is not complete on this machine.")
    meta = json.loads((processed / "dev_checkpoints" / run / "fold0_meta.json").read_text())
    if meta["settings"].get("base_model") != base:
        sys.exit(f"{run} was not trained with --base-model {base}.")
    print(f"{name} run: {run}")
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")

    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    gt_dir = processed / "model_runs" / diag.GT_RUN
    bc.check_name_matches(gt_dir, cohort.fold_hash, cohort.order_hash)
    gt = bc.scores_from_npz(gt_dir, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    enc = diag.encoder_scores([processed / "scores" / pattern.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    exams = pd.read_parquet(processed / "dataset.parquet", columns=["note_id", "main_exam_name"])
    exams = exams.assign(note_id=exams["note_id"].astype(str)).set_index("note_id")["main_exam_name"]
    if not pd.Index(cohort.note_id).isin(exams.index).all():
        sys.exit("dataset.parquet does not cover every report of the cohort.")
    exam = exams.reindex(cohort.note_id).to_numpy(dtype=object)
    b1_all = b1_out_of_fold(exam, cohort.y, cohort.fold, ft.N_FOLDS)
    b1 = {f: b1_all[f] for f in range(ft.N_FOLDS)}
    ft.apply_options(base_model=base)
    truncated = diag.token_lengths(processed, cohort, ft, out_dir) > ft.MAX_LENGTH - 2
    print(f"scores, exam rates and token lengths read (truncation flag: {ft.MODEL_NAME}, more than "
          f"{ft.MAX_LENGTH - 2} tokens)")

    s_b1, s_base = f"Stacking ({name}) + B1", f"Stacking ({name})"
    stack_b1, coef_rows = stacked_scores_b1(cohort, b3, enc, b1, truncated, ft.N_FOLDS)
    stack_base, _ = stacked_scores(cohort, b3, enc, truncated, ft.N_FOLDS)
    print("stacking models fitted: with x_B1 (6y B) and the stacking in force, 5 folds x 3 outcomes each")

    comps = {}
    for label, scores in ((s_b1, stack_b1), (s_base, stack_base), (name, enc), ("B3", b3), ("GBM+text", gt),
                          ("B1 exam-name", b1)):
        print(f"components: {label}")
        comps[label] = diag.fold_components(ft, cohort, scores)

    for label, file, model in (("B3", "baselines_cv.json", "B3 TF-IDF LR"), ("GBM+text", "gbm_text_cv.json", "GBM+text"),
                               ("B1 exam-name", "baselines_cv.json", "B1 exam-name")):
        problems = bc.check_against_results(bc.pooled_rates(comps[label], ft.LABELS, ft.CAPACITIES),
                                            REPO_ROOT / "results" / "models" / file, model)
        if problems:
            sys.exit(f"{label} differs from {file}:\n  " + "\n  ".join(problems))
    print("check: B3, GBM+text and B1 match their committed results within 0.01 points")
    keys = [k for k in bc.COMPONENT_KEYS if not (args.debug and k.startswith("boot_"))]
    for fold in range(5):
        with np.load(processed / "dev_checkpoints" / run / f"fold{fold}_components.npz", allow_pickle=False) as z:
            for k in keys:
                if not np.allclose(z[k], comps[name][fold][k], rtol=0, atol=1e-9):
                    sys.exit(f"{name} fold {fold}: {k} differs from the run's components.")
    print(f"check: {name} reproduces the components of its run")
    _, _, rec, _ = diag.pooled_recall(comps[s_base])
    if key == RADBERT_KEY:
        for c, f in enumerate(ft.CAPACITIES):
            expected = STACKING_RADBERT_REFERENCE[int(round(100 * f))]
            if abs(rec[0, c] - expected) > 0.01:
                sys.exit(f"{s_base} at {f:.0%}, reference: {rec[0, c]:.2f} instead of {expected} (protocol 6w).")
        print(f"check: {s_base} reproduces the 6w result (reference, 3 / 5 / 10 %)")
    else:
        print(f"{s_base}, reference, 3 / 5 / 10 %: " + " / ".join(f"{v:.2f}" for v in rec[0])
              + " (compare with its recorded result before reading the decision)")
    problems = bc.line_up_problems(comps)
    if problems:
        sys.exit("components do not line up: " + "; ".join(problems))
    print("check: components line up")

    recall, paired = bc.compare_rows(comps)
    coefficients = [{"fold": k, "outcome": ft.LABELS[j], "intercept": round(b, 4),
                     **{f: round(float(v), 4) for f, v in zip(FEATURES_6Y, w)}} for k, j, b, w in coef_rows]
    decision = decision_6w(paired, f"{s_b1} - {s_base}", ft.LABELS)
    decision["metric"] = "recall at 10 %, three outcomes (protocol 6y B, rule of 6w)"

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    for title, rows in (("recall", recall), (f"paired differences ({s_b1} minus each)", paired),
                        (f"coefficients of {s_b1}", coefficients)):
        print(f"\n== {title}")
        print(pd.DataFrame(rows).to_string(index=False))
    print("\n== decision (protocol 6y B)")
    for k, v in decision.items():
        print(f"  {k}: {v}")

    if args.debug:
        print(f"\nDebug run ({DEBUG_N_BOOT} draws): nothing written; intervals are rough and no decision uses them.")
        print("Nothing about individual reports was printed.")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fusion_stacking_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}_b1_enc{key}_{base}.json"
    payload = {"provenance": prov, "protocol": "6y B",
               "inputs": {"B3": diag.B3_RUN, "GBM+text": diag.GT_RUN, name: run,
                          "B1": "smoothed exam rate (P7, m = 20), learned on the other folds"},
               "settings": {"seed": ft.SEED, "n_boot": ft.N_BOOT, "capacities": list(ft.CAPACITIES),
                            "features": list(FEATURES_6Y),
                            "design": "frozen design of protocol 6r with x_B1, no interaction of x_B1 with t",
                            "truncated": f"more than {ft.MAX_LENGTH - 2} tokens, {ft.MODEL_NAME} "
                                         f"revision {ft.MODEL_REVISION[:12]}",
                            "decision rule": DECISION_6W,
                            "limitation": "training-fold scores come from base models that saw the held-out fold"},
               "results": {"recall": recall, "paired differences": paired, "coefficients": coefficients,
                           "decision": decision}}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten (local, not committed): {path}")
    print("Nothing about individual reports was printed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--enc-key", default=ENC_KEY, help=f"settings key of the encoder run (default {ENC_KEY})")
    ap.add_argument("--debug", action="store_true",
                    help=f"quick check: {DEBUG_N_BOOT} bootstrap draws, no commit guard, nothing written")
    ap.add_argument("--base-model", default=DEFAULT_BASE,
                    help="protocol 6w: base model of the replacement encoder run given by --enc-key; compares its "
                         "stacking with the stacking of ENC (default: the 6r run, unchanged)")
    ap.add_argument("--ref-base-model", default=DEFAULT_BASE,
                    help="base model of the reference stacking (default ENC, protocol 6w); radbert for protocol 6x B")
    ap.add_argument("--ref-enc-key", default=None,
                    help="settings key of the reference encoder run (default: ENC 76a8a3eee794, RadBERT db82039a5c32)")
    ap.add_argument("--third", choices=sorted(THIRD_INPUTS), default="enc",
                    help="with --stack3: third encoder input (enc: protocol 6x A; modernbert: protocol 6x E)")
    ap.add_argument("--with-b1", action="store_true",
                    help="protocol 6y B: the stacking in force with the out-of-fold exam rate as one more input "
                         "(default encoder RadBERT; another one with --base-model and --enc-key)")
    ap.add_argument("--stack3", action="store_true",
                    help="protocol 6x A: stacking of B3, RadBERT and ENC against the stacking of B3 and RadBERT")
    args = ap.parse_args()
    if args.with_b1 and args.stack3:
        sys.exit("--with-b1 and --stack3 are separate comparisons; run them one at a time.")
    if args.with_b1:
        return run_6y(args)
    if args.stack3:
        return run_6x(args)
    if args.base_model != DEFAULT_BASE:
        return run_6w(args)

    prov = provenance()
    if not args.debug and not (prov["code_committed_and_unchanged"] and prov["protocol_6r_committed"]):
        sys.exit("Stopped: commit the tools, scripts/14 and the protocol (with section 6r) before the real run "
                 "(protocol 6r: design recorded before any result).")

    from addenda.config import load_config
    import pandas as pd

    diag = load_diag()
    bc, ft = diag.load_tools()
    if args.debug:
        ft.N_BOOT = DEBUG_N_BOOT
    enc_run, enc_scores = diag.encoder_names(args.enc_key)
    processed = Path(load_config().processed)
    out_dir = processed / "diagnostics"
    cohort = ft.Cohort(processed, debug=False)
    print(f"encoder run: {enc_run}")
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")

    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    enc = diag.encoder_scores([processed / "scores" / enc_scores.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    gt_dir = processed / "model_runs" / diag.GT_RUN
    bc.check_name_matches(gt_dir, cohort.fold_hash, cohort.order_hash)
    gt = bc.scores_from_npz(gt_dir, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    lengths = diag.token_lengths(processed, cohort, ft, out_dir)
    truncated = lengths > ft.MAX_LENGTH - 2
    print("scores and token lengths read")

    stack, coef_rows = stacked_scores(cohort, b3, enc, truncated, ft.N_FOLDS)
    print("stacking models fitted (5 folds x 3 outcomes, each on the four other folds)")

    comps = {}
    for name, scores in (("B3", b3), ("GBM+text", gt), ("ENC", enc),
                         ("Fusion 50/50", {f: diag.rank_fusion(b3[f], enc[f]) for f in range(5)}),
                         ("Stacking", stack)):
        print(f"components: {name}")
        comps[name] = diag.fold_components(ft, cohort, scores)

    for name, file, model in (("B3", "baselines_cv.json", "B3 TF-IDF LR"), ("GBM+text", "gbm_text_cv.json", "GBM+text")):
        problems = bc.check_against_results(bc.pooled_rates(comps[name], ft.LABELS, ft.CAPACITIES),
                                            REPO_ROOT / "results" / "models" / file, model)
        if problems:
            sys.exit(f"{name} differs from {file}:\n  " + "\n  ".join(problems))
    print("check: B3 and GBM+text match their committed results within 0.01 points")
    keys = [k for k in bc.COMPONENT_KEYS if not (args.debug and k.startswith("boot_"))]
    for fold in range(5):
        with np.load(processed / "dev_checkpoints" / enc_run / f"fold{fold}_components.npz", allow_pickle=False) as z:
            for key in keys:
                if not np.allclose(z[key], comps["ENC"][fold][key], rtol=0, atol=1e-9):
                    sys.exit(f"ENC fold {fold}: {key} differs from the run's components (alignment or scores wrong).")
    print("check: ENC reproduces the components of the encoder run" + (" (point estimates; debug)" if args.debug else " exactly"))
    problems = bc.line_up_problems(comps)
    if problems:
        sys.exit("components do not line up: " + "; ".join(problems))
    print("check: components line up")

    order = ["Stacking", "ENC", "Fusion 50/50", "B3", "GBM+text"]
    recall, paired = bc.compare_rows({name: comps[name] for name in order})
    coefficients = [{"fold": k, "outcome": ft.LABELS[j], "intercept": round(b, 4),
                     **{name: round(float(v), 4) for name, v in zip(FEATURES, w)}} for k, j, b, w in coef_rows]
    cell_enc, above_enc = decision_cell(paired, "Stacking - ENC")
    cell_fus, above_fus = decision_cell(paired, "Stacking - Fusion 50/50")
    decision = {"metric": "recall at 3 %, reference outcome (P4)",
                "Stacking - ENC": cell_enc,
                "kept as FUS candidate (CI entirely above 0)": bool(above_enc),
                "Stacking - Fusion 50/50": cell_fus,
                "replaces the 50/50 fusion as the reported fusion (CI entirely above 0)": bool(above_fus)}

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    for title, rows in (("recall", recall), ("paired differences (Stacking minus each)", paired),
                        ("coefficients per fold and outcome", coefficients)):
        print(f"\n== {title}")
        print(pd.DataFrame(rows).to_string(index=False))
    print("\n== decision (protocol 6r)")
    for k, v in decision.items():
        print(f"  {k}: {v}")

    if args.debug:
        print(f"\nDebug run ({DEBUG_N_BOOT} draws): nothing written; intervals are rough and no decision uses them.")
        print("Nothing about individual reports was printed.")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fusion_stacking_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}_enc{args.enc_key}.json"
    payload = {"provenance": prov, "protocol": "6r",
               "inputs": {"B3": diag.B3_RUN, "GBM+text": diag.GT_RUN, "ENC": enc_run},
               "settings": {"seed": ft.SEED, "n_boot": ft.N_BOOT, "capacities": list(ft.CAPACITIES),
                            "features": list(FEATURES),
                            "rank feature": "-ln(1 - u), u = (average rank - 0.5) / n within fold",
                            "truncated": f"more than {ft.MAX_LENGTH - 2} tokens (text_clean, {ft.MODEL_NAME})",
                            "model": f"logistic regression with intercept, L2, C = {C_VALUE:g}, L-BFGS, no class "
                                     "weights, one per outcome",
                            "cross-fitting": "fitted on the four other folds (their out-of-fold scores), scores the "
                                             "held-out fold",
                            "limitation": "training-fold scores come from base models that saw the held-out fold"},
               "results": {"recall": recall, "paired differences": paired, "coefficients": coefficients,
                           "decision": decision}}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten (local, not committed): {path}")
    print("Nothing about individual reports was printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
