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

TOOL_VERSION = "0.1.0"
PROTOCOL = "docs/modelling_protocol.md"
PROTOCOL_SECTION = "## 6r."
ENC_KEY = "76a8a3eee794"             # ENC with --pos-repeat 2 (protocol 6i-c)
C_VALUE = 1000.0                     # protocol 6r: effectively unregularised
FEATURES = ("x_B3", "x_ENC", "truncated", "truncated * x_B3", "truncated * x_ENC")
DEBUG_N_BOOT = 50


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


def decision_cell(paired: list, pair: str, outcome: str = "reference", capacity: int = 3):
    """[estimate, ci_low, ci_high] of one paired row, and whether its interval lies entirely above 0."""
    row = next(r for r in paired if r["pair"] == pair and r["outcome"] == outcome and r["capacity_%"] == capacity)
    cell = row["recall_%_difference"]
    return cell, (not isinstance(cell, str)) and cell[1] > 0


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--enc-key", default=ENC_KEY, help=f"settings key of the encoder run (default {ENC_KEY})")
    ap.add_argument("--debug", action="store_true",
                    help=f"quick check: {DEBUG_N_BOOT} bootstrap draws, no commit guard, nothing written")
    args = ap.parse_args()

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
