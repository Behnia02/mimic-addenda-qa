#!/usr/bin/env python3
"""Ablation of the laterality flag X2 (protocol section 6m): B2 selected and GBM full, each with and without X2.

X2 (``addenda.laterality``, LAT-v1): unilateral exam whose impression names the opposite side. Rule of the analysis
specification section 3.1, as for F5 and F7: X2 stays for a model and outcome only if mean dAUPRC > 0, dAUPRC > 0 in
at least 4 of 5 folds, and precision at 3 / 5 / 10 % is not lower in at least 4 of 5 folds.

- B2 selected: the selected B2 inputs of each outcome (results/ablation_b2.json), fitted with and without X2 on the
  same folds and settings (L2 logistic regression, C = 1).
- GBM full: per outcome and fold the configuration and tree count chosen in the main structured GBM run
  (results/models/gbm_structured_cv.json, "choices"), fitted with and without X2 on the four training folds; no new
  tuning, so X2 cannot change the configuration.

Usage (repository root, project environment; reads text once to compute X2, writes aggregates only):
    python tools/x2_ablation.py --debug-frac 0.1     # test; writes nothing
    python tools/x2_ablation.py                      # -> results/models/x2_ablation.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda import laterality as L  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import folds as F  # noqa: E402
from addenda.models import gbm as G  # noqa: E402
from addenda.models import metrics as M  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.baselines import ablation_decision, fit_counting, make_b2, run_cv  # noqa: E402
from addenda.models.cohort import load_selected, prepare  # noqa: E402
from addenda.models.design import design  # noqa: E402

TOOL_VERSION = "0.1.0"
CODE_ROOT = Path(__file__).resolve().parents[1]
TOLERANCE_POINTS = 0.05          # as protocol 6n: a rerun on another machine reproduces committed recall within 0.04


def load_laterality_tool():
    spec = importlib.util.spec_from_file_location("laterality_check_x2", CODE_ROOT / "tools" / "laterality_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_b2_x2(use_f5: bool, use_f7: bool):
    def score(train, test, outcome, seed):
        X_train, transformer = design(train, use_f5, use_f7)
        X_test, _ = design(test, use_f5, use_f7)
        X_train["x2"], X_test["x2"] = train["x2"].astype(float), test["x2"].astype(float)
        transformer.transformers.append(("x2", "passthrough", ["x2"]))
        model = Pipeline([("prep", transformer), ("lr", LogisticRegression(C=S.B2_C, solver="lbfgs", max_iter=S.B2_MAX_ITER))])
        fit_counting(model, X_train, train[outcome], "B2 selected + X2")
        return model.predict_proba(X_test)[:, 1]
    return score


def gbm_rows(df, folds, outcome, label, selected, levels, choices, with_x2: bool, name: str, oof: dict) -> list:
    X_all = G.design_gbm(df, selected[outcome]["use_f5"], levels)
    if with_x2:
        X_all = X_all.assign(x2=df["x2"].astype(float).to_numpy())
    y_all = df[outcome].to_numpy()
    scores = np.full(len(df), np.nan)
    rows = []
    for fold in range(S.N_FOLDS):
        choice = choices[(label, fold)]
        params = {k: choice[k] for k in S.GBM_GRID}
        is_test = folds == fold
        model = G.fit_gbm(X_all[~is_test], y_all[~is_test], None, None, params, n_estimators=int(choice["trees_full"]))
        scores[is_test] = model.predict_proba(X_all[is_test])[:, 1]
        rows.append({"model": name, "outcome": label, "fold": fold,
                     **M.capacity_metrics(df.loc[is_test, outcome], scores[is_test], S.SEED + fold)})
    oof[(name, outcome)] = scores
    return rows


def reproduction(table: pd.DataFrame, committed: list) -> list:
    """Recall of the without-X2 fits against the committed main run (same model, outcome, capacity)."""
    published = {(r["model"], r["outcome"], r["capacity_%"]): r["recall_%"] for r in committed}
    out = []
    for r in table.to_dict("records"):
        key = (r["model"], r["outcome"], r["capacity_%"])
        if key in published and isinstance(r["recall_%"], float) and isinstance(published[key], (int, float)):
            diff = round(r["recall_%"] - float(published[key]), 2)
            out.append({"model": key[0], "outcome": key[1], "capacity_%": key[2], "recall_%": r["recall_%"],
                        "committed_recall_%": published[key], "difference": diff,
                        "within_tolerance": bool(abs(diff) <= TOLERANCE_POINTS + 1e-9)})
    return out


def recall_differences(table: pd.DataFrame) -> list:
    """Pooled recall with X2 minus without, per model, outcome and capacity (descriptive; the rule decides)."""
    t = table.set_index(["model", "outcome", "capacity_%"])["recall_%"]
    out = []
    for (model, outcome, capacity), value in t.items():
        if model.endswith(" + X2"):
            base = t.get((model[: -len(" + X2")], outcome, capacity))
            if isinstance(value, float) and isinstance(base, float):
                out.append({"model": model[: -len(" + X2")], "outcome": outcome, "capacity_%": capacity,
                            "recall_without_%": base, "recall_with_%": value, "difference_points": round(value - base, 2)})
    return out


def run(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
        prov: dict | None = None, n_jobs: int = 4, log=print) -> dict:
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "x2_ablation.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/x2_ablation.py", TOOL_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, _ = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    flags = load_laterality_tool().compute_flags(df, processed, n_jobs)
    df = df.assign(x2=flags["X2"].to_numpy().astype(int))
    log(f"X2 computed after {(time.time() - t0) / 60:.1f} min: {100 * df['x2'].mean():.2f} % of reports flagged")
    gbm_file = json.loads((results_dir / "models" / "gbm_structured_cv.json").read_text(encoding="utf-8"))
    if gbm_file.get("fold_assignment_sha256") != fhash:
        raise D.CheckFailed("gbm_structured_cv.json was written with another fold assignment")
    choices = {(c["outcome"], int(c["fold"])): c for c in gbm_file["choices"]}
    levels = G.category_levels(df)
    decisions, rows, oof = [], [], {}
    for outcome, label in S.OUTCOMES.items():
        use_f5, use_f7 = selected[outcome]["use_f5"], selected[outcome]["use_f7"]
        without = run_cv(df, folds, "B2 selected", make_b2(use_f5, use_f7), [outcome], S.SEED, oof)
        with_x2 = run_cv(df, folds, "B2 selected + X2", make_b2_x2(use_f5, use_f7), [outcome], S.SEED, oof)
        decisions.append({"model": "B2 selected", **ablation_decision("X2", label, with_x2, without)})
        rows += without + with_x2
        g_without = gbm_rows(df, folds, outcome, label, selected, levels, choices, False, "GBM full", oof)
        g_with = gbm_rows(df, folds, outcome, label, selected, levels, choices, True, "GBM full + X2", oof)
        decisions.append({"model": "GBM full", **ablation_decision("X2", label, g_with, g_without)})
        rows += g_without + g_with
        log(f"{label} done after {(time.time() - t0) / 60:.1f} min")
    table = M.summarise(rows)
    checks = reproduction(table, gbm_file.get("summary", []))
    differences = recall_differences(table)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        log(pd.DataFrame(decisions).to_string(index=False))
        log(pd.DataFrame(differences).to_string(index=False))
        if checks:
            log(pd.DataFrame(checks).to_string(index=False))
    off = [c for c in checks if not c["within_tolerance"]]
    if off and not debug:
        log(f"WARNING: {len(off)} without-X2 values differ from the committed main run by more than {TOLERANCE_POINTS}")
    if debug:
        log("DEBUG run: not a result")
    settings = {**S.settings_dict(), "laterality_version": L.LATERALITY_VERSION, "flag": "X2",
                "gbm": "configuration and tree count per outcome and fold from gbm_structured_cv.json (no new tuning)"}
    R.write_results(out_file, {"decisions": decisions, "summary": table.to_dict("records"),
                               "recall_differences": differences, "reproduction_of_main_run": checks,
                               "x2_flagged_%": round(100 * float(df["x2"].mean()), 2),
                               "rule": "analysis specification section 3.1 (as F5 and F7)"},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"decisions": decisions, "table": table, "oof": oof}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--debug-frac", type=float, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    from addenda.config import load_config

    try:
        run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, n_jobs=args.jobs)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
