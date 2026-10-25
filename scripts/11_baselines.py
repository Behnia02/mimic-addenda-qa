#!/usr/bin/env python3
"""Baselines B0-B3 and B2-rate in patient-grouped 5-fold CV on the train split (official run of notebook 05).

Stages (each expensive stage is checkpointed locally under processed/model_runs/, so a stopped run resumes):
  1. train cohort with version checks; folds by hash (fold file written once and checked)
  2. B0 random, B1 exam queue, B2 core
  3. drop-one ablation of F7 / F5 -> selected B2 set per outcome             -> results/ablation_b2.json
  4. B2 selected, B2-rate (exam as nested out-of-fold rate, post-hoc variant)
  5. B3 TF-IDF + LR (all positives + 10 % negatives, weighted), 5 folds
  6. pooled table, entry rule against B1                                       -> results/models/baselines_cv.json
  7. patient-level paired bootstrap                                            -> results/models/baselines_bootstrap.json

Sensitivity runs (protocol section 6f, after the main run): --sensitivity S1 / S4 / S8 refit B3 with R2 text, section
input or masked keywords; --sensitivity S3 refits B2 selected with the admission / care-setting columns. They load B1,
B2 selected and B3 of the main run from its checkpoints, change only that one thing (same folds, seeds, negative
samples, selected B2 set) and write results/models/sensitivity_<S>_<model>.json.

A full run needs a clean working tree and writes only with --overwrite if the files exist; before writing it compares
its numbers with the existing (development) files and reports every difference. Debug runs (--debug-frac) write nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from addenda.models import bootstrap as BT
from addenda.models import checkpoints as CK
from addenda.models import sensitivity as SN
from addenda.models.cohort import load_selected, prepare
from addenda.models import data as D
from addenda.models import folds as F
from addenda.models import metrics as M
from addenda.models import results as R
from addenda.models import settings as S
from addenda.models import text as T
from addenda.models.baselines import CONVERGENCE, ablation, make_b2, make_b2_rate, run_cv, score_b0, score_b1, selected_b2

SCRIPT_VERSION = "1.1.0"
REPO_ROOT = Path(__file__).resolve().parents[1]
BOOT_MODELS = ["B1 exam-name", "B2 selected", "B2-rate", "B3 TF-IDF LR"]
BOOT_PAIRS = [("B2 selected", "B1 exam-name"), ("B2-rate", "B1 exam-name"), ("B2-rate", "B2 selected"),
              ("B3 TF-IDF LR", "B1 exam-name"), ("B3 TF-IDF LR", "B2 selected")]


def cached_json(path: Path, compute):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    value = compute()
    path.write_text(json.dumps(value), encoding="utf-8")
    return value


def run(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
        n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    t0 = time.time()
    debug = debug_frac is not None
    out_files = {"ablation": results_dir / "ablation_b2.json", "cv": results_dir / "models" / "baselines_cv.json",
                 "boot": results_dir / "models" / "baselines_bootstrap.json"}
    if not debug and not overwrite:
        existing = [p.name for p in out_files.values() if p.exists()]
        if existing:
            raise FileExistsError(f"{existing} exist already. Use --overwrite after checking them.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/11_baselines.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)                       # refuse before hours of computing, not after
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    settings = S.settings_dict()
    cache = CK.run_dir(processed, "baselines", fhash, ohash, settings, debug)
    oof, rows = {}, []
    write = lambda path, payload: R.write_results(path, payload, prov=prov, settings=settings, data_versions=versions,  # noqa: E731
                                                  fold_hash=fhash, debug=debug, overwrite=overwrite, log=log)

    # 2. B0, B1, B2 core
    rows += run_cv(df, folds, "B0 random", score_b0, S.OUTCOMES, S.SEED)
    rows += run_cv(df, folds, "B1 exam-name", score_b1, S.OUTCOMES, S.SEED, oof)
    rows += cached_json(cache / "b2_core_rows.json", lambda: run_cv(df, folds, "B2 core", make_b2(False, False), S.OUTCOMES, S.SEED))
    log(f"B0, B1, B2 core done after {(time.time() - t0) / 60:.1f} min")

    # 3. ablation -> selected B2 set
    ablation_rows = cached_json(cache / "ablation_rows.json", lambda: ablation(df, folds, S.SEED))
    selected = selected_b2(ablation_rows)
    log(pd.DataFrame(ablation_rows).to_string(index=False))
    write(out_files["ablation"], {"ablation": ablation_rows, "selected_b2": {S.OUTCOMES[o]: v for o, v in selected.items()},
                                  "convergence_warnings": {k: M.show(v) for k, v in CONVERGENCE.items()}})
    log(f"ablation done after {(time.time() - t0) / 60:.1f} min")

    # 4. B2 selected and B2-rate (out-of-fold scores cached)
    for name, maker in (("B2 selected", make_b2), ("B2-rate", make_b2_rate)):
        path = cache / f"{name.replace(' ', '_')}.npz"
        saved = CK.load(path)
        if saved is None:
            saved = {}
            for outcome in S.OUTCOMES:
                tmp = {}
                run_cv(df, folds, name, maker(**selected[outcome]), [outcome], S.SEED, tmp)
                saved[outcome] = tmp[(name, outcome)]
            CK.save(path, saved)
        for outcome in S.OUTCOMES:
            oof[(name, outcome)] = saved[outcome]
            rows += M.fold_rows(name, S.OUTCOMES[outcome], df[outcome], saved[outcome], folds, S.SEED)
    log(f"B2 selected and B2-rate done after {(time.time() - t0) / 60:.1f} min")

    # 5. B3, fold by fold
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    b3 = {o: np.full(len(df), np.nan) for o in S.OUTCOMES}
    for fold in range(S.N_FOLDS):
        path = cache / f"b3_fold{fold}.npz"
        saved = CK.load(path)
        if saved is None:
            saved = T.fit_score(df, reader, selected, folds != fold, S.SEED + fold, {"test": folds == fold},
                                {o: S.B3_C for o in S.OUTCOMES}, f"B3 fold {fold}", log=log)["test"]
            CK.save(path, saved)
        else:
            log(f"B3 fold {fold}: loaded from checkpoint")
        for outcome in S.OUTCOMES:
            b3[outcome][folds == fold] = saved[outcome]
    for outcome in S.OUTCOMES:
        oof[("B3 TF-IDF LR", outcome)] = b3[outcome]
        rows += M.fold_rows("B3 TF-IDF LR", S.OUTCOMES[outcome], df[outcome], b3[outcome], folds, S.SEED)
    log(f"B3 done after {(time.time() - t0) / 60:.1f} min")

    # 6. table, entry rule, comparison with the development results
    table = M.summarise(rows)
    entry = M.entry_rule(rows)
    log(table.to_string(index=False))
    log(pd.DataFrame(entry).to_string(index=False))
    differences = [] if debug else R.compare_with_existing(out_files["cv"], table)
    log("comparison with the existing results file: " + ("skipped (debug run)" if debug else "identical" if not differences else f"{len(differences)} differences"))
    for line in differences:
        log("  " + line)
    write(out_files["cv"], {"summary": table.to_dict("records"), "entry_rule_vs_B1": entry,
                            "selected_b2": {S.OUTCOMES[o]: v for o, v in selected.items()},
                            "differences_to_previous_file": differences,
                            "convergence_warnings": {k: M.show(v) for k, v in CONVERGENCE.items()}})

    # 7. bootstrap
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    boot_rows = []
    for outcome, label in S.OUTCOMES.items():
        if int(df[outcome].sum()) < 10:
            raise D.CheckFailed(f"{label}: fewer than 10 positives, no bootstrap")
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in BOOT_MODELS}, df[outcome], folds, codes, n_subjects,
                                     label, BOOT_MODELS, BOOT_PAIRS, n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in BOOT_PAIRS]].to_string(index=False))
    write(out_files["boot"], {"models": BOOT_MODELS, "pairs": BOOT_PAIRS, "n_boot": n_boot,
                              "format": "(estimate, ci_low, ci_high), percent", "rows": boot_rows})
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "entry": entry, "bootstrap": boot_rows, "differences": differences, "selected_b2": selected}


def run_sensitivity(processed: Path, results_dir: Path, repo: Path, name: str, debug_frac: float | None = None,
                    overwrite: bool = False, n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """One sensitivity analysis against the main run (protocol section 6f)."""
    t0 = time.time()
    debug = debug_frac is not None
    family = "b2" if name in SN.STRUCTURED_SENSITIVITIES else "b3"
    out_file = results_dir / "models" / f"sensitivity_{name}_{family}.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/11_baselines.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    main = CK.run_dir(processed, "baselines", fhash, ohash, S.settings_dict(), debug)
    b2 = CK.load(main / "B2_selected.npz")
    b3_parts = [CK.load(main / f"b3_fold{k}.npz") for k in range(S.N_FOLDS)]
    if b2 is None or any(p is None for p in b3_parts):
        raise D.CheckFailed("main-run checkpoints not found: run scripts/11_baselines.py first (same --debug-frac)")
    oof = {}
    run_cv(df, folds, "B1 exam-name", score_b1, S.OUTCOMES, S.SEED, oof)
    for outcome in S.OUTCOMES:
        oof[("B2 selected", outcome)] = b2[outcome]
        b3 = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            b3[folds == k] = b3_parts[k][outcome]
        oof[("B3 TF-IDF LR", outcome)] = b3
    reference = "B2 selected" if family == "b2" else "B3 TF-IDF LR"
    label = f"{reference} [{name}]"
    sens_settings = SN.sensitivity_settings(name)
    settings = {**S.settings_dict(), **sens_settings}
    cache = CK.run_dir(processed, f"baselines_{name}", fhash, ohash, settings, debug)
    extra_versions = {}

    if family == "b2":                                          # S3: B2 selected + admission columns
        dfv = SN.add_s3_columns(df, processed)
        path = cache / "B2_selected_S3.npz"
        saved = CK.load(path)
        if saved is None:
            saved = {}
            for outcome in S.OUTCOMES:
                tmp = {}
                run_cv(dfv, folds, label, SN.make_b2_s3(**selected[outcome]), [outcome], S.SEED, tmp)
                saved[outcome] = tmp[(label, outcome)]
            CK.save(path, saved)
        for outcome in S.OUTCOMES:
            oof[(label, outcome)] = saved[outcome]
        missing = {c: M.show(dfv[c].isna().sum()) for c in SN.S3_COLUMNS}
        log(f"S3 columns, missing values (own level): {missing}")
    else:                                                       # S1 / S4 / S8: B3 with one change
        dfv, clean = df, D.files(processed)["clean"]
        if name == "S1":
            extra_versions = SN.check_r2_files(processed)
            dfv = SN.swap_text_features(df, processed)
            reader = D.TextReader(processed / "text_clean_R2.parquet", dfv["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
        else:
            text_path = SN.materialise_text(clean, S.B3_TEXT_COLUMN, dfv["note_id"], name, cache / f"text_{name}.parquet",
                                            S.B3_BATCH, n_jobs=T.B3_JOBS, log=log)
            reader = D.TextReader(text_path, dfv["note_id"], "text", S.B3_BATCH)
        b3 = {o: np.full(len(df), np.nan) for o in S.OUTCOMES}
        for fold in range(S.N_FOLDS):
            path = cache / f"b3_fold{fold}.npz"
            saved = CK.load(path)
            if saved is None:
                saved = T.fit_score(dfv, reader, selected, folds != fold, S.SEED + fold, {"test": folds == fold},
                                    {o: S.B3_C for o in S.OUTCOMES}, f"{label} fold {fold}", log=log)["test"]
                CK.save(path, saved)
            else:
                log(f"{label} fold {fold}: loaded from checkpoint")
            for outcome in S.OUTCOMES:
                b3[outcome][folds == fold] = saved[outcome]
        for outcome in S.OUTCOMES:
            oof[(label, outcome)] = b3[outcome]
    log(f"{label} done after {(time.time() - t0) / 60:.1f} min")

    rows = []
    for m in ("B1 exam-name", reference, label):
        for outcome in S.OUTCOMES:
            rows += M.fold_rows(m, S.OUTCOMES[outcome], df[outcome], oof[(m, outcome)], folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=[label])
    log(table.to_string(index=False))
    log(pd.DataFrame(entry).to_string(index=False))
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    models, pairs = ["B1 exam-name", reference, label], [(label, reference), (label, "B1 exam-name")]
    boot_rows = []
    for outcome, olabel in S.OUTCOMES.items():
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in models}, df[outcome], folds, codes, n_subjects,
                                     olabel, models, pairs, n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in pairs]].to_string(index=False))
    R.write_results(out_file, {"sensitivity": sens_settings, "reference_model": reference, "summary": table.to_dict("records"),
                               "entry_rule_vs_B1": entry, "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "extra_data_versions": extra_versions,
                               "convergence_warnings": {k: M.show(v) for k, v in CONVERGENCE.items()}},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "entry": entry, "bootstrap": boot_rows, "oof": oof}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Baselines B0-B3 and B2-rate in grouped CV (official run of notebook 05).")
    parser.add_argument("--debug-frac", type=float, default=None, help="quick test on this share of train patients; writes nothing")
    parser.add_argument("--n-boot", type=int, default=S.N_BOOT)
    parser.add_argument("--overwrite", action="store_true", help="replace existing results files (after checking them)")
    parser.add_argument("--sensitivity", choices=["S1", "S3", "S4", "S8"], default=None,
                        help="sensitivity analysis against the main run (protocol 6f); the main run must exist")
    args = parser.parse_args(argv)

    from addenda.config import load_config

    try:
        if args.sensitivity:
            run_sensitivity(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.sensitivity,
                            args.debug_frac, args.overwrite, args.n_boot)
        else:
            run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, args.n_boot)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
