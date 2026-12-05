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

Sensitivity runs (protocol section 6f, after the main run): --sensitivity S1 / S4 / S8 / S12 refit B3 with R2 text,
section input, masked workflow keywords or masked Reiner triggers (6y A); --sensitivity S3 refits B2 selected with
the admission / care-setting columns. They load B1,
B2 selected and B3 of the main run from its checkpoints, change only that one thing (same folds, seeds, negative
samples, selected B2 set) and write results/models/sensitivity_<S>_<model>.json.

Additions of protocol section 6h (after the main run, minutes, no text): --bm fits the marker-only baseline BM (logistic
regression on the four F5 flags) under reference, c1 and c3b and compares it with B1 and B3
(results/models/bm_marker_baseline.json); --s11 evaluates the existing out-of-fold scores of B1, B3 and GBM with text
(trained under c1 and under c3) against the post-hoc labels c3b, without refitting (results/models/s11_c3b.json).

Protocol section 6j (branch modelling-catarina): --b3-sec refits B3 with separate vocabularies for impression, findings
and the rest of the report (same folds, negative samples and settings; feature budget unchanged) and compares it with
the main B3 (results/models/b3_sections_cv.json, with the adoption decision of 6j and the peak memory per fold).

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
from addenda.models import markers as MK
from addenda.models import sensitivity as SN
from addenda.models.cohort import load_selected, prepare
from addenda.models import data as D
from addenda.models import folds as F
from addenda.models import metrics as M
from addenda.models import results as R
from addenda.models import settings as S
from addenda.models import text as T
from addenda.models.baselines import CONVERGENCE, ablation, make_b2, make_b2_rate, run_cv, score_b0, score_b1, selected_b2

SCRIPT_VERSION = "1.3.0"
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
    else:                                                       # S1 / S4 / S8 / S12: B3 with one change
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


def run_b3sec(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
              n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """B3-sec (protocol 6j): B3 with separate vocabularies per section, same folds, samples and settings as B3."""
    from addenda.models import b3_sections as B

    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "b3_sections_cv.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/11_baselines.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    b3_main = main_run_scores(processed, df, folds, fhash, ohash, debug)
    label = "B3-sec"
    oof = {}
    run_cv(df, folds, "B1 exam-name", score_b1, S.OUTCOMES, S.SEED, oof)
    for outcome in S.OUTCOMES:
        oof[("B3 TF-IDF LR", outcome)] = b3_main[outcome]
    settings = {**S.settings_dict(), **B.settings()}
    cache = CK.run_dir(processed, "b3sec", fhash, ohash, settings, debug)
    parts_path = B.materialise_parts(D.files(processed)["clean"], S.B3_TEXT_COLUMN, df["note_id"], cache / "parts.parquet",
                                     S.B3_BATCH, n_jobs=T.B3_JOBS, log=log)
    shares = B.part_shares(parts_path)
    log(f"B3-sec: {shares}")
    reader = B.PartsReader(parts_path, df["note_id"], S.B3_BATCH)
    scores = {o: np.full(len(df), np.nan) for o in S.OUTCOMES}
    memory = {}
    for fold in range(S.N_FOLDS):
        path = cache / f"b3sec_fold{fold}.npz"
        saved = CK.load(path)
        if saved is None:
            saved = T.fit_score(df, reader, selected, folds != fold, S.SEED + fold, {"test": folds == fold},
                                {o: S.B3_C for o in S.OUTCOMES}, f"{label} fold {fold}", log=log,
                                fit_vec=B.fit_vectorisers)["test"]
            CK.save(path, saved)
            memory[f"fold {fold}"] = B.peak_memory_gb()
            log(f"{label} fold {fold}: peak memory of this process so far {memory[f'fold {fold}']} GB")
        else:
            log(f"{label} fold {fold}: loaded from checkpoint")
        for outcome in S.OUTCOMES:
            scores[outcome][folds == fold] = saved[outcome]
    for outcome in S.OUTCOMES:
        oof[(label, outcome)] = scores[outcome]
    log(f"{label} done after {(time.time() - t0) / 60:.1f} min")

    rows = []
    for m in ("B1 exam-name", "B3 TF-IDF LR", label):
        for outcome in S.OUTCOMES:
            rows += M.fold_rows(m, S.OUTCOMES[outcome], df[outcome], oof[(m, outcome)], folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=[label])
    log(table.to_string(index=False))
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    models, pairs = ["B1 exam-name", "B3 TF-IDF LR", label], [(label, "B3 TF-IDF LR"), (label, "B1 exam-name")]
    boot_rows = []
    for outcome, olabel in S.OUTCOMES.items():
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in models}, df[outcome], folds, codes, n_subjects,
                                     olabel, models, pairs, n_boot, S.SEED)
    decision = B.adoption(boot_rows, label)
    log("adoption rule (6j): " + ("ADOPT B3-sec" if decision["adopt"] else "keep B3")
        + f" ({decision['outcomes_meeting']} outcomes meet it); "
        + "; ".join(f"{o} {v['recall_%_difference']}" for o, v in decision["per_outcome"].items()))
    if debug:
        log("DEBUG run: the decision above is not a result (protocol 6j: debug runs check memory and time only)")
    R.write_results(out_file, {"variant": B.settings(), "reference_model": "B3 TF-IDF LR", "summary": table.to_dict("records"),
                               "entry_rule_vs_B1": entry, "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "decision": decision, "section_parts": shares,
                               "peak_memory_gb": memory or "folds loaded from checkpoints",
                               "convergence_warnings": {k: M.show(v) for k, v in CONVERGENCE.items()}},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min; peak memory of this process {B.peak_memory_gb()} GB")
    return {"table": table, "bootstrap": boot_rows, "decision": decision, "oof": oof, "shares": shares}


def main_run_scores(processed: Path, df, folds, fhash: str, ohash: str, debug: bool) -> dict:
    """B3 out-of-fold scores of the main run per outcome (from its checkpoints)."""
    main = CK.run_dir(processed, "baselines", fhash, ohash, S.settings_dict(), debug)
    parts = [CK.load(main / f"b3_fold{k}.npz") for k in range(S.N_FOLDS)]
    if any(p is None for p in parts):
        raise D.CheckFailed("main-run B3 checkpoints not found: run scripts/11_baselines.py first (same --debug-frac)")
    b3 = {}
    for outcome in S.OUTCOMES:
        b3[outcome] = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            b3[outcome][folds == k] = parts[k][outcome]
    return b3


def oof_scores(df, folds, scorer, label_column: str, seed: int) -> np.ndarray:
    scores = np.full(len(df), np.nan)
    for fold in range(S.N_FOLDS):
        test = folds == fold
        scores[test] = scorer(df[~test], df[test], label_column, seed + fold)
    return scores


def evaluate(models: dict, labels: dict, df, folds, pairs: dict, n_boot: int, log=print) -> tuple:
    """Pooled table and paired bootstrap; ``models`` maps outcome label -> {model name: scores}."""
    rows, boot_rows = [], []
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    for olabel, scores in models.items():
        y = labels[olabel]
        if int(y.sum()) < 10:
            raise D.CheckFailed(f"{olabel}: fewer than 10 positives, no bootstrap")
        for name, score in scores.items():
            rows += M.fold_rows(name, olabel, y, score, folds, S.SEED)
        boot_rows += BT.paired_table(scores, y, folds, codes, n_subjects, olabel, list(scores), pairs[olabel], n_boot, S.SEED)
    table = M.summarise(rows)
    log(table.to_string(index=False))
    for olabel in models:
        r3 = [r for r in boot_rows if r["outcome"] == olabel and r["capacity_%"] == 3 and r["metric"] == "recall_%"][0]
        log(olabel + ": " + "; ".join(f"{a} - {b} {r3[f'{a} - {b}']}" for a, b in pairs[olabel]))
    return table, boot_rows


def run_bm(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
           n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """Marker-only baseline BM against B1 and B3 under reference, c1 and c3b (protocol section 6h)."""
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "bm_marker_baseline.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/11_baselines.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    b3 = main_run_scores(processed, df, folds, fhash, ohash, debug)
    df[MK.C3B] = MK.c3b_labels(df)
    checks = MK.nesting(df, df[MK.C3B].to_numpy())
    b3_for = {"has_addendum": "has_addendum", "has_unplanned_addendum": "has_unplanned_addendum",
              MK.C3B: "has_unannounced_unplanned_addendum"}
    models, labels, pairs, coefficients = {}, {}, {}, {}
    for column, olabel in MK.BM_OUTCOMES.items():
        labels[olabel] = df[column].to_numpy()
        models[olabel] = {"B1 exam-name": oof_scores(df, folds, score_b1, column, S.SEED),
                          "BM markers": oof_scores(df, folds, MK.score_bm, column, S.SEED),
                          "B3 TF-IDF LR": b3[b3_for[column]]}
        pairs[olabel] = [("BM markers", "B1 exam-name"), ("B3 TF-IDF LR", "BM markers"), ("B3 TF-IDF LR", "B1 exam-name")]
        coefficients[olabel] = MK.bm_coefficients(df, column)
    table, boot_rows = evaluate(models, labels, df, folds, pairs, n_boot, log)
    settings = {**S.settings_dict(), "markers_version": MK.MARKERS_VERSION, "bm_inputs": S.F5_COLUMNS,
                "bm_model": "logistic regression, L2, C = 1, lbfgs, max_iter 1,000, no tuning",
                "c3b_definition": MK.C3B_DEFINITION,
                "b3_scores": "main run; under c3b the B3 model trained under c3 (no refit)"}
    R.write_results(out_file, {"summary": table.to_dict("records"), "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "bm_coefficients_all_train": coefficients,
                               "positives": {o: M.show(labels[o].sum()) for o in labels},
                               "nesting_checks": {k: M.show(v) for k, v in checks.items()},
                               "convergence_warnings": {k: M.show(v) for k, v in CONVERGENCE.items()}},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "bootstrap": boot_rows, "checks": checks, "models": models}


def gbm_text_scores(processed: Path, results_dir: Path, df, folds, fhash: str, ohash: str, debug: bool, log=print):
    """GBM with text out-of-fold scores per outcome from the checkpoints of scripts/12_gbm.py --variant text."""
    import lightgbm as lgb

    from addenda.models import gbm as G

    selected = load_selected(results_dir, fhash)
    settings = {**S.settings_dict(), "selected_b2": selected, "gbm_configs": G.draw_configs(),
                "gbm_inner_fold": "(k + 1) mod 5", "lightgbm_version": lgb.__version__}
    folder = MK.find_run_dir(processed, "gbm_text", fhash, ohash, settings, debug)
    if folder is None:
        return None, None
    scores = {}
    for outcome, label in S.OUTCOMES.items():
        parts = [CK.load(folder / f"{label}_fold{k}.npz") for k in range(S.N_FOLDS)]
        if any(p is None for p in parts):
            return None, folder.name
        scores[outcome] = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            scores[outcome][folds == k] = parts[k]["full"]
    log(f"GBM+text scores loaded from {folder.name}")
    return scores, folder.name


def run_s11(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
            n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """S11: existing out-of-fold scores (trained under c1 and c3) evaluated against c3b, no refit (protocol 6h)."""
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "s11_c3b.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/11_baselines.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    b3 = main_run_scores(processed, df, folds, fhash, ohash, debug)
    gbm, gbm_folder = gbm_text_scores(processed, results_dir, df, folds, fhash, ohash, debug, log)
    if gbm is None:
        message = ("GBM+text checkpoints not found" + (f" (incomplete folder {gbm_folder})" if gbm_folder else "")
                   + ": run scripts/12_gbm.py --variant text first or copy its model_runs folder")
        if not debug:
            raise D.CheckFailed(message)
        log(f"DEBUG: {message}; GBM+text skipped")
    y = MK.c3b_labels(df)
    checks = MK.nesting(df, y)
    if checks["c3b_not_in_c1"]:
        raise D.CheckFailed("c3b positives outside c1")
    scores = {}
    for outcome, tag in (("has_unplanned_addendum", "c1"), ("has_unannounced_unplanned_addendum", "c3")):
        scores[f"B1 exam-name [{tag}]"] = oof_scores(df, folds, score_b1, outcome, S.SEED)
        scores[f"B3 TF-IDF LR [{tag}]"] = b3[outcome]
        if gbm is not None:
            scores[f"GBM+text [{tag}]"] = gbm[outcome]
    pairs = [("B3 TF-IDF LR [c3]", "B1 exam-name [c3]"), ("B3 TF-IDF LR [c1]", "B1 exam-name [c1]"),
             ("B3 TF-IDF LR [c3]", "B3 TF-IDF LR [c1]")]
    if gbm is not None:
        pairs += [("GBM+text [c3]", "B3 TF-IDF LR [c3]"), ("GBM+text [c1]", "B3 TF-IDF LR [c1]"),
                  ("GBM+text [c3]", "B1 exam-name [c3]")]
    table, boot_rows = evaluate({MK.C3B: scores}, {MK.C3B: y}, df, folds, {MK.C3B: pairs}, n_boot, log)
    settings = {**S.settings_dict(), "markers_version": MK.MARKERS_VERSION, "c3b_definition": MK.C3B_DEFINITION,
                "scores": "out-of-fold scores of the main runs; [c1] / [c3] = outcome the model was trained on; no refit",
                "gbm_text_run": gbm_folder}
    R.write_results(out_file, {"summary": table.to_dict("records"), "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "positives": {"c1": M.show(df["has_unplanned_addendum"].sum()), MK.C3B: M.show(y.sum()),
                                             "c3": M.show(df["has_unannounced_unplanned_addendum"].sum())},
                               "nesting_checks": {k: M.show(v) for k, v in checks.items()}, "post_hoc": True,
                               "note": "defined after the stage-2 audit result; never used for model selection"},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "bootstrap": boot_rows, "checks": checks, "scores": scores}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Baselines B0-B3 and B2-rate in grouped CV (official run of notebook 05).")
    parser.add_argument("--debug-frac", type=float, default=None, help="quick test on this share of train patients; writes nothing")
    parser.add_argument("--n-boot", type=int, default=S.N_BOOT)
    parser.add_argument("--overwrite", action="store_true", help="replace existing results files (after checking them)")
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--sensitivity", choices=["S1", "S3", "S4", "S8", "S12"], default=None,
                       help="sensitivity analysis against the main run (protocol 6f); the main run must exist")
    extra.add_argument("--bm", action="store_true", help="marker-only baseline BM (protocol 6h); the main run must exist")
    extra.add_argument("--s11", action="store_true", help="S11: scores evaluated against c3b (protocol 6h), no refit")
    extra.add_argument("--b3-sec", action="store_true",
                       help="B3-sec: section-aware B3 (protocol 6j); the main run must exist (same --debug-frac)")
    args = parser.parse_args(argv)

    from addenda.config import load_config

    try:
        if args.sensitivity:
            run_sensitivity(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.sensitivity,
                            args.debug_frac, args.overwrite, args.n_boot)
        elif args.bm:
            run_bm(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, args.n_boot)
        elif args.b3_sec:
            run_b3sec(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, args.n_boot)
        elif args.s11:
            run_s11(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, args.n_boot)
        else:
            run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, args.n_boot)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
