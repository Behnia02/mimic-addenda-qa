#!/usr/bin/env python3
"""Gradient boosting in nested patient-grouped 5-fold CV on the train split (official runs of notebooks 06 and 07).

  --variant structured   GBM on the selected B2 inputs (notebook 06): GBM full and GBM additive
  --variant text         GBM with the cross-fitted B3 score and exam rate as inputs (notebook 07, protocol section 6e):
                         GBM+text and GBM+text (text separate)

Stages (expensive stages are checkpointed locally under processed/model_runs/, so a stopped run resumes):
  1. train cohort with version checks; folds by hash; selected B2 set from results/ablation_b2.json
  2. reference scores: B1 (recomputed), B2 selected and B3 from the checkpoints of scripts/11_baselines.py
     (text variant also: GBM full from the checkpoints of the structured variant)
  3. text variant only: 10 B3 pair models ("all folds except a and b") for the cross-fitted B3 score
  4. nested CV per outcome and outer fold: 12 configurations, inner fold (k + 1) mod 5, refit with trees x 4/3
  5. pooled table, entry rule against B1                     -> results/models/gbm_{structured,text}_cv.json
  6. patient-level paired bootstrap                          -> results/models/gbm_{structured,text}_bootstrap.json
  7. mean |SHAP| per input (fold 0) and input groups (without / alone)
                                                             -> results/models/gbm_input_groups.json
                                                                (text: gbm_text_input_groups.json)

Sensitivity S3 (protocol section 6f): --variant structured --sensitivity S3 refits GBM full with the admission /
care-setting columns added (same configurations, nested selection, folds) and compares it with GBM full of the
structured run (loaded from its checkpoints) -> results/models/sensitivity_S3_gbm.json.

WP8 build (protocol section 6l-c): --variant text --wp8 refits GBM+text with the round-2 inputs T1, T3 and T4
(addenda.wp8_round2) added, same configurations, nested selection, folds and cross-fitted B3 score, and compares it
with GBM+text of the text run (loaded from its checkpoints) -> results/models/wp8_gbm_text_build.json.

Cascade (protocol section 6p): --variant text --cascade re-ranks the top 20 % zone (reference B3 score as seen by each
outer fold) with three variants, (a) B3 refitted on the zone, (a+) rank average of (a) and GBM+text, (b) GBM+text
refitted on the zone, plus a control (zone ordered by GBM+text), against GBM+text -> results/models/cascade_cv.json.

Run scripts/11_baselines.py first (same --debug-frac), and the structured variant before the text variant.
A full run needs a clean working tree and writes only with --overwrite if the files exist; before writing it compares
its table with the existing (development) file and reports every difference. Debug runs (--debug-frac) write nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from addenda.models import bootstrap as BT
from addenda.models import checkpoints as CK
from addenda.models import data as D
from addenda.models import folds as F
from addenda.models import gbm as G
from addenda.models import metrics as M
from addenda.models import results as R
from addenda.models import sensitivity as SN
from addenda.models import settings as S
from addenda.models import text as T
from addenda.models.baselines import CONVERGENCE, run_cv, score_b1
from addenda.models.cohort import load_selected, prepare
from addenda import wp8_round2 as W2

SCRIPT_VERSION = "1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]
SHAP_SAMPLE = 20_000
WP8_INPUTS = ("T1", "T3", "T4")
WP8_NAME = "GBM+text [WP8]"
ADOPT_POINTS = 1.0
ADOPT_MIN_OUTCOMES = 2
ZONE_SHARE = 0.20
ZONE_NEG_FRAC = 0.25
CASCADE = {"control": "Cascade control", "a": "Cascade (a) zone TF-IDF", "a+": "Cascade (a+) rank average",
           "b": "Cascade (b) zone GBM"}

VARIANTS = {
    "structured": {
        "kind": "gbm_structured", "names": ("GBM full", "GBM additive"), "second": "additive",
        "constraints": G.additive_constraints, "groups": G.STRUCTURED_GROUPS, "b3_name": "B3 TF-IDF LR",
        "files": {"cv": "gbm_structured_cv.json", "boot": "gbm_structured_bootstrap.json", "groups": "gbm_input_groups.json"},
        "boot_models": ["B1 exam-name", "B2 selected", "GBM additive", "GBM full", "B3 TF-IDF LR"],
        "pairs": [("GBM additive", "B2 selected"), ("GBM full", "GBM additive"), ("GBM full", "B1 exam-name"),
                  ("GBM full", "B2 selected"), ("B3 TF-IDF LR", "GBM full")],
        "group_note": "chapter-4 configuration per outcome and fold; trees by early stopping on the inner fold",
    },
    "text": {
        "kind": "gbm_text", "names": ("GBM+text", "GBM+text (text separate)"), "second": "text separate",
        "constraints": G.text_separate_constraints, "groups": G.TEXT_GROUPS, "b3_name": "B3",
        "files": {"cv": "gbm_text_cv.json", "boot": "gbm_text_bootstrap.json", "groups": "gbm_text_input_groups.json"},
        "boot_models": ["B1 exam-name", "B2 selected", "GBM full", "B3", "GBM+text (text separate)", "GBM+text"],
        "pairs": [("GBM+text", "B3"), ("GBM+text", "GBM full"), ("GBM+text", "GBM+text (text separate)"),
                  ("GBM+text (text separate)", "B3"), ("GBM+text", "B1 exam-name")],
        "group_note": "GBM+text configuration per outcome and fold; trees by early stopping on the inner fold",
    },
}


def gbm_settings(selected: dict, configs: list) -> dict:
    return {**S.settings_dict(), "selected_b2": selected, "gbm_configs": configs, "gbm_inner_fold": "(k + 1) mod 5",
            "lightgbm_version": lgb.__version__}


def reference_scores(processed, df, folds, fhash, ohash, debug, variant, selected, configs, log) -> dict:
    """B1 recomputed; B2 selected and B3 from the baseline checkpoints; GBM full (text variant) from the structured run."""
    oof = {}
    run_cv(df, folds, "B1 exam-name", score_b1, S.OUTCOMES, S.SEED, oof)
    base = CK.run_dir(processed, "baselines", fhash, ohash, S.settings_dict(), debug)
    b2 = CK.load(base / "B2_selected.npz")
    b3_parts = [CK.load(base / f"b3_fold{k}.npz") for k in range(S.N_FOLDS)]
    if b2 is None or any(p is None for p in b3_parts):
        raise D.CheckFailed("baseline checkpoints not found: run scripts/11_baselines.py first (with the same --debug-frac)")
    name_b3 = VARIANTS[variant]["b3_name"]
    for outcome in S.OUTCOMES:
        oof[("B2 selected", outcome)] = b2[outcome]
        b3 = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            b3[folds == k] = b3_parts[k][outcome]
        oof[(name_b3, outcome)] = b3
    if variant == "text":
        structured = CK.run_dir(processed, "gbm_structured", fhash, ohash, gbm_settings(selected, configs), debug)
        for outcome, label in S.OUTCOMES.items():
            parts = [CK.load(structured / f"{label}_fold{k}.npz") for k in range(S.N_FOLDS)]
            if any(p is None for p in parts):
                raise D.CheckFailed("GBM full checkpoints not found: run scripts/12_gbm.py --variant structured first")
            score = np.full(len(df), np.nan)
            for k in range(S.N_FOLDS):
                score[folds == k] = parts[k]["full"]
            oof[("GBM full", outcome)] = score
    log("reference scores loaded: " + ", ".join(sorted({m for m, _ in oof})))
    return oof


def cross_fitted_b3(df, reader, folds, selected, cache: Path, log) -> dict:
    """(outer k, fold j) -> {outcome: B3 scores of fold j from the model trained without folds k and j}."""
    cross = {}
    for a in range(S.N_FOLDS):
        for b in range(a + 1, S.N_FOLDS):
            path = cache / f"b3_cross_{a}{b}.npz"
            saved = CK.load(path)
            if saved is None:
                out = T.fit_score(df, reader, selected, (folds != a) & (folds != b), S.SEED + 100 + 10 * a + b,
                                  {"a": folds == a, "b": folds == b}, {o: S.B3_C for o in S.OUTCOMES}, f"pair {a}{b}", log=log)
                saved = {f"{n}|{o}": s for n in ("a", "b") for o, s in out[n].items()}
                CK.save(path, saved)
            else:
                log(f"pair {a}{b}: loaded from checkpoint")
            cross[(b, a)] = {o: saved[f"a|{o}"] for o in S.OUTCOMES}     # outer b, training fold a
            cross[(a, b)] = {o: saved[f"b|{o}"] for o in S.OUTCOMES}     # outer a, training fold b
    return cross


def design_for(df, folds, outcome, fold, selected, levels, base_cache: dict, text_ctx):
    use_f5 = selected[outcome]["use_f5"]
    if use_f5 not in base_cache:
        base_cache[use_f5] = G.design_gbm(df, use_f5, levels)
    X = base_cache[use_f5].copy() if text_ctx is not None else base_cache[use_f5]
    if text_ctx is not None:
        X["b3_logit"], X["exam_rate_logit"] = G.text_inputs(fold, outcome, df, folds, text_ctx["b3"][outcome], text_ctx["cross"])
    return X


def run(processed: Path, results_dir: Path, repo: Path, variant: str = "structured", debug_frac: float | None = None,
        overwrite: bool = False, n_boot: int = S.N_BOOT, groups: bool = True, prov: dict | None = None, log=print) -> dict:
    t0 = time.time()
    v = VARIANTS[variant]
    debug = debug_frac is not None
    out_files = {k: results_dir / "models" / name for k, name in v["files"].items()}
    if not groups:
        out_files.pop("groups")
    if not debug and not overwrite:
        existing = [p.name for p in out_files.values() if p.exists()]
        if existing:
            raise FileExistsError(f"{existing} exist already. Use --overwrite after checking them.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/12_gbm.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    configs = G.draw_configs()
    levels = G.category_levels(df)
    settings = {**gbm_settings(selected, configs), "variant": variant}
    if variant == "text":
        settings["text_inputs"] = "out-of-fold B3 score (logit) and exam rate (logit), cross-fitted"
    cache = CK.run_dir(processed, v["kind"], fhash, ohash, gbm_settings(selected, configs), debug)
    write = lambda path, payload: R.write_results(path, payload, prov=prov, settings=settings, data_versions=versions,  # noqa: E731
                                                  fold_hash=fhash, debug=debug, overwrite=overwrite, log=log)

    # 2-3. reference scores, text inputs
    oof = reference_scores(processed, df, folds, fhash, ohash, debug, variant, selected, configs, log)
    text_ctx = None
    if variant == "text":
        reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
        text_ctx = {"b3": {o: oof[("B3", o)] for o in S.OUTCOMES}, "cross": cross_fitted_b3(df, reader, folds, selected, cache, log)}
        log(f"cross-fitted B3 ready after {(time.time() - t0) / 60:.1f} min")

    # 4. nested CV
    first, second = v["names"]
    base_cache, choices = {}, []
    for outcome, label in S.OUTCOMES.items():
        for name in v["names"]:
            oof[(name, outcome)] = np.full(len(df), np.nan)
        y_all = df[outcome].to_numpy()
        for fold in range(S.N_FOLDS):
            path, meta = cache / f"{label}_fold{fold}.npz", cache / f"{label}_fold{fold}.json"
            saved = CK.load(path)
            if saved is not None and meta.is_file():
                choice = json.loads(meta.read_text(encoding="utf-8"))
                log(f"{label} fold {fold}: loaded from checkpoint")
            else:
                tf = time.time()
                X_all = design_for(df, folds, outcome, fold, selected, levels, base_cache, text_ctx)
                scores, choice, model = G.nested_fold(X_all, y_all, folds, fold, configs, v["second"], v["constraints"], label)
                choice["minutes"] = round((time.time() - tf) / 60, 1)
                saved = {"full": scores["full"], "second": scores[v["second"]]}
                if fold == 0:
                    model.booster_.save_model(str(cache / f"{label}_fold0_full_model.txt"))
                CK.save(path, saved)
                meta.write_text(json.dumps(choice), encoding="utf-8")
                log(f"{label} fold {fold}: config {choice['config']}, {choice['trees_full']} trees, {choice['minutes']} min")
            oof[(first, outcome)][folds == fold] = saved["full"]
            oof[(second, outcome)][folds == fold] = saved["second"]
            choices.append(choice)
    log(pd.DataFrame(choices).to_string(index=False))
    log(f"nested CV done after {(time.time() - t0) / 60:.1f} min")

    # 5. table, entry rule, comparison with the development results
    rows = []
    for (name, outcome), score in oof.items():
        rows += M.fold_rows(name, S.OUTCOMES[outcome], df[outcome], score, folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=sorted(v["names"]))
    log(table.to_string(index=False))
    log(pd.DataFrame(entry).to_string(index=False))
    differences = [] if debug else R.compare_with_existing(out_files["cv"], table)
    log("comparison with the existing results file: " + ("skipped (debug run)" if debug else "identical" if not differences else f"{len(differences)} differences"))
    for line in differences:
        log("  " + line)
    cv_payload = {"summary": table.to_dict("records"), "entry_rule_vs_B1": entry, "configs": configs, "choices": choices,
                  "selected_b2": {S.OUTCOMES[o]: s for o, s in selected.items()}, "differences_to_previous_file": differences}
    if variant == "text":
        cv_payload["b3_C"] = {label: S.B3_C for label in S.OUTCOMES.values()}
        cv_payload["convergence_warnings"] = {k: M.show(n) for k, n in CONVERGENCE.items()}
    write(out_files["cv"], cv_payload)

    # 6. bootstrap
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    boot_rows = []
    for outcome, label in S.OUTCOMES.items():
        if int(df[outcome].sum()) < 10:
            raise D.CheckFailed(f"{label}: fewer than 10 positives, no bootstrap")
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in v["boot_models"]}, df[outcome], folds, codes, n_subjects,
                                     label, v["boot_models"], v["pairs"], n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in v["pairs"]]].to_string(index=False))
    write(out_files["boot"], {"models": v["boot_models"], "pairs": v["pairs"], "n_boot": n_boot,
                              "format": "(estimate, ci_low, ci_high), percentage points", "rows": boot_rows})
    result = {"table": table, "entry": entry, "bootstrap": boot_rows, "differences": differences, "choices": choices, "oof": oof}
    if not groups:
        log(f"Done in {(time.time() - t0) / 60:.1f} min (input groups skipped)")
        return result

    # 7a. SHAP share per input (fold 0, full model, seeded sample of fold-0 reports)
    idx = np.flatnonzero(folds == 0)
    sample = np.random.default_rng(S.SEED).choice(idx, size=min(SHAP_SAMPLE, len(idx)), replace=False)
    shap = {}
    for outcome, label in S.OUTCOMES.items():
        X = design_for(df, folds, outcome, 0, selected, levels, base_cache, text_ctx).iloc[sample]
        shap[label] = G.shap_shares(lgb.Booster(model_file=str(cache / f"{label}_fold0_full_model.txt")), X)
    shap_table = pd.DataFrame(shap)
    log(shap_table.round(1).sort_values("reference", ascending=False).to_string())

    # 7b. input groups: without the group / the group alone (same configuration, trees by early stopping)
    choice_of = {(c["outcome"], c["fold"]): c for c in choices}
    group_dir = cache / "groups"
    group_dir.mkdir(exist_ok=True)
    group_oof = {}
    for outcome, label in S.OUTCOMES.items():
        for fold in range(S.N_FOLDS):
            path = group_dir / f"{label}_fold{fold}.npz"
            saved = CK.load(path)
            if saved is None:
                tf = time.time()
                X_all = design_for(df, folds, outcome, fold, selected, levels, base_cache, text_ctx)
                params = configs[choice_of[(label, fold)]["config"]]
                saved = G.group_refits(X_all, df[outcome].to_numpy(), folds, fold, params, v["groups"])
                CK.save(path, saved)
                log(f"{label} fold {fold}: {len(saved)} group refits in {(time.time() - tf) / 60:.1f} min")
            else:
                log(f"{label} fold {fold}: group refits loaded from checkpoint")
            for key, score in saved.items():
                group_oof.setdefault((key, outcome), np.full(len(df), np.nan))[folds == fold] = score
    group_rows = []
    for outcome, label in S.OUTCOMES.items():
        keys = sorted({k for k, o in group_oof if o == outcome})
        rankings = {"full": BT.prepare_ranking(oof[(first, outcome)], df[outcome], folds, codes, S.SEED),
                    **{k: BT.prepare_ranking(group_oof[(k, outcome)], df[outcome], folds, codes, S.SEED) for k in keys}}
        point, draws = BT.bootstrap_models(rankings, n_subjects, n_boot, S.SEED)
        share = shap_table[label]
        text_cols = [c for c in G.TEXT_COLUMNS if c in share.index]
        for group, columns in v["groups"].items():
            if f"without|{group}" not in rankings:
                continue
            columns = [c for c in share.index if c not in text_cols] if columns is None else [c for c in columns if c in share.index]
            loss = BT.interval(point["full"][1, 0] - point[f"without|{group}"][1, 0],
                               draws["full"][:, 1, 0] - draws[f"without|{group}"][:, 1, 0])
            group_rows.append({"outcome": label, "group": group,
                               "recall@3 alone": round(float(point[f"alone|{group}"][1, 0]), 2),
                               "recall@3 lost without [95% CI]": loss, "unique information": bool(loss[1] > 0),
                               "SHAP share %": round(float(share.loc[columns].sum()), 1)})
    group_table = pd.DataFrame(group_rows)
    for label in S.OUTCOMES.values():
        log(group_table[group_table["outcome"] == label].sort_values("recall@3 alone", ascending=False).to_string(index=False))
    write(out_files["groups"], {
        "groups": {g: (c if c is not None else "all except the two scores") for g, c in v["groups"].items()},
        "rows": group_rows, "shap_share_fold0_%": {c: shap_table[c].dropna().round(1).to_dict() for c in shap_table},
        "format": "(estimate, ci_low, ci_high), percentage points of recall at 3 %; SHAP: mean |SHAP| share, fold 0",
        "note": v["group_note"]})
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {**result, "groups": group_rows, "shap": shap_table}


def run_sensitivity_s3(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None,
                       overwrite: bool = False, n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """S3: GBM full with the admission / care-setting columns against GBM full of the structured run."""
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "sensitivity_S3_gbm.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/12_gbm.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    configs = G.draw_configs()
    levels = G.category_levels(df)
    structured = CK.run_dir(processed, "gbm_structured", fhash, ohash, gbm_settings(selected, configs), debug)
    oof = {}
    run_cv(df, folds, "B1 exam-name", score_b1, S.OUTCOMES, S.SEED, oof)
    for outcome, label in S.OUTCOMES.items():
        parts = [CK.load(structured / f"{label}_fold{k}.npz") for k in range(S.N_FOLDS)]
        if any(p is None for p in parts):
            raise D.CheckFailed("GBM full checkpoints not found: run scripts/12_gbm.py --variant structured first")
        score = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            score[folds == k] = parts[k]["full"]
        oof[("GBM full", outcome)] = score
    dfv = SN.add_s3_columns(df, processed)
    s3_levels = SN.s3_levels(dfv)
    sens_settings = SN.sensitivity_settings("S3")
    settings = {**gbm_settings(selected, configs), **sens_settings, "variant": "structured"}
    cache = CK.run_dir(processed, "gbm_structured_S3", fhash, ohash, settings, debug)
    name, base_cache, choices = "GBM full [S3]", {}, []
    for outcome, label in S.OUTCOMES.items():
        oof[(name, outcome)] = np.full(len(df), np.nan)
        y_all = dfv[outcome].to_numpy()
        for fold in range(S.N_FOLDS):
            path, meta = cache / f"{label}_fold{fold}.npz", cache / f"{label}_fold{fold}.json"
            saved = CK.load(path)
            if saved is not None and meta.is_file():
                choice = json.loads(meta.read_text(encoding="utf-8"))
                log(f"{label} fold {fold}: loaded from checkpoint")
            else:
                tf = time.time()
                use_f5 = selected[outcome]["use_f5"]
                if use_f5 not in base_cache:
                    base_cache[use_f5] = SN.add_s3_gbm(G.design_gbm(dfv, use_f5, levels), dfv, s3_levels)
                scores, choice, _ = G.nested_fold(base_cache[use_f5], y_all, folds, fold, configs, None, None, label)
                choice["minutes"] = round((time.time() - tf) / 60, 1)
                saved = {"full": scores["full"]}
                CK.save(path, saved)
                meta.write_text(json.dumps(choice), encoding="utf-8")
                log(f"{label} fold {fold}: config {choice['config']}, {choice['trees_full']} trees, {choice['minutes']} min")
            oof[(name, outcome)][folds == fold] = saved["full"]
            choices.append(choice)
    rows = []
    for m in ("B1 exam-name", "GBM full", name):
        for outcome in S.OUTCOMES:
            rows += M.fold_rows(m, S.OUTCOMES[outcome], df[outcome], oof[(m, outcome)], folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=[name])
    log(table.to_string(index=False))
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    models, pairs = ["B1 exam-name", "GBM full", name], [(name, "GBM full"), (name, "B1 exam-name")]
    boot_rows = []
    for outcome, olabel in S.OUTCOMES.items():
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in models}, df[outcome], folds, codes, n_subjects,
                                     olabel, models, pairs, n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in pairs]].to_string(index=False))
    R.write_results(out_file, {"sensitivity": sens_settings, "reference_model": "GBM full", "summary": table.to_dict("records"),
                               "entry_rule_vs_B1": entry, "configs": configs, "choices": choices, "pairs": pairs,
                               "n_boot": n_boot, "format": "(estimate, ci_low, ci_high), percentage points",
                               "bootstrap": boot_rows},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "entry": entry, "bootstrap": boot_rows, "oof": oof}


def wp8_inputs(df: pd.DataFrame, processed: Path, ohash: str, debug: bool, log=print) -> pd.DataFrame:
    """T1, T3 and T4 of protocol 6l-b for every report (patient history and the report's own text; no labels)."""
    spec = importlib.util.spec_from_file_location("wp8_round2_checks_gbm", REPO_ROOT / "tools" / "wp8_round2_checks.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    extra = tool.dataset_columns(df, processed)
    props = tool.pass_three(df, processed, ohash[:12], debug, log)
    frame = pd.concat([df[["subject_id", "main_exam_name", "comparison_category"]], extra, props], axis=1)
    flags = W2.trigger_flags(frame)
    out = pd.DataFrame({f"wp8_{k.lower()}": flags[k].astype("int8") for k in WP8_INPUTS}, index=df.index)
    log("WP8 inputs: " + ", ".join(f"{c} {M.show(int(out[c].sum()))}" for c in out.columns))
    return out


def adoption(boot_rows: list, pair: tuple) -> dict:
    """Protocol 6l: recall at 3 % higher by at least 1 point with the paired interval above 0 in at least 2 outcomes."""
    key = f"{pair[0]} - {pair[1]}"
    per_outcome = {}
    for r in boot_rows:
        if r["capacity_%"] == 3 and r["metric"] == "recall_%" and key in r:
            est, low, _high = r[key]
            per_outcome[r["outcome"]] = bool(est >= ADOPT_POINTS and low > 0)
    return {"per_outcome": per_outcome, "adopted": sum(per_outcome.values()) >= ADOPT_MIN_OUTCOMES,
            "rule": "recall at 3 % at least +1 point, paired 95 % interval above 0, in at least two of three outcomes"}


def run_wp8_build(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None,
                  overwrite: bool = False, n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """GBM+text with the WP8 inputs T1, T3, T4 against GBM+text of the text run (protocol 6l-c)."""
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "wp8_gbm_text_build.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/12_gbm.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    configs = G.draw_configs()
    levels = G.category_levels(df)
    text_cache = CK.run_dir(processed, "gbm_text", fhash, ohash, gbm_settings(selected, configs), debug)
    oof = reference_scores(processed, df, folds, fhash, ohash, debug, "text", selected, configs, log)
    for outcome, label in S.OUTCOMES.items():
        parts = [CK.load(text_cache / f"{label}_fold{k}.npz") for k in range(S.N_FOLDS)]
        if any(p is None for p in parts):
            raise D.CheckFailed("GBM+text checkpoints not found: run scripts/12_gbm.py --variant text first")
        score = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            score[folds == k] = parts[k]["full"]
        oof[("GBM+text", outcome)] = score
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    text_ctx = {"b3": {o: oof[("B3", o)] for o in S.OUTCOMES}, "cross": cross_fitted_b3(df, reader, folds, selected, text_cache, log)}
    extra = wp8_inputs(df, processed, ohash, debug, log)
    settings = {**gbm_settings(selected, configs), "variant": "text", "wp8_inputs": list(extra.columns),
                "wp8_version": W2.ROUND2_VERSION}
    cache = CK.run_dir(processed, "gbm_text_wp8", fhash, ohash, settings, debug)
    base_cache, choices = {}, []
    for outcome, label in S.OUTCOMES.items():
        oof[(WP8_NAME, outcome)] = np.full(len(df), np.nan)
        y_all = df[outcome].to_numpy()
        for fold in range(S.N_FOLDS):
            path, meta = cache / f"{label}_fold{fold}.npz", cache / f"{label}_fold{fold}.json"
            saved = CK.load(path)
            if saved is not None and meta.is_file():
                choice = json.loads(meta.read_text(encoding="utf-8"))
                log(f"{label} fold {fold}: loaded from checkpoint")
            else:
                tf = time.time()
                X_all = design_for(df, folds, outcome, fold, selected, levels, base_cache, text_ctx)
                for column in extra.columns:
                    X_all[column] = extra[column].to_numpy()
                scores, choice, _ = G.nested_fold(X_all, y_all, folds, fold, configs, None, None, label)
                choice["minutes"] = round((time.time() - tf) / 60, 1)
                saved = {"full": scores["full"]}
                CK.save(path, saved)
                meta.write_text(json.dumps(choice), encoding="utf-8")
                log(f"{label} fold {fold}: config {choice['config']}, {choice['trees_full']} trees, {choice['minutes']} min")
            oof[(WP8_NAME, outcome)][folds == fold] = saved["full"]
            choices.append(choice)
    models = ["B1 exam-name", "B3", "GBM+text", WP8_NAME]
    rows = []
    for m in models:
        for outcome in S.OUTCOMES:
            rows += M.fold_rows(m, S.OUTCOMES[outcome], df[outcome], oof[(m, outcome)], folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=[WP8_NAME])
    log(table.to_string(index=False))
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    pairs = [(WP8_NAME, "GBM+text"), (WP8_NAME, "B3"), (WP8_NAME, "B1 exam-name")]
    boot_rows = []
    for outcome, olabel in S.OUTCOMES.items():
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in models}, df[outcome], folds, codes, n_subjects,
                                     olabel, models, pairs, n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in pairs]].to_string(index=False))
    decision = adoption(boot_rows, pairs[0])
    log(f"adoption rule: {decision}")
    R.write_results(out_file, {"wp8_inputs": list(extra.columns), "reference_model": "GBM+text",
                               "summary": table.to_dict("records"), "entry_rule_vs_B1": entry, "configs": configs,
                               "choices": choices, "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "adoption": decision},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "entry": entry, "bootstrap": boot_rows, "adoption": decision, "oof": oof}


def within_fold_pct(score: np.ndarray, folds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Percentile rank (0, 1] of ``score`` among the rows of ``mask`` in the same fold; NaN outside ``mask``."""
    out = np.full(len(score), np.nan)
    for f in np.unique(folds[mask]):
        rows = mask & (folds == f)
        out[rows] = pd.Series(score[rows]).rank(method="average", pct=True).to_numpy()
    return out


def zone_of(b3_seen: np.ndarray, folds: np.ndarray, share: float = ZONE_SHARE) -> np.ndarray:
    """Top ``share`` of every fold by the B3 score as seen by one outer fold (seeded ties as P5)."""
    zone = np.zeros(len(b3_seen), dtype=bool)
    for f in np.unique(folds):
        idx = np.flatnonzero(folds == f)
        order = M.rank_order(b3_seen[idx], S.SEED + int(f))
        zone[idx[order[:int(round(share * len(idx)))]]] = True
    return zone


def cascade_score(zone_test: np.ndarray, inside: np.ndarray, outside: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Zone reports ordered by ``inside``, all above the other reports, which keep the order of ``outside``."""
    top = within_fold_pct(inside, folds, zone_test)
    rest = within_fold_pct(outside, folds, ~zone_test)
    return np.where(zone_test, 1.0 + top, rest)


def run_cascade(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None,
                overwrite: bool = False, n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    """Protocol 6p: re-ranking of the top 20 % zone against GBM+text."""
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / "cascade_cv.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/12_gbm.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = load_selected(results_dir, fhash)
    configs = G.draw_configs()
    levels = G.category_levels(df)
    text_cache = CK.run_dir(processed, "gbm_text", fhash, ohash, gbm_settings(selected, configs), debug)
    oof = reference_scores(processed, df, folds, fhash, ohash, debug, "text", selected, configs, log)
    for outcome, label in S.OUTCOMES.items():
        parts = [CK.load(text_cache / f"{label}_fold{k}.npz") for k in range(S.N_FOLDS)]
        if any(p is None for p in parts):
            raise D.CheckFailed("GBM+text checkpoints not found: run scripts/12_gbm.py --variant text first")
        score = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            score[folds == k] = parts[k]["full"]
        oof[("GBM+text", outcome)] = score
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    text_ctx = {"b3": {o: oof[("B3", o)] for o in S.OUTCOMES}, "cross": cross_fitted_b3(df, reader, folds, selected, text_cache, log)}
    settings = {**gbm_settings(selected, configs), "variant": "text", "cascade_zone_share": ZONE_SHARE,
                "cascade_zone_neg_frac": ZONE_NEG_FRAC}
    cache = CK.run_dir(processed, "gbm_text_cascade", fhash, ohash, settings, debug)
    ref = S.REFERENCE_OUTCOME
    zone_score = {key: {o: np.full(len(df), np.nan) for o in S.OUTCOMES} for key in ("a", "b")}
    zone_test = np.zeros(len(df), dtype=bool)
    base_cache, choices = {}, []
    for k in range(S.N_FOLDS):
        b3_seen, _rate = G.text_inputs(k, ref, df, folds, text_ctx["b3"][ref], text_ctx["cross"])
        zone = zone_of(b3_seen, folds)
        test = zone & (folds == k)
        zone_test |= test
        path_a = cache / f"zone_b3_fold{k}.npz"
        saved = CK.load(path_a)
        if saved is None:
            out = T.fit_score(df, reader, selected, zone & (folds != k), S.SEED + 200 + k, {"test": test},
                              {o: S.B3_C for o in S.OUTCOMES}, f"zone B3 fold {k}", neg_frac=ZONE_NEG_FRAC, log=log)
            saved = {o: out["test"][o] for o in S.OUTCOMES}
            CK.save(path_a, saved)
        else:
            log(f"zone B3 fold {k}: loaded from checkpoint")
        for o in S.OUTCOMES:
            zone_score["a"][o][test] = saved[o]
        for outcome, label in S.OUTCOMES.items():
            path_b, meta = cache / f"zone_gbm_{label}_fold{k}.npz", cache / f"zone_gbm_{label}_fold{k}.json"
            done = CK.load(path_b)
            if done is not None and meta.is_file():
                choice = json.loads(meta.read_text(encoding="utf-8"))
                log(f"zone GBM {label} fold {k}: loaded from checkpoint")
            else:
                tf = time.time()
                X_all = design_for(df, folds, outcome, k, selected, levels, base_cache, text_ctx)
                y_all = df[outcome].to_numpy()
                scores, choice, _ = G.nested_fold(X_all[zone], y_all[zone], folds[zone], k, configs, None, None, label)
                choice["minutes"] = round((time.time() - tf) / 60, 1)
                done = {"full": scores["full"]}
                CK.save(path_b, done)
                meta.write_text(json.dumps(choice), encoding="utf-8")
                log(f"zone GBM {label} fold {k}: config {choice['config']}, {choice['trees_full']} trees, {choice['minutes']} min")
            zone_score["b"][outcome][test] = done["full"]
            choices.append(choice)
    log(f"zone: {M.show(int(zone_test.sum()))} reports; reference positives in the zone "
        f"{M.rate_or_hidden(df.loc[zone_test, ref].sum(), df[ref].sum())} %")
    for outcome in S.OUTCOMES:
        gbm = oof[("GBM+text", outcome)]
        a_rank = within_fold_pct(zone_score["a"][outcome], folds, zone_test)
        g_rank = within_fold_pct(gbm, folds, zone_test)
        inside = {"control": gbm, "a": zone_score["a"][outcome], "a+": (a_rank + g_rank) / 2.0, "b": zone_score["b"][outcome]}
        for key, name in CASCADE.items():
            oof[(name, outcome)] = cascade_score(zone_test, inside[key], gbm, folds)
    models = ["B1 exam-name", "B3", "GBM+text", *CASCADE.values()]
    rows = []
    for m in models:
        for outcome in S.OUTCOMES:
            rows += M.fold_rows(m, S.OUTCOMES[outcome], df[outcome], oof[(m, outcome)], folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=list(CASCADE.values()))
    log(table.to_string(index=False))
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    pairs = [(name, "GBM+text") for name in CASCADE.values()]
    boot_rows = []
    for outcome, olabel in S.OUTCOMES.items():
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in models}, df[outcome], folds, codes, n_subjects,
                                     olabel, models, pairs, n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in pairs]].to_string(index=False))
    decisions = {name: adoption(boot_rows, (name, "GBM+text")) for name in CASCADE.values() if name != CASCADE["control"]}
    qualifying = [n for n, d in decisions.items() if d["adopted"]]
    mean_recall = {n: float(table[(table["model"] == n) & (table["capacity_%"] == 3)]["recall_%"].mean()) for n in qualifying}
    chosen = max(mean_recall, key=mean_recall.get) if mean_recall else None
    log(f"adoption: {decisions}; chosen: {chosen or 'none'}")
    R.write_results(out_file, {"variants": CASCADE, "reference_model": "GBM+text", "zone": {
                                   "share": "top 20 % of every fold by the reference B3 score as seen by the outer fold",
                                   "training_negatives": "25 % of the zone negatives, inverse-probability weights"},
                               "summary": table.to_dict("records"), "entry_rule_vs_B1": entry, "configs": configs,
                               "choices": choices, "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "adoption": decisions, "chosen": chosen},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "bootstrap": boot_rows, "adoption": decisions, "chosen": chosen, "oof": oof}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GBM in nested grouped CV (official runs of notebooks 06 and 07).")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--debug-frac", type=float, default=None, help="quick test on this share of train patients; writes nothing")
    parser.add_argument("--n-boot", type=int, default=S.N_BOOT)
    parser.add_argument("--no-groups", action="store_true", help="skip SHAP and the input-group refits")
    parser.add_argument("--overwrite", action="store_true", help="replace existing results files (after checking them)")
    parser.add_argument("--sensitivity", choices=["S3"], default=None,
                        help="S3 sensitivity (with --variant structured); the structured run must exist")
    parser.add_argument("--wp8", action="store_true",
                        help="WP8 build (with --variant text): GBM+text with the inputs T1, T3, T4; the text run must exist")
    parser.add_argument("--cascade", action="store_true",
                        help="cascade (with --variant text): re-rank the top 20 %% zone; the text run must exist")
    args = parser.parse_args(argv)
    if args.cascade and (args.variant != "text" or args.sensitivity or args.wp8):
        parser.error("--cascade requires --variant text, without --sensitivity or --wp8")
    if args.sensitivity and args.variant != "structured":
        parser.error("--sensitivity S3 requires --variant structured")
    if args.wp8 and (args.variant != "text" or args.sensitivity):
        parser.error("--wp8 requires --variant text and no --sensitivity")

    from addenda.config import load_config

    try:
        if args.cascade:
            run_cascade(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac,
                        args.overwrite, args.n_boot)
        elif args.wp8:
            run_wp8_build(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac,
                          args.overwrite, args.n_boot)
        elif args.sensitivity:
            run_sensitivity_s3(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac,
                               args.overwrite, args.n_boot)
        else:
            run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.variant, args.debug_frac,
                args.overwrite, args.n_boot, not args.no_groups)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
