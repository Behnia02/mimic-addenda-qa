#!/usr/bin/env python3
"""GBM+text final fit: train GBM+text once on the whole train split and score every validation report, without labels.

Counterpart of scripts/16_encoder_final.py and scripts/17_b3_final.py. It needs the B3 final fit (script 17) first.

GBM+text (protocol 6e) is LightGBM on the structured inputs plus two text inputs, both cross-fitted so that no report
is scored by a model that saw its own label:
  b3_logit        train rows: the out-of-fold B3 score of the main CV run (``b3_fold{k}.npz``, model trained without
                  the report's fold); validation rows: the score of the B3 final fit (script 17).
  exam_rate_logit train rows: smoothed rate of the exam learned on the other train folds (``design.exam_rate_nested``);
                  validation rows: learned on the whole train split.

Configuration and number of trees come from the frozen RULE A, read from results/models/gbm_text_cv.json (nothing is
tuned here): per outcome, the configuration chosen by most of the five outer folds (a tie goes to the configuration
with the higher mean ``inner_recall@3_best`` of the folds that chose it; then the lower index); trees = median of the
five ``trees_full`` x 5/4 (five fifths of train instead of four fifths), rounded to the nearest integer. The rule needs
the approval of the group before any validation result is read. The json must belong to the same folds, the same
selected B2 sets and the same drawn configurations as this run, or the run stops.

Category levels are fixed on train only. No validation label is used to fit or to score: the validation frame holds no
outcome column (the loader of script 17 refuses files that do), and the train loader of the CV (``data.load_train_cohort``,
unchanged) is the only place where validation labels pass through memory, as stated in script 17.

Outputs (local only, never committed; see processed/):
  model_runs/gbmtextfinal_<fold hash>_<order hash>_<key>_<full|debug>/gbm_text_final_model.joblib, final_meta.json
  scores/gbm_text_final_<order hash>_<key>_<full|debug>_validation.parquet  (note_id, split, score_reference, score_c1, score_c3)

Only the validation split is scored; the test split is refused (it is scored once, after the validation selection).
A real run stops unless this script, its tests, script 17 (imported) and src/addenda are committed and unchanged. A debug
run (--debug-frac) uses a seeded sample of train patients and of validation reports, writes files marked ``debug`` and
needs no commit. Re-running the same command resumes with the same checks as script 17.

Usage (repository root):
  python scripts/18_gbm_text_final.py --debug-frac 0.05    # rehearsal
  python scripts/18_gbm_text_final.py                      # real run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from addenda.models import checkpoints as CK
from addenda.models import cohort as C
from addenda.models import data as D
from addenda.models import design as DS
from addenda.models import folds as F
from addenda.models import gbm as G
from addenda.models import results as R
from addenda.models import settings as S

SCRIPT_VERSION = "0.1.1"
REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("validation",)
GUARDED = ("scripts/17_b3_final.py", "scripts/18_gbm_text_final.py", "tests/test_gbm_text_final.py", "src/addenda")
RULE_FILE = "gbm_text_cv.json"


def load_script_17():
    spec = importlib.util.spec_from_file_location("b3_final", Path(__file__).resolve().parent / "17_b3_final.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------------- rule A

def rule_a_for(choices: list, label: str) -> dict:
    """Rule A for one outcome label from the ``choices`` rows of gbm_text_cv.json."""
    rows = [c for c in choices if c["outcome"] == label]
    if sorted(c["fold"] for c in rows) != list(range(S.N_FOLDS)):
        raise D.CheckFailed(f"{RULE_FILE}: expected one choice per fold for '{label}'")
    votes = Counter(c["config"] for c in rows)
    top = max(votes.values())
    tied = [k for k, v in votes.items() if v == top]
    mean_inner = {k: float(np.mean([c["inner_recall@3_best"] for c in rows if c["config"] == k])) for k in tied}
    config = sorted(tied, key=lambda k: (-mean_inner[k], k))[0]
    trees_median = float(np.median([c["trees_full"] for c in rows]))
    return {"config": int(config), "votes": dict(sorted(votes.items())), "tied": sorted(tied),
            "mean_inner_recall_at_3_of_tied": {int(k): round(v, 4) for k, v in mean_inner.items()},
            "median_trees_full": trees_median, "trees": int(np.floor(trees_median * S.N_FOLDS / (S.N_FOLDS - 1) + 0.5))}


def frozen_rule(path: Path, fold_hash: str, selected: dict) -> dict:
    """{outcome column: rule A + the parameters of the configuration}, after checking the json belongs to this run."""
    if not path.is_file():
        raise D.CheckFailed(f"{path} not found")
    saved = json.loads(path.read_text(encoding="utf-8"))
    configs = G.draw_configs()
    if saved.get("fold_assignment_sha256") != fold_hash:
        raise D.CheckFailed(f"{path.name} was computed on other folds")
    if saved.get("settings", {}).get("variant") != "text":
        raise D.CheckFailed(f"{path.name} is not the GBM+text run")
    if saved["settings"].get("gbm_configs") != configs:
        raise D.CheckFailed(f"{path.name}: the drawn GBM configurations differ from the current settings")
    if saved.get("settings", {}).get("selected_b2") != {o: selected[o] for o in S.OUTCOMES}:
        raise D.CheckFailed(f"{path.name}: the selected B2 sets differ from ablation_b2.json")
    rule = {}
    for outcome, label in S.OUTCOMES.items():
        one = rule_a_for(saved["choices"], label)
        params = configs[one["config"]]
        for row in saved["choices"]:                            # the rows must carry the parameters of their configuration
            if row["outcome"] == label and any(row[k] != v for k, v in configs[row["config"]].items()):
                raise D.CheckFailed(f"{path.name}: choice parameters do not match configuration {row['config']}")
        rule[outcome] = {**one, "params": params}
    return rule


# ---------------------------------------------------------------------------------------------------- inputs

def check_probabilities(values, name: str) -> None:
    """Stop unless every value is a finite probability; ``DS.logit`` clips, so bad values would pass unnoticed."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise D.CheckFailed(f"{name}: scores are missing, not finite or outside [0, 1]")


def load_b3_oof(processed: Path, df: pd.DataFrame, fold_hash: str, order_hash: str) -> dict:
    """Out-of-fold B3 score of every train report, per outcome column, from the main CV run (all five folds)."""
    base = CK.run_dir(processed, "baselines", fold_hash, order_hash, S.settings_dict(), False)
    folds = df["fold"].to_numpy()
    out = {o: np.full(len(df), np.nan) for o in S.OUTCOMES}
    for k in range(S.N_FOLDS):
        part = CK.load(base / f"b3_fold{k}.npz")
        if part is None:
            raise D.CheckFailed(f"{base.name}/b3_fold{k}.npz not found: run scripts/11_baselines.py first")
        for outcome in S.OUTCOMES:
            if len(part[outcome]) != int((folds == k).sum()):
                raise D.CheckFailed(f"b3_fold{k}.npz: {len(part[outcome])} scores for {(folds == k).sum()} reports")
            out[outcome][folds == k] = part[outcome]
    for outcome, values in out.items():
        check_probabilities(values, f"B3 out-of-fold scores ({outcome})")
    return out


def find_b3_final(processed: Path, order_hash: str) -> Path:
    found = sorted((processed / "scores").glob(f"b3_final_{order_hash[:12]}_*_full_validation.parquet"))
    if len(found) != 1:
        raise D.CheckFailed(f"expected exactly one B3 final scores file for train order {order_hash[:12]}, found {len(found)}: "
                            "run scripts/17_b3_final.py first")
    return found[0]


def b3_validation_logits(path: Path, note_ids) -> dict:
    """Logit of the B3 final score of each validation report (joined by note_id), per outcome column."""
    table = pd.read_parquet(path).set_index("note_id")
    ids = pd.Index(note_ids)
    if not ids.isin(table.index).all():
        raise D.CheckFailed(f"{path.name} lacks some of the validation reports")
    table = table.loc[ids]
    for label in S.OUTCOMES.values():
        check_probabilities(table[f"score_{label}"].to_numpy(), f"{path.name} score_{label}")
    return {o: DS.logit(table[f"score_{label}"].to_numpy()) for o, label in S.OUTCOMES.items()}


def make_matrix(frame: pd.DataFrame, use_f5: bool, levels: dict, b3_logit, rate_logit) -> pd.DataFrame:
    """Inputs of one outcome. A category that train does not have becomes missing (NaN), as in the CV; pandas warns."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Constructing a Categorical with a dtype")
        X = G.design_gbm(frame, use_f5, levels)
    X["b3_logit"], X["exam_rate_logit"] = b3_logit, rate_logit
    return X


# ---------------------------------------------------------------------------------------------------- fit and score

def fit_final(train: pd.DataFrame, val: pd.DataFrame, b3_oof: dict, b3_val: dict, selected: dict, rule: dict, log=print):
    """One GBM+text per outcome on the whole train split (no early stopping: the trees come from rule A).

    Returns (fitted models, scores of the validation reports per outcome, category levels).
    """
    levels = G.category_levels(train)
    unseen = int((~val["main_exam_name"].astype("string").fillna("missing").isin(levels["main_exam_name"])).sum())
    log(f"validation reports with an exam name that train does not have (scored as missing): {unseen:,}")
    models, scores = {}, {}
    for outcome, label in S.OUTCOMES.items():
        t0 = time.time()
        rate_train, rate_val = DS.exam_rate_nested(train, val, outcome)
        use_f5 = selected[outcome]["use_f5"]
        X_train = make_matrix(train, use_f5, levels, DS.logit(b3_oof[outcome]), rate_train)
        X_val = make_matrix(val, use_f5, levels, b3_val[outcome], rate_val)
        model = G.fit_gbm(X_train, train[outcome].to_numpy(), None, None, rule[outcome]["params"],
                          n_estimators=rule[outcome]["trees"])
        models[outcome] = model
        scores[outcome] = model.predict_proba(X_val)[:, 1]
        log(f"{label}: config {rule[outcome]['config']}, {rule[outcome]['trees']} trees, {len(X_train):,} training reports, "
            f"{(time.time() - t0) / 60:.1f} min")
    return models, scores, levels


def code_committed(repo: Path) -> bool:
    status = subprocess.run(["git", "status", "--porcelain", "--", *GUARDED], cwd=repo, capture_output=True, text=True)
    tracked = [subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=repo, capture_output=True).returncode == 0
               for f in GUARDED[:3]]
    return status.returncode == 0 and status.stdout.strip() == "" and all(tracked)


def assert_allowed(prov: dict) -> None:
    problems = []
    if not prov["code_files_committed_and_unchanged"]:
        problems.append("commit scripts/17_b3_final.py, scripts/18_gbm_text_final.py, tests/test_gbm_text_final.py and "
                        "src/addenda (unchanged) first")
    if not prov["data_tag_is_ancestor"]:
        problems.append(f"{prov['data_tag']} is not an ancestor of HEAD")
    if prov["check_local_data_returncode"] not in (0, None):
        problems.append("tools/check_local_data.py reports a problem")
    if problems:
        raise R.RefusedToWrite("final fit refused: " + "; ".join(problems))


def check_bundle(bundle: dict, expected: dict) -> None:
    found = bundle.get("fit_context")
    if found != expected:
        differs = sorted(k for k in expected if not found or found.get(k) != expected[k])
        raise RuntimeError(f"saved final model was fitted with other {differs}: move the folder away and refit")


def jsonable(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


# ---------------------------------------------------------------------------------------------------- run

def train_cohort(processed: Path, debug_frac: float | None, log=print):
    """Train cohort with its folds and the out-of-fold B3 scores; debug keeps the same seeded patients as the CV debug runs."""
    full, versions, fhash, ohash = C.prepare(processed, None, log)             # always the real folds and the real B3 run
    b3_oof = load_b3_oof(processed, full, fhash, ohash)
    if debug_frac is None:
        return full, b3_oof, versions, fhash, ohash
    subjects = F.assign_folds(full["subject_id"])
    rng = np.random.default_rng(S.SEED)
    keep = set(rng.choice(subjects["subject_id"].to_numpy(), size=int(debug_frac * len(subjects)), replace=False))
    mask = full["subject_id"].isin(keep).to_numpy()
    log(f"DEBUG run on {debug_frac:.0%} of the train patients")
    return full[mask].reset_index(drop=True), {o: v[mask] for o, v in b3_oof.items()}, versions, fhash, ohash


def run(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, split: str = "validation",
        log=print) -> dict:
    t0 = time.time()
    b3f = load_script_17()
    debug = debug_frac is not None
    if split not in SPLITS:
        raise D.CheckFailed(f"split '{split}' is not scored here: the test split is scored once, after the validation selection")
    prov = R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/18_gbm_text_final.py", SCRIPT_VERSION,
                        run_local_check=not debug)
    prov["code_files_committed_and_unchanged"] = code_committed(repo)
    if not debug:
        assert_allowed(prov)

    train, b3_oof, versions, fhash, ohash = train_cohort(processed, debug_frac, log)
    selected = C.load_selected(results_dir, fhash)
    rule = frozen_rule(results_dir / "models" / RULE_FILE, fhash, selected)
    for outcome, label in S.OUTCOMES.items():
        r = rule[outcome]
        log(f"rule A, {label}: configuration {r['config']} (votes {r['votes']}), {r['trees']} trees")
    val, val_versions = b3f.load_split_features(processed, split)
    if val_versions != versions:
        raise D.CheckFailed("the data versions of the validation files differ from those of the train files")
    if debug:
        val = b3f.debug_subsample(val, debug_frac)
    b3_file = find_b3_final(processed, ohash)
    b3_val = b3_validation_logits(b3_file, val["note_id"].to_numpy())
    val_hash = F.order_hash(val["note_id"])

    settings = {**S.settings_dict(), "script": "18_gbm_text_final", "final_fit": "whole train split, rule A",
                "rule_a": jsonable(rule), "selected_b2": jsonable(selected), "split": split,
                "validation_order_hash": val_hash, "b3_final_scores": b3_file.name, "lightgbm_version": lgb.__version__,
                "debug_frac": debug_frac}
    key, mode = CK.settings_key(settings), "debug" if debug else "full"
    folder = CK.run_dir(processed, "gbmtextfinal", fhash, ohash, settings, debug)
    out_file = processed / "scores" / f"gbm_text_final_{ohash[:12]}_{key}_{mode}_{split}.parquet"
    meta_path = folder / "final_meta.json"
    log(f"run folder: {folder.name} | train reports {len(train):,} | validation reports {len(val):,}")
    if out_file.is_file():
        b3f.check_scores_file(out_file, val["note_id"].to_numpy())
        if meta_path.is_file():
            log(f"{out_file.name} and final_meta.json exist and the scores pass the checks: nothing to do.")
            return {"scores_file": out_file, "folder": folder, "skipped": True}
        log("scores file without final_meta.json (interrupted run): scores are rebuilt from the saved model")
        out_file.unlink()

    context = {"rule_a": jsonable(rule), "selected_b2": jsonable(selected), "data_versions": jsonable(versions),
               "fold_hash": fhash, "train_order_hash": ohash, "lightgbm_version": lgb.__version__}
    model_path = folder / "gbm_text_final_model.joblib"
    if model_path.is_file():
        bundle = joblib.load(model_path)
        check_bundle(bundle, context)
        log("saved final model loaded and checked: refitting is skipped, scores are computed again from it")
        levels = bundle["levels"]
        scores = {}
        for outcome in S.OUTCOMES:
            rate_train, rate_val = DS.exam_rate_nested(train, val, outcome)
            X_val = make_matrix(val, selected[outcome]["use_f5"], levels, b3_val[outcome], rate_val)
            scores[outcome] = bundle["models"][outcome].predict_proba(X_val)[:, 1]
    else:
        models, scores, levels = fit_final(train, val, b3_oof, b3_val, selected, rule, log)
        joblib.dump({"models": models, "levels": levels, "fit_context": context}, model_path.with_name(model_path.name + ".partial"))
        model_path.with_name(model_path.name + ".partial").replace(model_path)
        for outcome, label in S.OUTCOMES.items():
            models[outcome].booster_.save_model(str(folder / f"gbm_text_final_{label}.txt"))
        log(f"final model saved: {model_path.name}")

    table = pd.DataFrame({"note_id": val["note_id"].to_numpy(), "split": split})
    for outcome, label in S.OUTCOMES.items():
        table[f"score_{label}"] = scores[outcome]
    partial = out_file.with_name(out_file.name + ".partial")
    table.to_parquet(partial, index=False)
    partial.replace(out_file)
    b3f.check_scores_file(out_file, val["note_id"].to_numpy())

    meta = {"script_version": SCRIPT_VERSION, "provenance": prov, "settings": settings, "data_versions": versions,
            "train_order_hash": ohash, "validation_order_hash": val_hash, "fold_hash": fhash,
            "training_reports": int(len(train)), "validation_reports_scored": int(len(table)), "scores_file": out_file.name,
            "rule_a": rule, "peak_memory_gb_this_process": b3f.peak_memory_gb(),
            "minutes_this_session": round((time.time() - t0) / 60, 1),
            "local_only": "never commit; the model and the scores stay on this machine"}
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"validation: {len(table):,} reports scored; validation order hash {val_hash[:12]}")
    log(f"written (local, not committed): {out_file.name}; final model kept in {folder.name}")
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    log("Nothing about individual reports was printed.")
    return {"scores_file": out_file, "folder": folder, "skipped": False, "scores": table}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GBM+text final fit on the whole train split; scores the validation split.")
    parser.add_argument("--debug-frac", type=float, default=None,
                        help="rehearsal on this share of train patients and validation reports; files marked debug")
    parser.add_argument("--split", default="validation", help="only 'validation' is accepted")
    args = parser.parse_args(argv)
    if args.debug_frac is not None and not 0 < args.debug_frac < 1:
        parser.error("--debug-frac must be between 0 and 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.split not in SPLITS:
        sys.exit("The test split is not scored by this script: it is scored once, after the validation selection "
                 "(protocol section 2). That step needs its own protocol entry first.")
    from addenda.config import load_config

    try:
        run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.split)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
