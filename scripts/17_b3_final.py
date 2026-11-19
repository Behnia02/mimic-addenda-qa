#!/usr/bin/env python3
"""B3 final fit: train B3 once on the whole train split and score every validation report, without labels.

Why: the CV scores come from five models that each saw four fifths of train. The validation selection (and the test)
need ONE model trained on all of train. This script is the B3 counterpart of scripts/16_encoder_final.py.

What it does
  1. train cohort with the checks of the CV (``prepare``: versions, folds, fold hash); selected B2 set per outcome from
     results/ablation_b2.json (same folds only);
  2. validation features and text WITHOUT any outcome: the validation loader never requests an outcome column and
     never reads the outcome of c3 (only its ids and version columns); a feature file that holds an outcome column
     stops the run. Note: the train loader of the CV (``data.load_train_cohort``, unchanged) reads the outcome
     columns of ALL reports in memory before keeping the train split, so validation labels pass through memory
     there; they are never used to fit or to score (tests/test_b3_final.py checks that the scores do not depend on them);
  3. B3 exactly as in the CV (``addenda.models.text``): word 1-2-grams + char_wb 3-5-grams + selected B2 features,
     all reference positives + 10 % of the negatives (weights x 10), liblinear, C = 1; seed = SEED + 5;
  4. the fitted vectorisers and regressions are SAVED (the CV code deletes them): the test needs the same model later;
  5. every validation report (addendum-only excluded) gets three probabilities: reference, c1, c3.

Outputs (local only, never committed; see processed/):
  model_runs/b3final_<fold hash>_<order hash>_<key>_<full|debug>/b3_final_model.joblib, final_meta.json
  scores/b3_final_<order hash>_<key>_<full|debug>_validation.parquet   (note_id, split, score_reference, score_c1, score_c3)

Only the validation split is scored. The test split is refused: it is scored once, by the locked pipeline, after the
validation selection. A real run stops unless this script, its tests and the package src/addenda are committed and
unchanged. A debug run (--debug-frac) uses a seeded sample of train patients and of validation reports, writes files
marked ``debug`` that a real run never reuses, and needs no commit. Re-running the same command resumes: a saved model
is loaded (after checking it was fitted with the same selected B2 sets and data versions), not refitted; a finished run
is skipped only if its scores file passes the checks and final_meta.json exists; a scores file without final_meta.json is
rebuilt from the saved model; a scores file that fails the checks stops the run. Nothing about individual reports is printed.

Usage (repository root):
  python scripts/17_b3_final.py --debug-frac 0.01      # rehearsal
  python scripts/17_b3_final.py                        # real run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from addenda.models import baselines as BL
from addenda.models import checkpoints as CK
from addenda.models import cohort as C
from addenda.models import data as D
from addenda.models import design as DS
from addenda.models import folds as F
from addenda.models import results as R
from addenda.models import settings as S
from addenda.models import text as T

SCRIPT_VERSION = "0.2.0"
REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("validation",)
FINAL_SEED = S.SEED + 5
GUARDED = ("scripts/17_b3_final.py", "tests/test_b3_final.py", "src/addenda")
FORBIDDEN = frozenset(S.OUTCOMES)          # the three outcome columns, c3 included


# ---------------------------------------------------------------------------------------------------- loading

def read_without_labels(path: Path) -> pd.DataFrame:
    """A feature file, refused before reading if it holds any outcome column."""
    present = FORBIDDEN & set(D.columns_of(path))
    if present:
        raise D.CheckFailed(f"{path.name} holds outcome columns {sorted(present)}: the file is not read")
    return D.read(path)


def load_split_features(processed: Path, split: str) -> tuple[pd.DataFrame, dict]:
    """Reports of ``split`` (addendum-only excluded) with all B3 inputs and NO outcome column, in dataset order.

    Same checks as ``data.load_train_cohort`` (unique ids, same row counts, data versions, R1 text, complete flags);
    the version columns of the c3 file are read, its outcome column never.
    """
    if split not in SPLITS:
        raise D.CheckFailed(f"split '{split}' is not scored here: only {SPLITS}")
    f = D.files(processed)
    missing = [k for k, p in f.items() if not p.is_file()]
    if missing:
        raise D.CheckFailed(f"Missing files {missing}: run the data-preparation scripts first.")

    def version_columns(path):
        return [c for c in D.columns_of(path) if D.is_version(c)]

    ds = D.read(f["dataset"], ["note_id", "subject_id", "main_exam_name", "n_regular_exam_lines", "age_at_report"]
                + version_columns(f["dataset"]))
    sp = D.read(f["split"], ["subject_id", "split"])
    clean = D.read(f["clean"], ["note_id", "addendum_only_report"] + version_columns(f["clean"]))
    tf, tm = read_without_labels(f["text_feat"]), read_without_labels(f["time_feat"])
    c3 = D.read(f["c3"], ["note_id"] + version_columns(f["c3"]))            # ids and versions only

    named = (("dataset", ds), ("clean", clean), ("text_features", tf), ("time_features", tm), ("c3", c3))
    for name, frame in named:
        if not frame["note_id"].is_unique:
            raise D.CheckFailed(f"duplicate note_id in {name}")
        if len(frame) != len(ds):
            raise D.CheckFailed(f"{name} has a different number of reports than the dataset")
    if not sp["subject_id"].is_unique:
        raise D.CheckFailed("duplicate subject_id in the split manifest")

    versions = {}
    for name, frame in named:
        for column in [c for c in frame.columns if D.is_version(c)]:
            versions[f"{name}.{column}"] = sorted(frame[column].astype(str).unique())
    found = {}
    for key, values in versions.items():
        found.setdefault(key.split(".", 1)[1], set()).update(values)
    for key, expected in D.EXPECTED_VERSIONS.items():
        if found.get(key) != {expected}:
            raise D.CheckFailed(f"{key}: found {sorted(found.get(key, []))}, expected {expected}")
    if found.get("provisional") != {"0"}:
        raise D.CheckFailed("text features are provisional")
    if found.get("text_rule") != {"R1"} or found.get("cleaning_rule") != {"R1"}:
        raise D.CheckFailed("text features or cleaned text are not the R1 version")

    ds["subject_id"] = ds["subject_id"].astype(str)
    sp["subject_id"] = sp["subject_id"].astype(str)
    df = ds.drop(columns=[c for c in ds.columns if D.is_version(c)]).merge(sp, on="subject_id", how="left",
                                                                           validate="many_to_one")
    if df["split"].isna().any():
        raise D.CheckFailed("some reports have no split assignment")
    df = df[df["split"] == split].drop(columns="split")
    ids = set(df["note_id"])
    parts = [clean[["note_id", "addendum_only_report"]],
             tf.drop(columns=[c for c in tf.columns if D.is_version(c)]),
             tm.drop(columns=[c for c in tm.columns if D.is_version(c)])]
    for part in parts:
        df = df.merge(part[part["note_id"].isin(ids)], on="note_id", how="left", validate="one_to_one")
    df = df[df["addendum_only_report"] == 0].drop(columns="addendum_only_report").reset_index(drop=True)
    D.check_inputs(df)
    if FORBIDDEN & set(df.columns):
        raise D.CheckFailed("an outcome column reached the validation frame")
    return df, versions


def debug_subsample(val: pd.DataFrame, debug_frac: float) -> pd.DataFrame:
    """A seeded sample of validation reports for a rehearsal (dataset order kept)."""
    rng = np.random.default_rng(S.SEED)
    size = min(len(val), max(1, round(debug_frac * len(val))))
    return val.iloc[np.sort(rng.choice(len(val), size=size, replace=False))].reset_index(drop=True)


def build_frame(train: pd.DataFrame, val: pd.DataFrame):
    """Train rows first, then validation rows (outcomes NaN there). Returns (frame, train mask, validation mask)."""
    both = pd.concat([train.assign(_is_train=True), val.assign(_is_train=False)], ignore_index=True, sort=False)
    is_train = both.pop("_is_train").to_numpy(dtype=bool)
    return both, is_train, ~is_train


# ---------------------------------------------------------------------------------------------------- fit and score

def fit_final(df, reader, selected: dict, train_mask, seed: int, c_by_outcome: dict, label: str, log=print) -> dict:
    """The fitting half of ``text.fit_score`` (same sample, vectorisers, weights and regressions), keeping the objects.

    tests/test_b3_final.py checks that the scores equal those of ``text.fit_score`` on the same frame.
    """
    t0 = time.time()
    y_ref = df[S.REFERENCE_OUTCOME].to_numpy()
    draw = np.random.default_rng(seed).random(len(df))
    in_sample = train_mask & ((y_ref == 1) | (draw < S.B3_NEG_FRAC))
    weight = np.where(y_ref == 1, 1.0, 1.0 / S.B3_NEG_FRAC)
    parts = list(reader.batches(in_sample))
    sample_pos = np.concatenate([p for p, _ in parts])
    sample_text = np.concatenate([t for _, t in parts])
    del parts
    vectorisers, T_sample = T.fit_vectorisers(sample_text)
    del sample_text
    for v in vectorisers:                                  # introspection only; keeps the saved model small
        if getattr(v, "stop_words_", None) is not None:
            v.stop_words_ = None
    log(f"{label}: {len(sample_pos):,} training reports vectorised after {(time.time() - t0) / 60:.1f} min")
    train, sample = df[train_mask], df.iloc[sample_pos]
    models = {}
    for outcome, c_value in c_by_outcome.items():
        X_train, transformer = DS.design(train, **selected[outcome])
        transformer.fit(X_train)
        X_sample, _ = DS.design(sample, **selected[outcome])
        S_sample = sparse.csr_matrix(transformer.transform(X_sample), dtype=np.float32)
        model = LogisticRegression(C=c_value, solver="liblinear", max_iter=S.B2_MAX_ITER)
        BL.fit_counting(model, sparse.hstack([T_sample, S_sample], format="csr"), sample[outcome], f"B3 C={c_value:g}",
                        sample_weight=weight[sample_pos])
        models[outcome] = (transformer, model)
        del X_train, X_sample, S_sample
    del T_sample, train, sample
    log(f"{label}: models fitted after {(time.time() - t0) / 60:.1f} min")
    return {"vectorisers": vectorisers, "models": models, "training_reports": int(len(sample_pos)),
            "positives_in_sample": int((y_ref[sample_pos] == 1).sum())}


def score_reports(bundle: dict, df, reader, selected: dict, mask, label: str, log=print) -> dict:
    """The scoring half of ``text.fit_score``: probability of every report of ``mask``, per outcome, in frame order."""
    t0, done = time.time(), 0
    vectorisers, models = bundle["vectorisers"], bundle["models"]
    scores = {o: np.full(len(df), np.nan) for o in models}
    jobs = Parallel(n_jobs=T.B3_JOBS, return_as="generator")(
        delayed(T.transform_batch)(vectorisers, pos, texts) for pos, texts in reader.batches(mask))
    for batch_number, (pos, T_batch) in enumerate(jobs, start=1):
        block = df.iloc[pos]
        for outcome, (transformer, model) in models.items():
            X_batch, _ = DS.design(block, **selected[outcome])
            S_batch = sparse.csr_matrix(transformer.transform(X_batch), dtype=np.float32)
            scores[outcome][pos] = model.predict_proba(sparse.hstack([T_batch, S_batch], format="csr"))[:, 1]
        done += len(pos)
        if batch_number % 5 == 0:
            log(f"{label}: scored {done:,} reports after {(time.time() - t0) / 60:.1f} min")
    if any(np.isnan(scores[o][mask]).any() for o in models):
        raise RuntimeError(f"{label}: some reports were not scored")
    return {o: scores[o][mask] for o in models}


def check_scores_file(path: Path, expected_ids) -> None:
    """Stop unless the scores file holds exactly the expected reports (same order), the three scores, all finite in [0,1]."""
    table = pd.read_parquet(path)
    columns = ["note_id", "split"] + [f"score_{label}" for label in S.OUTCOMES.values()]
    if list(table.columns) != columns:
        raise RuntimeError(f"{path.name}: columns {list(table.columns)} instead of {columns}")
    if not table["note_id"].is_unique or len(table) != len(expected_ids) or \
            not np.array_equal(table["note_id"].to_numpy(), np.asarray(expected_ids)):
        raise RuntimeError(f"{path.name}: reports differ from the validation cohort of this run")
    scores = table[columns[2:]].to_numpy()
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise RuntimeError(f"{path.name}: scores are missing, not finite or outside [0, 1]")


def check_bundle(bundle: dict, selected: dict, versions: dict, fold_hash: str, train_hash: str) -> None:
    """Stop unless a saved model was fitted with the same B2 sets, data versions and train reports as this run."""
    found = bundle.get("fit_context")
    expected = {"selected_b2": json.loads(json.dumps(selected, sort_keys=True)),
                "data_versions": json.loads(json.dumps(versions, sort_keys=True)),
                "fold_hash": fold_hash, "train_order_hash": train_hash}
    if found != expected:
        differs = sorted(k for k in expected if not found or found.get(k) != expected[k])
        raise RuntimeError(f"saved final model was fitted with other {differs}: move the folder away and refit")


def save_bundle(path: Path, bundle: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    joblib.dump(bundle, partial)
    partial.replace(path)


def peak_memory_gb():
    try:
        import psutil

        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 1e9, 1)
    except Exception:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
        except Exception:
            return None


# ---------------------------------------------------------------------------------------------------- guard

def code_committed(repo: Path) -> bool:
    """This script, its tests and the package src/addenda are tracked, committed and unchanged."""
    status = subprocess.run(["git", "status", "--porcelain", "--", *GUARDED], cwd=repo, capture_output=True, text=True)
    tracked = [subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=repo, capture_output=True).returncode == 0
               for f in GUARDED[:2]]
    return status.returncode == 0 and status.stdout.strip() == "" and all(tracked)


def assert_allowed(prov: dict) -> None:
    problems = []
    if not prov["code_files_committed_and_unchanged"]:
        problems.append("commit scripts/17_b3_final.py, tests/test_b3_final.py and src/addenda (unchanged) first")
    if not prov["data_tag_is_ancestor"]:
        problems.append(f"{prov['data_tag']} is not an ancestor of HEAD")
    if prov["check_local_data_returncode"] not in (0, None):
        problems.append("tools/check_local_data.py reports a problem")
    if problems:
        raise R.RefusedToWrite("final fit refused: " + "; ".join(problems))


# ---------------------------------------------------------------------------------------------------- run

def run(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, split: str = "validation",
        log=print) -> dict:
    t0 = time.time()
    debug = debug_frac is not None
    if split not in SPLITS:
        raise D.CheckFailed(f"split '{split}' is not scored here: the test split is scored once, by the locked "
                            "pipeline, after the validation selection (protocol section 2)")
    prov = R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/17_b3_final.py", SCRIPT_VERSION,
                        run_local_check=not debug)
    prov["code_files_committed_and_unchanged"] = code_committed(repo)
    if not debug:
        assert_allowed(prov)

    train, versions, fhash, ohash = C.prepare(processed, debug_frac, log)       # train labels only
    selected = C.load_selected(results_dir, fhash)
    val, val_versions = load_split_features(processed, split)                    # no outcome column exists here
    if val_versions != versions:
        raise D.CheckFailed("the data versions of the validation files differ from those of the train files")
    if debug:
        val = debug_subsample(val, debug_frac)
    val_hash = F.order_hash(val["note_id"])
    settings = {**S.settings_dict(), "script": "17_b3_final", "final_fit": "whole train split, no held-out fold",
                "final_seed": FINAL_SEED, "split": split, "validation_order_hash": val_hash, "debug_frac": debug_frac}
    key, mode = CK.settings_key(settings), "debug" if debug else "full"
    folder = CK.run_dir(processed, "b3final", fhash, ohash, settings, debug)
    out_file = processed / "scores" / f"b3_final_{ohash[:12]}_{key}_{mode}_{split}.parquet"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    log(f"run folder: {folder.name} | train reports {len(train):,} | validation reports {len(val):,}")
    meta_path = folder / "final_meta.json"
    if out_file.is_file():
        check_scores_file(out_file, val["note_id"].to_numpy())             # stops with a clear error if wrong
        if meta_path.is_file():
            log(f"{out_file.name} and final_meta.json exist and the scores pass the checks: nothing to do.")
            return {"scores_file": out_file, "folder": folder, "skipped": True}
        log("scores file without final_meta.json (interrupted run): scores are rebuilt from the saved model")
        out_file.unlink()

    df, train_mask, val_mask = build_frame(train, val)
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    model_path = folder / "b3_final_model.joblib"
    c_by_outcome = {o: S.B3_C for o in S.OUTCOMES}
    if model_path.is_file():
        bundle = joblib.load(model_path)
        check_bundle(bundle, selected, versions, fhash, ohash)
        log("saved final model loaded and checked: no refit")
    else:
        log("final fit on the whole train split")
        bundle = fit_final(df, reader, selected, train_mask, FINAL_SEED, c_by_outcome, "B3 final", log)
        bundle["fit_context"] = {"selected_b2": json.loads(json.dumps(selected, sort_keys=True)),
                                 "data_versions": json.loads(json.dumps(versions, sort_keys=True)),
                                 "fold_hash": fhash, "train_order_hash": ohash}
        save_bundle(model_path, bundle)
        log(f"final model saved: {model_path.name}")
    scores = score_reports(bundle, df, reader, selected, val_mask, "validation", log)

    table = pd.DataFrame({"note_id": val["note_id"].to_numpy(), "split": split})
    for outcome, label in S.OUTCOMES.items():
        table[f"score_{label}"] = scores[outcome]
    columns = [f"score_{label}" for label in S.OUTCOMES.values()]
    if not table["note_id"].is_unique or len(table) != len(val):
        raise RuntimeError("scored reports do not match the validation cohort")
    if not np.isfinite(table[columns].to_numpy()).all():
        raise RuntimeError("some scores are missing or not finite")
    partial = out_file.with_name(out_file.name + ".partial")
    table.to_parquet(partial, index=False)
    partial.replace(out_file)
    check_scores_file(out_file, val["note_id"].to_numpy())

    encoder_hashes = sorted({json.loads(p.read_text(encoding="utf-8")).get("validation_order_hash", "")[:12]
                             for p in (processed / "dev_checkpoints").glob("encfinal_*_full/final_meta.json")}) \
        if not debug else []
    meta = {"script_version": SCRIPT_VERSION, "provenance": prov, "settings": settings, "data_versions": versions,
            "train_order_hash": ohash, "validation_order_hash": val_hash, "fold_hash": fhash,
            "training_reports_in_sample": bundle["training_reports"], "positives_in_sample": bundle["positives_in_sample"],
            "validation_reports_scored": int(len(table)), "scores_file": out_file.name,
            "peak_memory_gb_this_process": peak_memory_gb(), "minutes_this_session": round((time.time() - t0) / 60, 1),
            "local_only": "never commit; the model and the scores stay on this machine"}
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"validation: {len(table):,} reports scored; validation order hash {val_hash[:12]}"
        + (f" | encoder final fit hash(es): {', '.join(encoder_hashes) or 'none found'}" if encoder_hashes or not debug else ""))
    log(f"written (local, not committed): {out_file.name}; final model kept in {folder.name}")
    log(f"Done in {(time.time() - t0) / 60:.1f} min; peak memory of this process {peak_memory_gb()} GB")
    log("Nothing about individual reports was printed.")
    return {"scores_file": out_file, "folder": folder, "skipped": False, "scores": table}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B3 final fit on the whole train split; scores the validation split.")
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
        sys.exit("The test split is not scored by this script: it is scored once, by the locked pipeline, after the "
                 "validation selection (protocol section 2). That step needs its own protocol entry first.")
    from addenda.config import load_config

    try:
        run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.split)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
