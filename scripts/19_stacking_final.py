#!/usr/bin/env python3
"""Stacked fusion of B3 and ENC (protocol 6r), final fit: weights from the train CV, applied to the validation scores.

Counterpart of scripts/16, 17 and 18 for the fourth validation candidate. No base model is trained here; it needs the
final fits of the encoder (16) and of B3 (17), and the cached out-of-fold scores of the train CV.

Design: exactly that of tools/fusion_stacking.py (imported, not copied): per outcome, a logistic regression (L2,
C = 1,000, intercept) on five inputs: x_B3 and x_ENC (-ln(1 - u), u = (average rank - 0.5) / n), the indicator t of a
report with more than 510 tokens, and t * x_B3, t * x_ENC.

  fit    the weights are fitted ONCE on the five train folds together: out-of-fold B3 scores (scripts/11 checkpoints) and
         out-of-fold ENC scores (encoder run ``--enc-key``, default 76a8a3eee794), ranks within each fold as in the CV,
         train labels. Validation labels play no part.
  apply  the validation reports get the ranks of their B3 final score (script 17) and ENC final score (script 16)
         WITHIN the validation split, the truncation flag of their text (same tokenizer, same cached routine as the
         train flags) and the fitted weights. The score is the linear predictor (monotone in the probability).

Checks before anything is fitted (the run stops if one fails): cohort and hashes; the out-of-fold B3 scores reproduce
results/models/baselines_cv.json within 0.01 points; the out-of-fold ENC scores reproduce the point estimates of the
encoder run exactly; B3 and ENC validation files hold exactly the same reports, finite scores, one split; the
truncation flags exist for every report.

Outputs (local only, never committed; see processed/):
  model_runs/stackingfinal_<fold hash>_<order hash>_<key>_<full|debug>/stacking_weights.json, final_meta.json
  scores/stacking_final_<order hash>_<key>_<full|debug>_validation.parquet   (note_id, split, score_reference, score_c1, score_c3)
The weights are five numbers and an intercept per outcome; the test split is later scored with the same weights and the
ranks of the test split. Only the validation split is scored here.

A real run stops unless this script, its tests, the tools it imports (fusion_stacking, encoder_diagnostics,
bootstrap_components), scripts/14 and src/addenda are committed and unchanged. A debug run (--debug-frac) uses a seeded
sample of the validation reports, writes files marked ``debug`` and needs no commit. Aggregates only are printed.

Usage (repository root, encoder environment: the truncation flag needs the tokenizer of the encoder):
  python scripts/19_stacking_final.py --debug-frac 0.05
  python scripts/19_stacking_final.py
  python scripts/19_stacking_final.py --base-model radbert --enc-key <CV run key> --enc-final-key <final fit key>
      protocol 6w: the same frozen design with another encoder; the truncation flag (train and validation) is taken
      with that encoder's tokenizer. Without --base-model the run is that of v0.1.0 (ENC, its CV run and final fit).
  python scripts/19_stacking_final.py --with-b1 --base-model radbert --enc-key <CV run key> --enc-final-key <final key>
      protocol 6y B, only if it is accepted: the same design with x_B1 (exam rate; out of fold on train, learned on all
      of train for the validation reports), no interaction of x_B1 with the truncation flag. Its own settings key, so
      it is written next to the stacking without x_B1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.models import checkpoints as CK  # noqa: E402
from addenda.models import folds as F  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402

SCRIPT_VERSION = "0.3.0"
LABELS = tuple(S.OUTCOMES.values())                       # reference, c1, c3
GUARDED = ("scripts/19_stacking_final.py", "tests/test_stacking_final.py", "tools/fusion_stacking.py",
           "tools/encoder_diagnostics.py", "tools/bootstrap_components.py", "scripts/14_encoder_finetune.py")
CHECK_N_BOOT = 20                                          # only point estimates are used by the checks
DEFAULT_BASE = "bioclinicalbert"                           # scripts/14: the base model of ENC
ENC_FINAL_KEY = "4eae0928eea5"                             # settings key of the ENC final fit (script 16 v0.1.0)


class CheckFailed(RuntimeError):
    pass


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_fs():
    return load_module("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")


# ---------------------------------------------------------------------------------------------------- weights

def fit_weights(fs, b3: dict, enc: dict, truncated: np.ndarray, fold: np.ndarray, y: np.ndarray, n_folds: int = 5,
                c: float = None) -> list:
    """One (intercept, coefficients) per outcome, fitted on all train folds with ranks computed within each fold."""
    c = fs.C_VALUE if c is None else c
    members = {f: np.flatnonzero(fold == f) for f in range(n_folds)}
    xb = {f: fs.rank_feature(b3[f]) for f in range(n_folds)}
    xe = {f: fs.rank_feature(enc[f]) for f in range(n_folds)}
    weights = []
    for j in range(y.shape[1]):
        X = np.vstack([fs.design(xb[f][:, j], xe[f][:, j], truncated[members[f]]) for f in range(n_folds)])
        target = np.concatenate([y[members[f], j] for f in range(n_folds)])
        intercept, w = fs.fit_logistic(X, target, c)
        weights.append((float(intercept), np.asarray(w, dtype=np.float64)))
    return weights


def apply_weights(fs, weights: list, b3: np.ndarray, enc: np.ndarray, truncated: np.ndarray) -> np.ndarray:
    """Linear predictor per outcome for one split; ranks are taken within the arrays passed (the whole split)."""
    xb, xe = fs.rank_feature(b3), fs.rank_feature(enc)
    out = np.empty((len(b3), len(weights)))
    for j, (intercept, w) in enumerate(weights):
        out[:, j] = fs.design(xb[:, j], xe[:, j], truncated) @ w + intercept
    return out


def fit_weights_b1(fs, b3: dict, enc: dict, b1: dict, truncated: np.ndarray, fold: np.ndarray, y: np.ndarray,
                   n_folds: int = 5, c: float = None) -> list:
    """As ``fit_weights`` with the design of protocol 6y B (x_B1 added, no interaction with the truncation flag)."""
    c = fs.C_VALUE if c is None else c
    members = {f: np.flatnonzero(fold == f) for f in range(n_folds)}
    xb = {f: fs.rank_feature(b3[f]) for f in range(n_folds)}
    xe = {f: fs.rank_feature(enc[f]) for f in range(n_folds)}
    x1 = {f: fs.rank_feature(b1[f]) for f in range(n_folds)}
    weights = []
    for j in range(y.shape[1]):
        X = np.vstack([fs.design_b1(xb[f][:, j], xe[f][:, j], x1[f][:, j], truncated[members[f]]) for f in range(n_folds)])
        target = np.concatenate([y[members[f], j] for f in range(n_folds)])
        intercept, w = fs.fit_logistic(X, target, c)
        weights.append((float(intercept), np.asarray(w, dtype=np.float64)))
    return weights


def apply_weights_b1(fs, weights: list, b3: np.ndarray, enc: np.ndarray, b1: np.ndarray, truncated: np.ndarray) -> np.ndarray:
    xb, xe, x1 = fs.rank_feature(b3), fs.rank_feature(enc), fs.rank_feature(b1)
    out = np.empty((len(b3), len(weights)))
    for j, (intercept, w) in enumerate(weights):
        out[:, j] = fs.design_b1(xb[:, j], xe[:, j], x1[:, j], truncated) @ w + intercept
    return out


def exam_names(processed: Path, ids) -> np.ndarray:
    table = pd.read_parquet(processed / "dataset.parquet", columns=["note_id", "main_exam_name"])
    table = table.assign(note_id=table["note_id"].astype(str)).set_index("note_id")["main_exam_name"]
    ids = pd.Index(np.asarray(ids).astype(str))
    if not ids.isin(table.index).all():
        raise CheckFailed("dataset.parquet does not cover every report")
    return table.reindex(ids).to_numpy(dtype=object)


def b1_split_scores(exam_train: np.ndarray, y_train: np.ndarray, exam_split: np.ndarray) -> np.ndarray:
    """B1 for the scored split: smoothed exam rates (P7, m = 20) learned on all of train, one column per outcome."""
    from addenda.models.design import as_category, smoothed_rate

    fit, target = as_category(pd.Series(exam_train)), as_category(pd.Series(exam_split))
    return np.column_stack([smoothed_rate(fit, pd.Series(y_train[:, j]), target) for j in range(y_train.shape[1])])


def weights_table(fs, weights: list, features=None) -> list:
    features = fs.FEATURES if features is None else features
    return [{"outcome": LABELS[j], "intercept": round(b, 4), **{n: round(float(v), 4) for n, v in zip(features, w)}}
            for j, (b, w) in enumerate(weights)]


# ---------------------------------------------------------------------------------------------------- validation inputs

def encoder_final_file(processed: Path, order_hash: str, base_model: str, enc_final_key) -> Path:
    """The encoder final-fit validation file. Default base model: the ENC final fit (key ENC_FINAL_KEY); any other base
    model needs the key of its own final fit, because several encoder final fits can exist side by side."""
    if enc_final_key is None:
        if base_model != DEFAULT_BASE:
            raise CheckFailed(f"--base-model {base_model} needs --enc-final-key (the key of its script-16 final fit)")
        enc_final_key = ENC_FINAL_KEY
    path = processed / "scores" / f"encoder_final_{order_hash[:12]}_{enc_final_key}_full_validation.parquet"
    if not path.is_file():
        raise CheckFailed(f"{path.name} is missing")
    return path


def check_encoder_runs(processed: Path, enc_run: str, enc_final_file: Path, base_model: str) -> None:
    """The CV run and the final fit must both belong to the requested base model (their meta files say which)."""
    expected = None if base_model == DEFAULT_BASE else base_model
    cv_meta = json.loads((processed / "dev_checkpoints" / enc_run / "fold0_meta.json").read_text())
    if cv_meta["settings"].get("base_model") != expected:
        raise CheckFailed(f"{enc_run} was not trained with base model {base_model}")
    final_dir = processed / "dev_checkpoints" / ("encfinal_" + enc_final_file.name[len("encoder_final_"):]
                                                  .replace("_validation.parquet", ""))
    final_meta = json.loads((final_dir / "final_meta.json").read_text())
    if final_meta["settings"].get("base_model") != expected:
        raise CheckFailed(f"{final_dir.name} was not trained with base model {base_model}")


def find_final(processed: Path, prefix: str, order_hash: str) -> Path:
    found = sorted((processed / "scores").glob(f"{prefix}_{order_hash[:12]}_*_full_validation.parquet"))
    if len(found) != 1:
        raise CheckFailed(f"expected exactly one {prefix} validation file for train order {order_hash[:12]}, found {len(found)}")
    return found[0]


def read_scores(path: Path) -> pd.DataFrame:
    table = pd.read_parquet(path)
    columns = ["note_id", "split"] + [f"score_{label}" for label in LABELS]
    if list(table.columns) != columns:
        raise CheckFailed(f"{path.name}: columns {list(table.columns)} instead of {columns}")
    if not table["note_id"].is_unique or set(table["split"]) != {"validation"}:
        raise CheckFailed(f"{path.name}: duplicate note_id or a split other than validation")
    if not np.isfinite(table[columns[2:]].to_numpy(dtype=float)).all():
        raise CheckFailed(f"{path.name}: scores are missing or not finite")
    return table


def validation_inputs(b3_path: Path, enc_path: Path, keep_ids=None):
    """(note ids, B3 scores, ENC scores), both (n, 3) in the order of the encoder file, joined by note_id.

    The two files must hold exactly the same reports. ``keep_ids`` (debug) keeps only those reports.
    """
    b3, enc = read_scores(b3_path), read_scores(enc_path)
    if len(b3) != len(enc) or set(b3["note_id"]) != set(enc["note_id"]):
        raise CheckFailed("the B3 and encoder validation files do not hold the same reports")
    if keep_ids is not None:
        enc = enc[enc["note_id"].isin(set(keep_ids))]
    ids = enc["note_id"].to_numpy()
    b3 = b3.set_index("note_id").loc[ids]
    cols = [f"score_{label}" for label in LABELS]
    return ids, b3[cols].to_numpy(dtype=np.float64), enc[cols].to_numpy(dtype=np.float64)


def debug_ids(ids: np.ndarray, frac: float) -> np.ndarray:
    """A seeded sample of the validation reports (same rule as scripts/17 and 18)."""
    rng = np.random.default_rng(S.SEED)
    size = min(len(ids), max(1, round(frac * len(ids))))
    return ids[np.sort(rng.choice(len(ids), size=size, replace=False))]


def validation_truncated(diag, processed: Path, ft, ids: np.ndarray, cache_dir: Path) -> np.ndarray:
    """Truncation flag of validation reports: the routine and threshold of the train flags (token_lengths, > 510 tokens)."""
    cohort = SimpleNamespace(n=len(ids), position=pd.Series(np.arange(len(ids)), index=pd.Index(ids.astype(str))),
                             order_hash=F.order_hash(pd.Series(ids)))
    lengths = diag.token_lengths(processed, cohort, ft, cache_dir)
    if lengths.shape != (len(ids),) or (lengths < 0).any():
        raise CheckFailed("token lengths are missing for some validation reports")
    return lengths > ft.MAX_LENGTH - 2


# ---------------------------------------------------------------------------------------------------- guard

def code_committed(repo: Path) -> bool:
    status = subprocess.run(["git", "status", "--porcelain", "--", *GUARDED, "src/addenda"], cwd=repo,
                            capture_output=True, text=True)
    tracked = [subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=repo, capture_output=True).returncode == 0
               for f in GUARDED]
    return status.returncode == 0 and status.stdout.strip() == "" and all(tracked)


def assert_allowed(prov: dict) -> None:
    problems = []
    if not prov["code_files_committed_and_unchanged"]:
        problems.append("commit scripts/19_stacking_final.py, tests/test_stacking_final.py, the tools it imports, "
                        "scripts/14 and src/addenda (unchanged) first")
    if not prov["data_tag_is_ancestor"]:
        problems.append(f"{prov['data_tag']} is not an ancestor of HEAD")
    if prov["check_local_data_returncode"] not in (0, None):
        problems.append("tools/check_local_data.py reports a problem")
    if problems:
        raise R.RefusedToWrite("final fit refused: " + "; ".join(problems))


# ---------------------------------------------------------------------------------------------------- run

def train_inputs(processed: Path, cohort, diag, bc, ft, enc_key: str, log=print):
    """Out-of-fold B3 and ENC scores and truncation flags of the train cohort, checked against the committed results."""
    enc_run, enc_scores = diag.encoder_names(enc_key)
    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    enc = diag.encoder_scores([processed / "scores" / enc_scores.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    lengths = diag.token_lengths(processed, cohort, ft, processed / "diagnostics")
    truncated = lengths > ft.MAX_LENGTH - 2
    log("train scores and token lengths read")

    old = ft.N_BOOT
    ft.N_BOOT = CHECK_N_BOOT
    try:
        comps_b3, comps_enc = diag.fold_components(ft, cohort, b3), diag.fold_components(ft, cohort, enc)
    finally:
        ft.N_BOOT = old
    problems = bc.check_against_results(bc.pooled_rates(comps_b3, ft.LABELS, ft.CAPACITIES),
                                        REPO_ROOT / "results" / "models" / "baselines_cv.json", "B3 TF-IDF LR")
    if problems:
        raise CheckFailed("out-of-fold B3 differs from baselines_cv.json: " + "; ".join(problems))
    for fold in range(5):
        with np.load(processed / "dev_checkpoints" / enc_run / f"fold{fold}_components.npz", allow_pickle=False) as z:
            for key in (k for k in bc.COMPONENT_KEYS if not k.startswith("boot_")):
                if not np.allclose(z[key], comps_enc[fold][key], rtol=0, atol=1e-9):
                    raise CheckFailed(f"ENC fold {fold}: {key} differs from the run's components (scores misaligned)")
    log("check: out-of-fold B3 matches baselines_cv.json; out-of-fold ENC reproduces the encoder run (point estimates)")
    return b3, enc, truncated, enc_run


def run(processed: Path, repo: Path, enc_key: str | None = None, debug_frac: float | None = None, log=print,
        base_model: str = DEFAULT_BASE, enc_final_key: str | None = None, with_b1: bool = False) -> dict:
    t0 = time.time()
    fs = load_fs()
    if base_model != DEFAULT_BASE and not enc_key:
        raise CheckFailed(f"--base-model {base_model} needs --enc-key (the key of its CV run)")
    enc_key = enc_key or fs.ENC_KEY
    debug = debug_frac is not None
    prov = R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "scripts/19_stacking_final.py", SCRIPT_VERSION,
                        run_local_check=not debug)
    prov["code_files_committed_and_unchanged"] = code_committed(repo)
    if not debug:
        assert_allowed(prov)

    diag = fs.load_diag()
    bc, ft = diag.load_tools()
    if base_model != DEFAULT_BASE:
        ft.apply_options(base_model=base_model)              # tokenizer of this encoder for the truncation flags
    cohort = ft.Cohort(processed, debug=False)
    log(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]} | base model {base_model}")
    b3_file = find_final(processed, "b3_final", cohort.order_hash)
    enc_file = encoder_final_file(processed, cohort.order_hash, base_model, enc_final_key)
    check_encoder_runs(processed, diag.encoder_names(enc_key)[0], enc_file, base_model)
    keep = None
    if debug:
        keep = debug_ids(pd.read_parquet(enc_file, columns=["note_id"])["note_id"].to_numpy(), debug_frac)
    ids, b3_val, enc_val = validation_inputs(b3_file, enc_file, keep)
    val_hash = F.order_hash(pd.Series(ids))

    features = fs.FEATURES_6Y if with_b1 else fs.FEATURES
    settings = {"script": "19_stacking_final", "design": "protocol 6y B" if with_b1 else "protocol 6r",
                "features": list(features), "C": fs.C_VALUE,
                "enc_key": enc_key, "b3_final_scores": b3_file.name, "enc_final_scores": enc_file.name,
                "validation_order_hash": val_hash, "debug_frac": debug_frac, "truncated_above": ft.MAX_LENGTH - 2}
    if base_model != DEFAULT_BASE:                            # only then: the ENC run keeps its settings key
        settings.update({"base_model": base_model, "tokenizer": f"{ft.MODEL_NAME}@{ft.MODEL_REVISION[:12]}"})
    if with_b1:
        settings["b1"] = "smoothed exam rate (P7, m = 20): out of fold on train, learned on all of train for the split"
    key, mode = CK.settings_key(settings), "debug" if debug else "full"
    folder = CK.run_dir(processed, "stackingfinal", cohort.fold_hash, cohort.order_hash, settings, debug)
    out_file = processed / "scores" / f"stacking_final_{cohort.order_hash[:12]}_{key}_{mode}_validation.parquet"
    meta_path = folder / "final_meta.json"
    log(f"run folder: {folder.name} | validation reports {len(ids):,}")
    if out_file.is_file() and meta_path.is_file():
        check = read_scores(out_file)
        if not np.array_equal(check["note_id"].to_numpy(), ids):
            raise CheckFailed(f"{out_file.name} does not hold the validation reports of this run")
        log(f"{out_file.name} and final_meta.json exist and pass the checks: nothing to do.")
        return {"scores_file": out_file, "folder": folder, "skipped": True}
    out_file.unlink(missing_ok=True)

    b3_oof, enc_oof, truncated_train, enc_run = train_inputs(processed, cohort, diag, bc, ft, enc_key, log)
    if with_b1:
        exam_train = exam_names(processed, cohort.note_id)
        b1_oof = fs.b1_out_of_fold(exam_train, cohort.y, cohort.fold, ft.N_FOLDS)
        b1_val = b1_split_scores(exam_train, cohort.y, exam_names(processed, ids))
        weights = fit_weights_b1(fs, b3_oof, enc_oof, b1_oof, truncated_train, cohort.fold, cohort.y, ft.N_FOLDS)
    else:
        weights = fit_weights(fs, b3_oof, enc_oof, truncated_train, cohort.fold, cohort.y, ft.N_FOLDS)
    table = weights_table(fs, weights, features)
    log(pd.DataFrame(table).to_string(index=False))
    truncated_val = validation_truncated(diag, processed, ft, ids, processed / "diagnostics")
    log(f"truncated reports: {100 * truncated_train.mean():.2f} % of train, {100 * truncated_val.mean():.2f} % of validation")
    scores = (apply_weights_b1(fs, weights, b3_val, enc_val, b1_val, truncated_val) if with_b1
              else apply_weights(fs, weights, b3_val, enc_val, truncated_val))
    if not np.isfinite(scores).all():
        raise CheckFailed("some stacking scores are not finite")

    result = pd.DataFrame({"note_id": ids, "split": "validation"})
    for j, label in enumerate(LABELS):
        result[f"score_{label}"] = scores[:, j]
    partial = out_file.with_name(out_file.name + ".partial")
    result.to_parquet(partial, index=False)
    partial.replace(out_file)
    read_scores(out_file)
    (folder / "stacking_weights.json").write_text(json.dumps(
        {"features": list(features), "weights": table, "C": fs.C_VALUE,
         "note": "rank features within the scored split; linear predictor"}, indent=2), encoding="utf-8")

    from scipy.stats import spearmanr

    for name, other in (("B3 final", b3_val), ("ENC final", enc_val)):
        rho = [round(float(spearmanr(scores[:, j], other[:, j]).statistic), 3) for j in range(3)]
        log(f"Spearman stacking vs {name} (reference, c1, c3): {rho}")
    meta = {"script_version": SCRIPT_VERSION, "provenance": prov, "settings": settings, "enc_run": enc_run,
            "train_order_hash": cohort.order_hash, "fold_hash": cohort.fold_hash, "validation_order_hash": val_hash,
            "validation_reports_scored": int(len(result)), "scores_file": out_file.name, "weights": table,
            "truncated_share_train_%": round(100 * float(truncated_train.mean()), 3),
            "truncated_share_validation_%": round(100 * float(truncated_val.mean()), 3),
            "minutes_this_session": round((time.time() - t0) / 60, 1),
            "local_only": "never commit; the weights and the scores stay on this machine"}
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"validation: {len(result):,} reports scored; validation order hash {val_hash[:12]}")
    log(f"written (local, not committed): {out_file.name}; weights kept in {folder.name}")
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    log("Nothing about individual reports was printed.")
    return {"scores_file": out_file, "folder": folder, "skipped": False, "scores": result, "weights": weights}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stacked fusion of B3 and ENC: final fit, scores the validation split.")
    parser.add_argument("--enc-key", default=None, help="settings key of the encoder CV run (default: the one of 6r)")
    parser.add_argument("--base-model", default=DEFAULT_BASE,
                        help="base model of the encoder (protocol 6w); the default is ENC and keeps the run of v0.1.0")
    parser.add_argument("--enc-final-key", default=None,
                        help="settings key of the encoder final fit (script 16); required with another --base-model")
    parser.add_argument("--with-b1", action="store_true",
                        help="protocol 6y B (only if accepted): the stacking with the exam rate as one more input")
    parser.add_argument("--debug-frac", type=float, default=None,
                        help="rehearsal on this share of the validation reports; files marked debug, no commit guard")
    args = parser.parse_args(argv)
    if args.debug_frac is not None and not 0 < args.debug_frac < 1:
        parser.error("--debug-frac must be between 0 and 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    from addenda.config import load_config

    try:
        run(Path(load_config().processed), REPO_ROOT, args.enc_key, args.debug_frac,
            base_model=args.base_model, enc_final_key=args.enc_final_key, with_b1=args.with_b1)
    except (CheckFailed, F.FoldFileMismatch, R.RefusedToWrite) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
