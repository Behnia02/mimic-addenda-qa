#!/usr/bin/env python3
"""Capacity curves and reporting metrics for the review queues (protocol section 6n; reporting only).

For every model given with --models and every outcome (reference, c1, c3), on the train CV out-of-fold scores:
  - recall, precision, lift and NNR (reports reviewed per addendum found) at review capacities 1 to 20 %, with
    patient-level bootstrap 95 % intervals (the draws of addenda.models.bootstrap, so they line up with every
    other results file);
  - the review share needed to find 25 / 50 / 75 % of the addenda (0.1-point grid), with intervals;
  - AUROC and AUPRC per fold (mean, min, max; point estimates; AUROC is secondary, see the protocol).
Nothing here selects or changes a model: the selection metric stays recall at 3 % (P4).

Models (run on the machine that holds their out-of-fold scores; scores never move, protocol section 9):
  b0, b1                computed here from labels and exam names (seconds; no text): any machine
  b3                    checkpoints of scripts/11_baselines.py
  gbm_structured        checkpoints of scripts/12_gbm.py --variant structured
  gbm_text              checkpoints of scripts/12_gbm.py --variant text
  frozen                out-of-fold parquet of notebooks/07_encoder_frozen_eval.ipynb
  encoder               run folder of scripts/14_encoder_finetune.py (its per-fold score parquets)
  parquet:NAME=PATH     any out-of-fold parquet with note_id and score_reference, score_c1, score_c3 (e.g. a fusion)
Before anything is written, each model's recall and precision at 3 / 5 / 10 % must reproduce its committed results
JSON within 0.05 points (parquet models: only with --expect FILE=MODEL); otherwise the scores are not the scores
behind the published numbers and the run stops.

Usage (repository root, project environment):
    python tools/capacity_curves.py --models b0 b1 --debug-frac 0.1          # test on a laptop; writes nothing
    python tools/capacity_curves.py --models b0 b1 b3 gbm_text encoder        # -> results/models/capacity_curves.json
    python tools/capacity_curves.py --models "parquet:Fusion B3+ENC=<file>" --name capacity_curves_fusion

Privacy: reads local labels and scores; writes rates only. A rate is hidden as "<10" when one of its counts (true
positives, false positives in the queue, positives) is below 10.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.models import bootstrap as BT  # noqa: E402
from addenda.models import curves as C  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import folds as F  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.baselines import score_b0, score_b1  # noqa: E402
from addenda.models.cohort import prepare  # noqa: E402

TOOL_VERSION = "0.1.0"
CURVES_VERSION = "curves-v1"
ORDER_HASH_PREFIX = "133ff4e0639e"        # report order of every committed development result (as scripts/14)
MIN_CELL = 10
TOLERANCE_POINTS = 0.05                   # a rerun on another machine reproduces B3 within 0.04 (protocol 6k amendment)
LABELS = tuple(S.OUTCOMES.values())       # reference, c1, c3
EXPECTED = {                              # source -> (model name in the results JSON, results JSON)
    "b0": ("B0 random", "results/models/baselines_cv.json"),
    "b1": ("B1 exam-name", "results/models/baselines_cv.json"),
    "b3": ("B3 TF-IDF LR", "results/models/baselines_cv.json"),
    "gbm_structured": ("GBM full", "results/models/gbm_structured_cv.json"),
    "gbm_text": ("GBM+text", "results/models/gbm_text_cv.json"),
    "frozen": ("Encoder frozen LR (Bio_ClinicalBERT)", "results/models/encoder_frozen_cv.json"),
    "encoder": ("Encoder fine-tuned (Bio_ClinicalBERT)", "results/models/encoder_finetuned_cv.json"),
}
FILE_SOURCES = ("b3", "gbm_structured", "gbm_text", "frozen", "encoder")


class Refused(RuntimeError):
    pass


class CohortView:
    """What the score readers of tools/bootstrap_components.py need: fold per row, row of a note_id, size."""

    def __init__(self, df: pd.DataFrame):
        self.n = len(df)
        self.fold = df["fold"].to_numpy()
        self.position = pd.Series(np.arange(self.n), index=df["note_id"].astype(str).to_numpy())


def load_bc():
    spec = importlib.util.spec_from_file_location("bootstrap_components", REPO_ROOT / "tools" / "bootstrap_components.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def computed(df: pd.DataFrame, scorer) -> np.ndarray:
    """Out-of-fold scores [reports x outcomes] of a scorer of addenda.models.baselines (as run_cv: seed + fold)."""
    folds = df["fold"].to_numpy()
    out = np.full((len(df), len(S.OUTCOMES)), np.nan)
    for j, outcome in enumerate(S.OUTCOMES):
        for fold in range(S.N_FOLDS):
            test = folds == fold
            out[test, j] = scorer(df[~test], df[test], outcome, S.SEED + fold)
    return out


def assemble(by_fold: dict, folds: np.ndarray) -> np.ndarray:
    out = np.full((len(folds), len(LABELS)), np.nan)
    for fold, scores in by_fold.items():
        out[folds == fold] = scores
    return out


def encoder_by_fold(processed: Path, view: CohortView, fhash: str, ohash: str, folder: str | None) -> tuple[dict, str]:
    """Held-out scores of the fine-tuned encoder per fold, from the per-fold parquets of its run folder."""
    if folder:
        run_dir = Path(folder).expanduser()
    else:
        found = sorted((processed / "dev_checkpoints").glob(f"encft_{fhash[:12]}_{ohash[:12]}_*_full"))
        found = [d for d in found if all((d / f"fold{k}_meta.json").is_file() for k in range(S.N_FOLDS))]
        if len(found) != 1:
            raise Refused(f"{len(found)} complete encoder run folders; give one as encoder=<folder>")
        run_dir = found[0]
    tag = run_dir.name[len("encft_"):]
    out = {}
    for fold in range(S.N_FOLDS):
        path = processed / "scores" / f"encoder_finetuned_{tag}_fold{fold}.parquet"
        if not path.is_file():
            raise Refused(f"{path.name} is missing: the encoder run is not complete")
        frame = pd.read_parquet(path)
        pos = frame["note_id"].astype(str).map(view.position)
        held_out = np.flatnonzero(view.fold == fold)
        if pos.isna().any() or len(frame) != len(held_out) or not np.all(view.fold[pos.to_numpy(dtype=np.int64)] == fold):
            raise Refused(f"{path.name} does not cover held-out fold {fold} exactly")
        full = np.full((view.n, len(LABELS)), np.nan)
        full[pos.to_numpy(dtype=np.int64)] = frame[[f"score_{label}" for label in LABELS]].to_numpy(dtype=np.float64)
        out[fold] = full[held_out]
    return out, run_dir.name


def model_scores(spec: str, df: pd.DataFrame, processed: Path, fhash: str, ohash: str, debug: bool, bc):
    """(model name, scores [reports x outcomes], expected (name, results JSON) or None, input description)."""
    folds = df["fold"].to_numpy()
    if spec == "b0":
        return EXPECTED["b0"][0], computed(df, score_b0), EXPECTED["b0"], "computed"
    if spec == "b1":
        return EXPECTED["b1"][0], computed(df, score_b1), EXPECTED["b1"], "computed"
    if spec.startswith("parquet:"):
        name, _, path = spec[len("parquet:"):].partition("=")
        if not name or not path:
            raise Refused("parquet models are given as parquet:NAME=PATH")
        by_fold = bc.scores_from_parquet(Path(path).expanduser(), CohortView(df), LABELS)
        return name, assemble(by_fold, folds), None, Path(path).name
    source, _, folder = spec.partition("=")
    if source not in FILE_SOURCES:
        raise Refused(f"unknown model {spec!r}; use b0, b1, {', '.join(FILE_SOURCES)} or parquet:NAME=PATH")
    if debug:
        raise Refused(f"{source}: its scores exist for the full cohort only; a debug run takes b0, b1 and parquet models")
    view = CohortView(df)
    if source == "encoder":
        by_fold, used = encoder_by_fold(processed, view, fhash, ohash, folder or None)
    else:
        path = Path(folder).expanduser() if folder else bc.find_input(processed, source, fhash, ohash)
        bc.check_name_matches(path, fhash, ohash)
        if source == "frozen":
            by_fold = bc.scores_from_parquet(path, view, LABELS)
        else:
            by_fold = bc.scores_from_npz(path, view, tuple(S.OUTCOMES), LABELS, "b3" if source == "b3" else "gbm")
        used = path.name
    return EXPECTED[source][0], assemble(by_fold, folds), EXPECTED[source], used


def interval(point, low, high, i, digits=2):
    values = [point[i], low[i], high[i]]
    if any(not np.isfinite(v) for v in values):
        return None
    return [round(float(v), digits) for v in values]


def check_reproduction(name: str, label: str, result: dict, expected: tuple, repo: Path = REPO_ROOT) -> list:
    """Differences at 3 / 5 / 10 % between this run and the committed results JSON of the model."""
    model, rel = expected
    path = repo / rel
    if not path.is_file():
        return [f"{rel} not found"]
    rows = [r for r in json.loads(path.read_text(encoding="utf-8"))["summary"]
            if r["model"] == model and r["outcome"] == label]
    problems = []
    for capacity in (3, 5, 10):
        row = [r for r in rows if int(r["capacity_%"]) == capacity]
        if not row:
            problems.append(f"{model} | {label} | {capacity} %: no row in {rel}")
            continue
        i = capacity * 10 - 1
        for column, key in (("recall_%", "recall"), ("precision_%", "precision")):
            published = row[0][column]
            if isinstance(published, str):
                continue
            if abs(result["point"][key][i] - float(published)) > TOLERANCE_POINTS + 1e-9:
                problems.append(f"{name} | {label} | {capacity} % {column}: this run {result['point'][key][i]:.2f}, "
                                f"{rel} {published}")
    return problems


def model_rows(name: str, label: str, result: dict) -> tuple[list, dict]:
    """Table rows at 1-20 % (hidden where a count is below 10) and the review share needed per recall target."""
    tp, k, positives = result["counts"]["tp"], result["counts"]["k"], result["counts"]["positives"]
    p, lo, hi = result["point"], result["low"], result["high"]
    rows = []
    for capacity in C.TABLE_CAPACITIES:
        i = capacity * 10 - 1
        hidden = min(tp[i], k[i] - tp[i], positives) < MIN_CELL - 0.5
        row = {"model": name, "outcome": label, "capacity_%": capacity}
        for key, column, digits in (("recall", "recall_%", 2), ("precision", "precision_%", 2), ("lift", "lift", 2),
                                    ("nnr", "NNR", 1)):
            row[column] = "<10" if hidden else interval(p[key], lo[key], hi[key], i, digits)
        rows.append(row)
    needed = {f"recall {t} %": interval(p["needed"], lo["needed"], hi["needed"], j, 1)
              for j, t in enumerate(C.RECALL_TARGETS)}
    return rows, needed


def run(models: list, name: str, processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None,
        overwrite: bool = False, n_boot: int = S.N_BOOT, prov: dict | None = None, check_order: bool = True,
        expect_overrides: dict | None = None, log=print) -> dict:
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / f"{name}.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/capacity_curves.py", TOOL_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    if not debug and check_order and not ohash.startswith(ORDER_HASH_PREFIX):
        raise Refused("report order differs from the committed results (order hash): data or rule differ")
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    folds = df["fold"].to_numpy()
    bc = load_bc() if any(m not in ("b0", "b1") for m in models) else None
    table, needed, ranking, inputs, problems = [], {}, {}, {}, []
    for spec in models:
        model, scores, expected, used = model_scores(spec, df, processed, fhash, ohash, debug, bc)
        expected = (expect_overrides or {}).get(model, expected)
        inputs[model] = used
        for j, (outcome, label) in enumerate(S.OUTCOMES.items()):
            y = df[outcome].to_numpy()
            result = C.curve_with_intervals(scores[:, j], y, folds, codes, n_subjects, n_boot, S.SEED)
            if expected is not None and not debug:
                problems += check_reproduction(model, label, result, expected, repo)
            rows, need = model_rows(model, label, result)
            table += rows
            needed[f"{model} | {label}"] = need
            ranking[f"{model} | {label}"] = C.ranking_metrics(scores[:, j], y, folds)
        log(f"{model}: done after {(time.time() - t0) / 60:.1f} min")
    if problems:
        raise Refused("scores do not reproduce the committed results:\n  " + "\n  ".join(problems))
    frame = pd.DataFrame(table)
    show = frame[frame["capacity_%"].isin([3, 5, 10, 20])]
    log(show[["model", "outcome", "capacity_%", "recall_%", "lift", "NNR"]].to_string(index=False))
    for key, value in needed.items():
        log(f"review share needed, {key}: {value}")
    settings = {**S.settings_dict(), "curves_version": CURVES_VERSION, "grid": "0.1 % steps, 0.1 to 100 %",
                "table_capacities_%": "1 to 20", "recall_targets_%": list(C.RECALL_TARGETS)}
    R.write_results(out_file, {"inputs": inputs, "format": "[estimate, ci_low, ci_high]; recall, precision in %; "
                               "NNR = reports reviewed per addendum found; review share in % of all reports",
                               "n_boot": n_boot, "curve": table, "review_share_needed": needed,
                               "ranking_metrics": ranking,
                               "note": "reporting only (protocol 6k); AUROC is secondary and never a selection metric"},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": frame, "needed": needed, "ranking": ranking}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", required=True, help="b0 b1 b3 gbm_structured gbm_text frozen encoder parquet:NAME=PATH")
    ap.add_argument("--name", default="capacity_curves", help="output file results/models/<name>.json")
    ap.add_argument("--expect", action="append", default=[], metavar="MODEL=RESULTS_JSON",
                    help="check a parquet model against the summary rows of MODEL in this results JSON")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    ap.add_argument("--debug-frac", type=float, default=None, help="test on this share of train patients; writes nothing")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    overrides = {}
    for item in args.expect:
        model, _, rel = item.partition("=")
        overrides[model] = (model, rel)
    from addenda.config import load_config

    try:
        run(args.models, args.name, Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac,
            args.overwrite, args.n_boot, expect_overrides=overrides)
    except (Refused, D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
