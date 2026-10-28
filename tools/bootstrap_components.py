#!/usr/bin/env python3
"""Paired model comparisons across machines without moving per-report scores (decision T15).

Why: the models of the thesis are trained on different laptops and PCs (B3 and GBM on one, the frozen encoder on
another, the fine-tuned encoder on a PC with an NVIDIA GPU). A paired comparison needs, for every bootstrap draw, both
models evaluated on the same resampled patients. Per-report scores stay on the machine that made them (protocol
section 9), so instead every machine turns its own out-of-fold scores into bootstrap components: for each fold, each
outcome and each review capacity, the true positives tp and queue size k at the point estimate and in each of the
1,000 patient-bootstrap draws, plus the positives P and the reports n. Two sets of components made from the same
cohort, folds, patient order and seed line up draw by draw, so the paired difference can be computed from them alone.

The components are computed with the functions of scripts/14_encoder_finetune.py (`Cohort`, `components`), so they
are identical in scheme to the components the fine-tuned encoder already wrote, and scripts/15_combine_finetune.py
--compare can read them too.

Subcommands (repository root):

  export   out-of-fold scores of one model -> <processed>/components/<model>_<fold hash>_<order hash>/
           fold<k>_components.npz (k = 0..4) and export_meta.json. Sources:
             --source b3              checkpoints of scripts/11_baselines.py (b3_fold<k>.npz)
             --source gbm_structured  checkpoints of scripts/12_gbm.py --variant structured (<outcome>_fold<k>.npz, key "full")
             --source gbm_text        checkpoints of scripts/12_gbm.py --variant text (<outcome>_fold<k>.npz, key "full")
             --source frozen          out-of-fold parquet of notebooks/07_encoder_frozen_eval.ipynb
             --source parquet --path FILE --name NAME   any parquet with note_id and score_reference, score_c1, score_c3
           Without --path the single matching folder or file of the current folds and report order is used.
           The pooled recall and precision from the components are compared with the committed results JSON of the
           model (--expect); the export stops if they differ by more than 0.01 points, because then the scores are not
           the scores behind the published numbers.

  compare  "NAME=FOLDER" "NAME=FOLDER" ...: the first model against each of the others. Checks that every folder has
           the same seed, draws, fold hash, order hash and patient hash, and that the positives and reports agree in
           every fold and every draw (same reports and labels). Prints recall at 3/5/10 % with 95 % percentile
           intervals and the paired differences; --write NAME writes results/models/paired_<NAME>.json (only from a
           clean working tree whose data tag is an ancestor, as every results JSON).

Privacy: the export reads the local labels and scores and writes only aggregates. The components files hold exact
per-fold counts (positives and reports per fold and draw); they are not committed (*.npz is ignored and blocked by the
guard) and are passed only between credentialed team members (decision log, T15). The results JSON written by
compare holds rounded rates and differences only; a rate or difference is hidden as "<10" when one of its counts is
below 10.

Usage:
    python tools/bootstrap_components.py export --source b3
    python tools/bootstrap_components.py export --source frozen
    python tools/bootstrap_components.py compare "Encoder fine-tuned=<folder>" "B3 TF-IDF LR=<folder>"
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

TOOL_VERSION = "0.1.0"
MIN_CELL = 10
TOLERANCE_POINTS = 0.01          # results JSONs round rates to 2 decimals
COMPONENT_KEYS = ("point_tp", "point_k", "point_P", "point_n", "boot_tp", "boot_k", "boot_P", "boot_n")
LINE_UP_KEYS = ("seed", "n_boot", "fold_hash", "order_hash", "subject_hash")

# source -> (glob under <processed> with {fh} and {oh}, model name in the results JSON, results JSON)
SOURCES = {
    "b3": ("model_runs/baselines_{fh}_{oh}_*_full", "B3 TF-IDF LR", "results/models/baselines_cv.json"),
    "gbm_structured": ("model_runs/gbm_structured_{fh}_{oh}_*_full", "GBM full", "results/models/gbm_structured_cv.json"),
    "gbm_text": ("model_runs/gbm_text_{fh}_{oh}_*_full", "GBM+text", "results/models/gbm_text_cv.json"),
    "frozen": ("scores/encoder_frozen_*_oof_{fh}_{oh}_full.parquet", "Encoder frozen LR (Bio_ClinicalBERT)",
               "results/models/encoder_frozen_cv.json"),
    "parquet": (None, None, None),
}


def load_ft():
    """scripts/14_encoder_finetune.py as a module (torch is imported only inside its training functions)."""
    spec = importlib.util.spec_from_file_location("encoder_finetune", REPO_ROOT / "scripts" / "14_encoder_finetune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- reading scores (one array per fold)

def find_input(processed: Path, source: str, fold_hash: str, order_hash: str) -> Path:
    pattern = SOURCES[source][0].format(fh=fold_hash[:12], oh=order_hash[:12])
    matches = sorted(processed.glob(pattern))
    if len(matches) != 1:
        sys.exit(f"{len(matches)} matches for {pattern} under the processed folder; give the one to use with --path.")
    return matches[0]


def check_name_matches(path: Path, fold_hash: str, order_hash: str) -> None:
    """Checkpoint folders of the modelling scripts carry the fold and order hash in their name; arrays inside are in
    the report order of that hash, so a folder of another order cannot be read by position."""
    if f"_{fold_hash[:12]}_{order_hash[:12]}_" not in f"{path.name}_" or not path.name.endswith(("_full", "_full.parquet")):
        sys.exit(f"{path.name}: not a full run with fold hash {fold_hash[:12]} and order hash {order_hash[:12]}.")


def scores_from_npz(folder: Path, cohort, outcomes: tuple, labels: tuple, layout: str) -> dict:
    """Held-out scores per fold from per-fold checkpoints, in cohort order within the fold.
    layout "b3": b3_fold<k>.npz with one array per outcome column; layout "gbm": <label>_fold<k>.npz, array "full"."""
    out = {}
    for fold in range(5):
        size = int((cohort.fold == fold).sum())
        columns = []
        for outcome, label in zip(outcomes, labels):
            path = folder / (f"b3_fold{fold}.npz" if layout == "b3" else f"{label}_fold{fold}.npz")
            if not path.is_file():
                sys.exit(f"{path.name} is missing in {folder.name}: the run is not complete.")
            with np.load(path, allow_pickle=False) as z:
                key = outcome if layout == "b3" else "full"
                if key not in z.files:
                    sys.exit(f"{path.name} has no array {key!r}.")
                columns.append(np.asarray(z[key], dtype=np.float64))
        scores = np.column_stack(columns)
        if scores.shape[0] != size:
            sys.exit(f"fold {fold}: {folder.name} has a different number of reports than the cohort fold.")
        out[fold] = scores
    return out


def scores_from_parquet(path: Path, cohort, labels: tuple) -> dict:
    """Held-out scores per fold from a parquet with note_id and score_<label>, matched to the cohort by note_id."""
    import pandas as pd

    columns = ["note_id"] + [f"score_{label}" for label in labels]
    frame = pd.read_parquet(path)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        sys.exit(f"{path.name} lacks the columns {missing}.")
    frame["note_id"] = frame["note_id"].astype(str)
    if not frame["note_id"].is_unique:
        sys.exit(f"{path.name}: duplicate note_id.")
    position = frame["note_id"].map(cohort.position)
    if position.isna().any() or len(frame) != cohort.n:
        sys.exit(f"{path.name}: the reports are not exactly the train cohort (an out-of-fold file covers all five folds).")
    position = position.to_numpy(dtype=np.int64)
    if "fold" in frame.columns and not np.array_equal(frame["fold"].to_numpy(dtype=np.int64), cohort.fold[position]):
        sys.exit(f"{path.name}: its fold column differs from the team's folds.")
    scores = np.full((cohort.n, len(labels)), np.nan)
    scores[position] = frame[columns[1:]].to_numpy(dtype=np.float64)
    if np.isnan(scores).any():
        sys.exit(f"{path.name}: some reports have no score.")
    return {fold: scores[cohort.fold == fold] for fold in range(5)}


# ---------------------------------------------------------------- export

def export_components(cohort, scores_by_fold: dict, ft, out_dir: Path, meta: dict, log=print) -> dict:
    """fold<k>_components.npz in the scheme of scripts/14_encoder_finetune.py; returns the components per fold."""
    out_dir.mkdir(parents=True, exist_ok=True)
    comps = {}
    for fold in range(5):
        test_pos = np.flatnonzero(cohort.fold == fold)
        scores = scores_by_fold[fold]
        if scores.shape != (len(test_pos), len(ft.OUTCOMES)) or not np.isfinite(scores).all():
            sys.exit(f"fold {fold}: scores missing, not finite or of the wrong shape.")
        comp = ft.components(fold, cohort, test_pos, scores)
        np.savez_compressed(out_dir / f"fold{fold}_components.npz", fold=fold, seed=ft.SEED, n_boot=ft.N_BOOT,
                            outcomes=np.array(ft.LABELS), capacities=np.array(ft.CAPACITIES),
                            fold_hash=cohort.fold_hash, order_hash=cohort.order_hash,
                            subject_hash=cohort.subject_hash, **comp)
        comps[fold] = comp
    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"written: {out_dir.name}/fold0..4_components.npz and export_meta.json")
    return comps


def pooled_rates(comps: dict, labels: tuple, capacities: tuple) -> dict:
    """Pooled recall and precision in percent at the point estimate, {(label, capacity_%): (recall, precision)}."""
    tp = sum(c["point_tp"] for c in comps.values())
    k = sum(c["point_k"] for c in comps.values())
    p = sum(c["point_P"] for c in comps.values())
    return {(label, int(round(100 * f))): (100 * tp[j, c] / p[j], 100 * tp[j, c] / k[j, c])
            for j, label in enumerate(labels) for c, f in enumerate(capacities)}


def check_against_results(rates: dict, results_file: Path, model: str) -> list:
    """Differences (> TOLERANCE_POINTS) between the components and the committed summary rows of the model."""
    rows = [r for r in json.loads(results_file.read_text(encoding="utf-8"))["summary"] if r["model"] == model]
    if not rows:
        return [f"no summary rows for {model!r} in {results_file.name}"]
    problems = []
    for r in rows:
        key = (r["outcome"], int(r["capacity_%"]))
        if key not in rates:
            continue
        for i, column in enumerate(("recall_%", "precision_%")):
            if isinstance(r[column], str):
                continue                                 # hidden cell
            if abs(rates[key][i] - float(r[column])) > TOLERANCE_POINTS + 1e-9:
                problems.append(f"{key[0]} {key[1]} % {column}: components {rates[key][i]:.2f}, results {r[column]}")
    found = {(r["outcome"], int(r["capacity_%"])) for r in rows}
    if not set(rates) <= found:
        problems.append(f"{results_file.name} lacks rows for {sorted(set(rates) - found)}")
    return problems


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def tool_provenance() -> dict:
    files = ["tools/bootstrap_components.py", "scripts/14_encoder_finetune.py"]
    return {"tool_version": TOOL_VERSION, "code_commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_committed_and_unchanged": all(git("ls-files", f) for f in files)
            and git("status", "--porcelain", "--", *files) == "",
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def cmd_export(args) -> int:
    from addenda.config import load_config

    if args.source == "parquet" and (args.path is None or args.name is None):
        sys.exit("--source parquet needs --path and --name.")
    ft = load_ft()
    processed = Path(load_config().processed)
    cohort = ft.Cohort(processed, debug=False)
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")
    _, default_model, default_results = SOURCES[args.source]
    path = Path(args.path).expanduser() if args.path else find_input(processed, args.source, cohort.fold_hash, cohort.order_hash)
    if args.source in ("b3", "gbm_structured", "gbm_text", "frozen"):
        check_name_matches(path, cohort.fold_hash, cohort.order_hash)
    name = args.name or default_model
    print(f"source: {args.source}, {path.name}; model name: {name}")

    if args.source == "b3":
        scores = scores_from_npz(path, cohort, ft.OUTCOMES, ft.LABELS, "b3")
        inputs = sorted(path.glob("b3_fold[0-4].npz"))
    elif args.source in ("gbm_structured", "gbm_text"):
        scores = scores_from_npz(path, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
        inputs = sorted(f for label in ft.LABELS for f in path.glob(f"{label}_fold[0-4].npz"))
    else:
        scores = scores_from_parquet(path, cohort, ft.LABELS)
        inputs = [path]

    out_dir = Path(args.out).expanduser() if args.out else \
        processed / "components" / f"{slug(name)}_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}"
    meta = {"model": name, "source": args.source, "input": path.name,
            "input_sha256": {f.name: sha_file(f) for f in inputs}, **tool_provenance(),
            "fold_hash": cohort.fold_hash, "order_hash": cohort.order_hash, "subject_hash": cohort.subject_hash,
            "seed": int(ft.SEED), "n_boot": int(ft.N_BOOT)}
    comps = export_components(cohort, scores, ft, out_dir, meta)

    rates = pooled_rates(comps, ft.LABELS, ft.CAPACITIES)
    for (label, cap), (rec, pre) in rates.items():
        print(f"  {label:<10} {cap:>2} %   recall {rec:6.2f}   precision {pre:6.2f}")
    results_file = Path(args.expect) if args.expect else (REPO_ROOT / default_results if default_results else None)
    expect_model = args.expect_model or default_model
    if results_file is None:
        print("No results JSON to check against (give --expect FILE --expect-model NAME to check).")
    else:
        problems = check_against_results(rates, results_file, expect_model)
        if problems:
            print("DIFFERS from the committed results; do not use these components:\n  " + "\n  ".join(problems))
            return 1
        print(f"matches {results_file.name} ({expect_model}) within {TOLERANCE_POINTS} points")
    if not meta["code_committed_and_unchanged"]:
        print("Warning: the tool or scripts/14 is not committed or has local changes; compare --write will refuse.")
    print(f"components folder: {out_dir}")
    return 0


# ---------------------------------------------------------------- compare

def read_folder(folder: Path) -> tuple[dict, dict]:
    comps = {}
    for fold in range(5):
        path = folder / f"fold{fold}_components.npz"
        if not path.is_file():
            sys.exit(f"{folder.name}: {path.name} is missing.")
        with np.load(path, allow_pickle=False) as z:
            comps[fold] = {k: z[k] for k in z.files}
    meta_file = folder / "export_meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    else:                                               # a run folder of scripts/14 (components written by the run)
        fold_meta = folder / "fold0_meta.json"
        m = json.loads(fold_meta.read_text(encoding="utf-8")) if fold_meta.is_file() else {}
        meta = {"source": "scripts/14_encoder_finetune.py run folder", "input": folder.name,
                "code_commit": m.get("code_commit", ""),
                "code_committed_and_unchanged": m.get("script_committed_and_unchanged")}
    return comps, meta


def line_up_problems(models: dict) -> list:
    """Everything that must be identical across models for a draw-by-draw comparison."""
    names = list(models)
    ref = models[names[0]]
    problems = []
    for name in names[1:]:
        for fold in range(5):
            a, b = ref[fold], models[name][fold]
            for key in LINE_UP_KEYS:
                if str(a[key]) != str(b[key]):
                    problems.append(f"{name}, fold {fold}: {key} differs")
            if list(a["outcomes"]) != list(b["outcomes"]) or list(a["capacities"]) != list(b["capacities"]):
                problems.append(f"{name}, fold {fold}: outcomes or capacities differ")
            for key in ("point_P", "point_n", "boot_P", "boot_n"):
                if a[key].shape != b[key].shape or not np.array_equal(a[key], b[key]):
                    problems.append(f"{name}, fold {fold}: {key} differs (other reports, labels or draws)")
    return problems


def pooled(comps: dict, prefix: str):
    return tuple(sum(c[f"{prefix}_{x}"] for c in comps.values()) for x in ("tp", "k", "P", "n"))


def compare_rows(models: dict) -> tuple[list, list]:
    """Recall with 95 % percentile intervals per model, and paired differences (first model minus each other)."""
    with np.errstate(divide="ignore", invalid="ignore"):         # only hidden cells can have zero positives
        return _compare_rows(models)


def _compare_rows(models: dict) -> tuple[list, list]:
    names = list(models)
    first = models[names[0]][0]
    labels = [str(x) for x in first["outcomes"]]
    caps = [float(x) for x in first["capacities"]]
    pooled_all = {name: (pooled(c, "point"), pooled(c, "boot")) for name, c in models.items()}
    recall_rows, paired_rows = [], []
    for name, ((tp, k, p, n), (btp, bk, bp, bn)) in pooled_all.items():
        for j, label in enumerate(labels):
            for c, f in enumerate(caps):
                small = min(tp[j, c], p[j]) < MIN_CELL - 0.5
                draws = 100 * btp[:, j, c] / bp[:, j]
                recall_rows.append({"model": name, "outcome": label, "capacity_%": int(round(100 * f)),
                                    "recall_%": "<10" if small else
                                    [round(float(100 * tp[j, c] / p[j]), 2)]
                                    + [round(float(v), 2) for v in np.percentile(draws, [2.5, 97.5])]})
    (tp, k, p, n), (btp, bk, bp, bn) = pooled_all[names[0]]
    for other in names[1:]:
        (otp, ok_, op, on), (obtp, obk, obp, obn) = pooled_all[other]
        for j, label in enumerate(labels):
            for c, f in enumerate(caps):
                small = min(tp[j, c], p[j], otp[j, c], op[j]) < MIN_CELL - 0.5
                d_point = 100 * tp[j, c] / p[j] - 100 * otp[j, c] / op[j]
                d_draws = 100 * btp[:, j, c] / bp[:, j] - 100 * obtp[:, j, c] / obp[:, j]
                lo, hi = np.percentile(d_draws, [2.5, 97.5])
                per_fold = [100 * models[names[0]][f_]["point_tp"][j, c] / models[names[0]][f_]["point_P"][j]
                            - 100 * models[other][f_]["point_tp"][j, c] / models[other][f_]["point_P"][j]
                            for f_ in range(5)]
                paired_rows.append({"pair": f"{names[0]} - {other}", "outcome": label,
                                    "capacity_%": int(round(100 * f)),
                                    "recall_%_difference": "<10" if small else
                                    [round(float(d_point), 2), round(float(lo), 2), round(float(hi), 2)],
                                    "folds_first_higher": "<10" if small else int(sum(d > 0 for d in per_fold))})
    return recall_rows, paired_rows


def cmd_compare(args) -> int:
    if len(args.models) < 2:
        sys.exit("give at least two NAME=FOLDER")
    models, metas = {}, {}
    for item in args.models:
        name, sep, folder = item.partition("=")
        if not sep or not name or not folder:
            sys.exit(f"{item!r}: expected NAME=FOLDER")
        models[name], metas[name] = read_folder(Path(folder).expanduser())
    problems = line_up_problems(models)
    if problems:
        sys.exit("The components do not line up:\n  " + "\n  ".join(problems))
    recall_rows, paired_rows = compare_rows(models)

    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_rows", None, "display.max_colwidth", 80):
        print(pd.DataFrame(recall_rows).to_string(index=False))
        print(pd.DataFrame(paired_rows).to_string(index=False))

    if not args.write:
        return 0
    from addenda.models import results as R
    from addenda.models import settings as S

    not_clean = [n for n, m in metas.items() if not m.get("code_committed_and_unchanged")]
    if not_clean:
        sys.exit(f"--write refused: components of {not_clean} were made from uncommitted or changed code.")
    first = models[next(iter(models))][0]
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/bootstrap_components.py", TOOL_VERSION)
    settings = {"seed": int(first["seed"]), "n_boot": int(first["n_boot"]),
                "capacities": [float(x) for x in first["capacities"]], "outcomes": [str(x) for x in first["outcomes"]],
                "pairing": "same patient-bootstrap draws (default_rng(seed), patients in cohort order), checked by "
                           "fold, order and patient hash and by equal positives and reports in every fold and draw",
                "models": {n: {k: m.get(k) for k in ("source", "input", "tool_version", "code_commit")}
                           for n, m in metas.items()}}
    payload = {"recall": {"format": "[estimate, ci_low, ci_high], percent; pooled over the five folds",
                          "rows": recall_rows},
               "paired_differences": {"format": "[estimate, ci_low, ci_high], percentage points (first model minus "
                                                "other); folds_first_higher counts folds, not reports",
                                      "rows": paired_rows}}
    path = REPO_ROOT / "results" / "models" / f"paired_{slug(args.write)}.json"
    R.write_results(path, payload, prov=prov, settings=settings, data_versions={"text_rules": "see export metas"},
                    fold_hash=str(first["fold_hash"]), debug=False, overwrite=args.overwrite)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="out-of-fold scores of one model -> bootstrap components (local)")
    ex.add_argument("--source", required=True, choices=list(SOURCES))
    ex.add_argument("--path", default=None, help="checkpoint folder or parquet (default: the single match)")
    ex.add_argument("--name", default=None, help="model name (default: the name in the results JSON)")
    ex.add_argument("--out", default=None, help="output folder (default: <processed>/components/<model>_<hashes>)")
    ex.add_argument("--expect", default=None, help="results JSON to check against (default per source)")
    ex.add_argument("--expect-model", default=None, help="model name in that JSON (default per source)")
    co = sub.add_parser("compare", help="paired differences from components folders (first model minus each other)")
    co.add_argument("models", nargs="+", metavar="NAME=FOLDER")
    co.add_argument("--write", default=None, metavar="NAME", help="write results/models/paired_<NAME>.json")
    co.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    return cmd_export(args) if args.command == "export" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
