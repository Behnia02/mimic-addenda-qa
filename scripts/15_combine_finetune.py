#!/usr/bin/env python3
"""Combine the per-fold outputs of scripts/14_encoder_finetune.py into one results table (aggregates only).

Run from the repository root, encoder environment active, on the machine that holds the fold outputs:
    python scripts/15_combine_finetune.py                       # all five folds -> results JSON + table
    python scripts/15_combine_finetune.py --per-fold-only       # any folds present: per-fold recall only, writes nothing
    python scripts/15_combine_finetune.py --compare "B3 TF-IDF LR=<folder with fold<k>_components.npz>"

What it does:
  - checks every fold: same settings, fold hash, order hash, subject hash, seed and number of draws
  - recomputes the point components (tp, k, P, n at 3/5/10 %) from the local scores and labels and checks that they
    equal the saved components (so the scores and the components describe the same run)
  - AUPRC per fold from the local scores (same definition as sklearn's average_precision_score), averaged over folds
  - pools the folds as the baseline notebooks do (sum of tp and k over folds) and gives 95 % percentile intervals from
    the 1,000 patient-bootstrap draws (same draws as notebook 07)
  - optional: paired differences against other models whose components were made with the same scheme
  - writes results/models/encoder_finetuned_cv.json (no integer from 1 to 9 outside the allowed fields, no string
    longer than 100 characters, rates hidden as "<10" when a count is below 10)

Privacy: reads the local scores and labels; prints and writes only aggregates.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_VERSION = "0.1.0"
MIN_CELL = 10
MODEL = "Encoder fine-tuned (Bio_ClinicalBERT)"
OUT = REPO_ROOT / "results" / "models" / "encoder_finetuned_cv.json"
ALLOWED_SMALL_INT_FIELDS = {"capacity_%", "fold", "n_folds"}     # as in tests/test_results_no_small_cells.py


def load_ft():
    spec = importlib.util.spec_from_file_location("ft", REPO_ROOT / "scripts" / "14_encoder_finetune.py")
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    return ft


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-folder", default=None, help="name of the encft_..._full folder (needed if there are several)")
    ap.add_argument("--per-fold-only", action="store_true", help="print per-fold recall for the folds present; write nothing")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME=FOLDER",
                    help="another model's fold<k>_components.npz folder (same scheme) for paired differences")
    return ap.parse_args()


def rate_or_hidden(num, den):
    if round(float(num)) < MIN_CELL or round(float(den)) < MIN_CELL:
        return "<10"
    return round(100 * float(num) / float(den), 2)


def average_precision(y, score):
    """Same as sklearn.metrics.average_precision_score (ties grouped by threshold)."""
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="mergesort")
    s, y = np.asarray(score, dtype=np.float64)[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]          # last index of each distinct threshold
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def read_components(folder: Path, folds):
    comps = {}
    for f in folds:
        p = folder / f"fold{f}_components.npz"
        if not p.is_file():
            sys.exit(f"{p} is missing.")
        with np.load(p, allow_pickle=False) as z:
            comps[f] = {k: z[k] for k in z.files}
    return comps


def check_same(comps, ref, what):
    for f, c in comps.items():
        for key in ("seed", "n_boot", "fold_hash", "order_hash", "subject_hash"):
            if str(c[key]) != str(ref[key]):
                sys.exit(f"{what}, fold {f}: {key} differs, so the draws do not line up.")
        if list(c["outcomes"]) != list(ref["outcomes"]) or list(c["capacities"]) != list(ref["capacities"]):
            sys.exit(f"{what}, fold {f}: outcomes or capacities differ.")


def pooled(comps, prefix):
    tp = sum(c[f"{prefix}_tp"] for c in comps.values())
    k = sum(c[f"{prefix}_k"] for c in comps.values())
    p = sum(c[f"{prefix}_P"] for c in comps.values())
    n = sum(c[f"{prefix}_n"] for c in comps.values())
    return tp, k, p, n


def check_json(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            check_json(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for value in node:
            check_json(value, path)
    elif isinstance(node, str) and len(node) > 100:
        sys.exit(f"leak guard: string longer than 100 characters at {path}; nothing written.")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        if path.rsplit(".", 1)[-1] not in ALLOWED_SMALL_INT_FIELDS:
            sys.exit(f"leak guard: integer between 1 and 9 at {path}; nothing written.")


def main():
    args = parse_args()
    ft = load_ft()
    processed = Path(ft.load_config().processed)
    dirs = sorted((processed / "dev_checkpoints").glob("encft_*_full"))
    if args.run_folder:
        dirs = [d for d in dirs if d.name == args.run_folder]
    if len(dirs) != 1:
        sys.exit(f"Found {len(dirs)} full run folders: {[d.name for d in dirs]}. Choose one with --run-folder.")
    run_dir = dirs[0]
    tag = run_dir.name[len("encft_"):]
    folds = [f for f in range(ft.N_FOLDS) if (run_dir / f"fold{f}_meta.json").is_file()]
    if not folds:
        sys.exit("No finished fold in the run folder.")
    if not args.per_fold_only and folds != list(range(ft.N_FOLDS)):
        sys.exit(f"Only folds {folds} are finished. Use --per-fold-only, or wait for all five.")
    metas = {f: json.loads((run_dir / f"fold{f}_meta.json").read_text()) for f in folds}
    settings = metas[folds[0]]["settings"]
    if any(m["settings"] != settings for m in metas.values()):
        sys.exit("The folds were run with different settings.")
    print(f"run folder {run_dir.name}: folds {folds}")

    comps = read_components(run_dir, folds)
    ref = comps[folds[0]]
    check_same(comps, ref, "fine-tuned run")
    labels = [str(x) for x in ref["outcomes"]]
    caps = [float(x) for x in ref["capacities"]]

    cohort = ft.Cohort(processed, debug=False)
    if cohort.fold_hash != str(ref["fold_hash"]) or cohort.order_hash != str(ref["order_hash"]):
        sys.exit("The local cohort does not match the run (fold or order hash).")

    per_fold, auprc = [], {label: [] for label in labels}
    for f in folds:
        table = pd.read_parquet(processed / "scores" / f"encoder_finetuned_{tag}_fold{f}.parquet")
        pos = table["note_id"].astype(str).map(cohort.position)
        if pos.isna().any() or len(table) != int((cohort.fold == f).sum()):
            sys.exit(f"fold {f}: the scores file does not cover the held-out fold exactly.")
        pos = pos.to_numpy(dtype=np.int64)
        for j, label in enumerate(labels):
            score = table[f"score_{label}"].to_numpy(dtype=np.float64)
            y = cohort.y[pos, j].astype(np.float64)
            order = ft.rank_order(score, ft.SEED + f)
            tp, k, p, n = ft.topk_counts(y[order], np.ones(len(order)))
            saved = comps[f]
            if not (np.allclose(tp, saved["point_tp"][j]) and np.allclose(k, saved["point_k"][j])
                    and np.isclose(p, saved["point_P"][j]) and np.isclose(n, saved["point_n"][j])):
                sys.exit(f"fold {f}, {label}: saved components do not match the scores file.")
            auprc[label].append(average_precision(y, score))
            per_fold.append({"fold": f, "outcome": label, "recall_%@3": rate_or_hidden(tp[0], p),
                             "AUPRC": round(auprc[label][-1], 4)})
    print("components match the local scores in every fold")
    print(pd.DataFrame(per_fold).to_string(index=False))
    if args.per_fold_only:
        print("per-fold only: nothing written.")
        return 0

    tp, k, p, n = pooled(comps, "point")
    btp, bk, bp, bn = pooled(comps, "boot")
    summary, intervals = [], []
    for j, label in enumerate(labels):
        prevalence = rate_or_hidden(p[j], n[j])
        for c, f in enumerate(caps):
            precision, recall = rate_or_hidden(tp[j, c], k[j, c]), rate_or_hidden(tp[j, c], p[j])
            hidden = "<10" in (precision, prevalence)
            summary.append({"model": MODEL, "outcome": label, "capacity_%": int(round(f * 100)),
                            "precision_%": precision, "recall_%": recall,
                            "lift": "<10" if hidden else round(float((tp[j, c] / k[j, c]) / (p[j] / n[j])), 2),
                            "ceiling_precision_%": "<10" if prevalence == "<10" else round(min(100.0, 100 * p[j] / n[j] / f), 1),
                            "mean_AUPRC": round(float(np.mean(auprc[label])), 4)})
            rec_d = 100 * btp[:, j, c] / bp[:, j]
            pre_d = 100 * btp[:, j, c] / bk[:, j, c]
            intervals.append({"outcome": label, "capacity_%": int(round(f * 100)),
                              "recall_%": [round(float(100 * tp[j, c] / p[j]), 2)] + [round(float(v), 2) for v in np.percentile(rec_d, [2.5, 97.5])],
                              "precision_%": [round(float(100 * tp[j, c] / k[j, c]), 2)] + [round(float(v), 2) for v in np.percentile(pre_d, [2.5, 97.5])]})
            if hidden:
                intervals[-1]["recall_%"] = intervals[-1]["precision_%"] = "<10"

    paired = []
    for item in args.compare:
        name, _, folder = item.partition("=")
        other = read_components(Path(folder).expanduser(), folds)
        check_same(other, ref, name)
        otp, ok_, op, _ = pooled(other, "point")
        obtp, obk, obp, _ = pooled(other, "boot")
        for j, label in enumerate(labels):
            for c, f in enumerate(caps):
                d_point = 100 * tp[j, c] / p[j] - 100 * otp[j, c] / op[j]
                d_draws = 100 * btp[:, j, c] / bp[:, j] - 100 * obtp[:, j, c] / obp[:, j]
                lo, hi = np.percentile(d_draws, [2.5, 97.5])
                small = min(tp[j, c], p[j], otp[j, c], op[j]) < MIN_CELL - 0.5
                paired.append({"pair": f"{MODEL} - {name}", "outcome": label, "capacity_%": int(round(f * 100)),
                               "recall_%_difference": "<10" if small else
                               [round(float(d_point), 2), round(float(lo), 2), round(float(hi), 2)]})

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    m0 = metas[folds[0]]
    payload = {
        "provenance": {"combine_script_version": SCRIPT_VERSION, "combine_commit": git("rev-parse", "HEAD"),
                       "run_commit": m0.get("code_commit", ""), "run_device": m0.get("device", ""),
                       "torch": m0.get("torch", ""), "transformers": m0.get("transformers", ""),
                       "run_folder": run_dir.name},
        "settings": {"model": settings["model"], "revision": settings["revision"], "seed": settings["seed"],
                     "n_folds": settings["n_folds"], "neg_frac": settings["neg_frac"],
                     "max_length": settings["max_length"], "head_tokens": settings["head_tokens"],
                     "effective_batch": settings["effective_batch"], "lr": settings["lr"],
                     "weight_decay": settings["weight_decay"], "warmup_share": settings["warmup_share"],
                     "clip_norm": settings["clip_norm"], "n_boot": settings["n_boot"],
                     "training": f"one epoch; micro-batch {settings['micro_batch']} x accumulation "
                                 f"{settings['accumulation']}; fp32; no tuning",
                     "training_sample": "B3 sample: all reference positives + 10 % of negatives, weights 1/0.10",
                     "heads": "one model, three logits (reference, c1, c3), weighted BCE"},
        "fold_assignment_sha256": str(ref["fold_hash"]),
        "summary": summary,
        "intervals": {"format": "[estimate, ci_low, ci_high], percent; 1,000 patient-bootstrap draws", "rows": intervals},
        "per_fold": per_fold,
        "paired_differences": {"format": "[estimate, ci_low, ci_high], percentage points", "rows": paired},
    }
    check_json(payload)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(pd.DataFrame(summary).to_string(index=False))
        print(pd.DataFrame(intervals).to_string(index=False))
        if paired:
            print(pd.DataFrame(paired).to_string(index=False))
    print("written:", OUT.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
