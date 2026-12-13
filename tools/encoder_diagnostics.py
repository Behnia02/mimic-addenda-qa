#!/usr/bin/env python3
"""Encoder diagnostics on the train CV: overlap with B3, truncation and a fixed 50/50 rank fusion (step 1 of the
encoder and fusion track; protocol section 6i).

Questions, all on the out-of-fold scores of the grouped 5-fold CV of the train split (validation and test untouched):
  A. Truncation. The fine-tuned encoder reads the first 128 + last 382 tokens of reports longer than 510 tokens.
     Does it lose more ground to B3 on truncated reports than on the others? The queue stays the global queue of the
     fold (all reports, k = capacity x n); recall within a subgroup = positives of the subgroup in the queue / positives
     of the subgroup. Difference of differences, on the same patient-bootstrap draws:
         (ENC - B3 | truncated) - (ENC - B3 | not truncated)
     Truncated and long are almost the same thing, so a negative value is compatible with truncation costing recall;
     it does not show that truncation causes it (only the windows pilot can test that).
  B. Overlap. In the queue at 3/5/10 %: positives found by both models, only by B3, only by ENC, by neither; queue
     overlap; share of truncated reports in each queue and among the exclusive positives.
  C. Fusion. Fixed, untuned 50/50 mean of the within-fold rank percentiles.
     Primary: B3 + ENC, compared with B3 (the reference model under the tie rule of protocol section 3) and, as an
     extra comparator, with GBM+text. Secondary (declared, never replaces the primary): GBM+text + ENC. B3 + GBM+text
     + ENC is not run (GBM+text already contains the B3 score). The decision uses recall at 3 % for the reference
     outcome (protocol P4 and 6i); every other outcome and capacity is descriptive.

Everything is computed with the project's own functions: the cohort, folds, tie-break and patient-bootstrap draws of
scripts/14_encoder_finetune.py (`Cohort`, `components`, `rank_order`), the score readers and paired summaries of
tools/bootstrap_components.py. Subgroup recall on the global queue is obtained by passing `components` labels that are
0 outside the subgroup: the queue and k do not change, tp and P count only the subgroup's positives.

Checks before any result is printed (the run stops if one fails):
  - cohort, fold hash and order hash (as every modelling script);
  - B3 scores reproduce baselines_cv.json within 0.01 points (as `bootstrap_components.py export`);
  - ENC scores reproduce, exactly, the components the encoder run wrote (alignment by note_id is right);
  - truncated + not truncated = all, for tp and positives, in every fold and draw;
  - all components line up (seed, draws, hashes, positives and reports per draw).

Usage (repository root, encoder environment: the truncation flag needs the Bio_ClinicalBERT tokenizer):
    python tools/encoder_diagnostics.py
    python tools/encoder_diagnostics.py --enc-key 76a8a3eee794     # another encoder run (protocol 6i-c)
    python tools/encoder_diagnostics.py --enc-key db82039a5c32 --base-model radbert --skip-fusion
                                                                  # another base model: its own tokenizer (0.4.0)
--enc-key is the 12-character settings key in the name of the encoder run folder (encft_<fold>_<order>_<key>_full).
The default is the original head+tail run; with another key the output file carries the key in its name, so the
output of the original run is not overwritten. Nothing else changes: same checks, same fusion rule (6i B).
The token lengths are cached in <processed>/diagnostics/ (local only), so a rerun does not tokenise again.

Privacy: reads local scores, labels and text; prints and writes aggregates only. A count or rate is hidden as "<10"
when one of its counts is between 1 and 9. The JSON goes to <processed>/diagnostics/ (local, not committed); it can
be copied to results/ only after review and tests/test_results_no_small_cells.py.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

TOOL_VERSION = "0.4.0"
B3_RUN = "baselines_7b4d7ed69a97_133ff4e0639e_f548003e6969_full"
GT_RUN = "gbm_text_7b4d7ed69a97_133ff4e0639e_8118f48c5677_full"
ENC_PREFIX = "7b4d7ed69a97_133ff4e0639e"
ENC_KEY = "be9d09a567d7"                     # original head+tail run; --enc-key selects another run
ENC_TAG = f"{ENC_PREFIX}_{ENC_KEY}_full"
ENC_RUN = f"encft_{ENC_TAG}"
ENC_SCORES = f"encoder_finetuned_{ENC_TAG}_fold{{k}}.parquet"
MIN_CELL = 10
SUPPRESSED = "<10"


def encoder_names(key: str) -> tuple[str, str]:
    """(run folder, score file pattern with {k}) of the encoder run with this settings key."""
    if not re.fullmatch(r"[0-9a-f]{12}", key):
        sys.exit(f"--enc-key {key!r}: expected the 12 hexadecimal characters of the run folder name.")
    tag = f"{ENC_PREFIX}_{key}_full"
    return f"encft_{tag}", f"encoder_finetuned_{tag}_fold{{k}}.parquet"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tools():
    """(bootstrap_components module, scripts/14 module)."""
    bc = load_module("bootstrap_components", REPO_ROOT / "tools" / "bootstrap_components.py")
    return bc, bc.load_ft()


def hidden(n) -> bool:
    return 0.5 <= float(n) < MIN_CELL - 0.5


def count_or_hidden(n):
    return SUPPRESSED if hidden(n) else int(round(float(n)))


def pct_or_hidden(num, den):
    return SUPPRESSED if hidden(num) or hidden(den) or float(den) == 0 else round(100 * float(num) / float(den), 2)


# ---------------------------------------------------------------- inputs

def encoder_scores(files: list, cohort, bc, labels: tuple) -> dict:
    """Held-out encoder scores per fold, matched to the cohort by note_id with the checks of
    bootstrap_components.scores_from_parquet (which expects one file covering all five folds)."""
    import pandas as pd

    frames = []
    for k, f in enumerate(files):
        if not Path(f).is_file():
            sys.exit(f"{Path(f).name} is missing.")
        frame = pd.read_parquet(f)
        if "fold" not in frame.columns or set(frame["fold"].astype(int)) != {k}:
            sys.exit(f"{Path(f).name}: its fold column is not {k}.")
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "encoder_oof.parquet"
        frame.to_parquet(path, index=False)
        del frame, frames
        return bc.scores_from_parquet(path, cohort, labels)


def text_key(processed: Path, cohort, ft) -> str:
    from addenda.text import RULES_VERSION

    st = (processed / "text_clean.parquet").stat()
    fingerprint = f"{RULES_VERSION}|{st.st_size}|{st.st_mtime_ns}"
    return (f"{cohort.order_hash[:12]}_{ft.MODEL_REVISION[:12]}_"
            f"{__import__('hashlib').sha256(fingerprint.encode()).hexdigest()[:12]}")


def token_lengths(processed: Path, cohort, ft, cache_dir: Path) -> np.ndarray:
    """Tokens per report as the encoder counts them (text_clean, no special tokens, no truncation; scripts/14
    `encode`). Truncated = more than MAX_LENGTH - 2 tokens. Cached locally; the cache name carries the order hash,
    the tokenizer revision, the text rules version and the size and modification time of text_clean.parquet, so a
    change of the text makes a new cache."""
    cache = cache_dir / f"token_lengths_{text_key(processed, cohort, ft)}.npy"
    if cache.is_file():
        lengths = np.load(cache)
        if lengths.shape == (cohort.n,) and (lengths >= 0).all():
            print(f"token lengths read from {cache.name}")
            return lengths
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ft.MODEL_NAME, revision=ft.MODEL_REVISION)
    if not tok.is_fast:
        sys.exit("A fast tokenizer is needed.")
    tok.model_max_length = 10**9
    lengths = np.full(cohort.n, -1, dtype=np.int32)
    pf = pq.ParquetFile(processed / "text_clean.parquet")
    print("tokenising the train cohort (once; about 10-30 min) ...", flush=True)
    for bi, batch in enumerate(pf.iter_batches(batch_size=ft.TEXT_BATCH, columns=["note_id", "text_clean"])):
        part = batch.to_pandas()
        pos = part["note_id"].astype(str).map(cohort.position)
        keep = pos.notna().to_numpy()
        if not keep.any():
            continue
        texts = part.loc[keep, "text_clean"].fillna("").tolist()
        ids = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
        lengths[pos[keep].to_numpy(dtype=np.int64)] = [len(x) for x in ids]
        if (bi + 1) % 20 == 0:
            print(f"  {bi + 1} text batches", flush=True)
    if (lengths < 0).any():
        sys.exit("Some train reports have no text row.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache, lengths)
    return lengths


# ---------------------------------------------------------------- building blocks (tested on synthetic data)

def with_labels(cohort, keep: np.ndarray):
    """Shallow copy of the cohort whose labels are 0 outside ``keep`` (same reports, patients and draws)."""
    c = copy.copy(cohort)
    c.y = cohort.y * keep.astype(cohort.y.dtype)[:, None]
    return c


def rank_fusion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fixed 50/50 mean of within-fold rank percentiles (average ranks for ties), per outcome column."""
    from scipy.stats import rankdata

    n = a.shape[0]
    return 0.5 * rankdata(a, axis=0) / n + 0.5 * rankdata(b, axis=0) / n


def fold_components(ft, cohort, scores_by_fold: dict) -> dict:
    """scripts/14 `components` per fold, plus the fields bootstrap_components.compare expects."""
    comps = {}
    for fold in range(ft.N_FOLDS):
        test_pos = np.flatnonzero(cohort.fold == fold)
        comp = ft.components(fold, cohort, test_pos, scores_by_fold[fold])
        comp.update(fold=fold, seed=ft.SEED, n_boot=ft.N_BOOT, outcomes=np.array(ft.LABELS),
                    capacities=np.array(ft.CAPACITIES), fold_hash=cohort.fold_hash, order_hash=cohort.order_hash,
                    subject_hash=cohort.subject_hash)
        comps[fold] = comp
    return comps


def pooled_recall(comps: dict):
    """Point counts and recall (%) pooled over folds, and recall per draw: tp (O, C), P (O,), rec (O, C), draws (B, O, C)."""
    tp = sum(c["point_tp"] for c in comps.values())
    p = sum(c["point_P"] for c in comps.values())
    btp = sum(c["boot_tp"] for c in comps.values())
    bp = sum(c["boot_P"] for c in comps.values())
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp, p, 100 * tp / p[:, None], 100 * btp / bp[:, :, None]


def additivity_problems(parts: list, whole: dict) -> list:
    """Subgroup components must add up to the whole cohort in every fold and draw (tp and P; k and n unchanged)."""
    problems = []
    for fold, comp in whole.items():
        for key in ("point_tp", "point_P", "boot_tp", "boot_P"):
            if not np.allclose(sum(p[fold][key] for p in parts), comp[key], rtol=0, atol=1e-6):
                problems.append(f"fold {fold}: {key} of the subgroups does not add up")
        for key in ("point_k", "point_n", "boot_k", "boot_n"):
            if any(not np.array_equal(p[fold][key], comp[key]) for p in parts):
                problems.append(f"fold {fold}: {key} changed in a subgroup")
    return problems


def did_rows(enc_t: dict, b3_t: dict, enc_n: dict, b3_n: dict, labels, capacities) -> list:
    """(ENC - B3 | truncated) - (ENC - B3 | not truncated), point and 95 % percentile interval on the same draws."""
    cells = [pooled_recall(c) for c in (enc_t, b3_t, enc_n, b3_n)]
    rows = []
    for j, label in enumerate(labels):
        for c, f in enumerate(capacities):
            small = any(hidden(tp[j, c]) or hidden(p[j]) for tp, p, _, _ in cells)
            (_, _, et, det), (_, _, bt, dbt), (_, _, en, den), (_, _, bn, dbn) = cells
            gap_t, gap_n = et[j, c] - bt[j, c], en[j, c] - bn[j, c]
            d_t, d_n = det[:, j, c] - dbt[:, j, c], den[:, j, c] - dbn[:, j, c]
            did, d_did = gap_t - gap_n, d_t - d_n
            per_fold = []
            for fold in enc_t:
                r = [100 * m[fold]["point_tp"][j, c] / m[fold]["point_P"][j] if m[fold]["point_P"][j] else np.nan
                     for m in (enc_t, b3_t, enc_n, b3_n)]
                per_fold.append((r[0] - r[1]) - (r[2] - r[3]))
            interval = lambda est, d: [round(float(est), 2)] + [round(float(v), 2) for v in np.percentile(d, [2.5, 97.5])]
            rows.append({"outcome": label, "capacity_%": int(round(100 * f)),
                         "ENC-B3 truncated": SUPPRESSED if small else interval(gap_t, d_t),
                         "ENC-B3 not truncated": SUPPRESSED if small else interval(gap_n, d_n),
                         "difference of differences": SUPPRESSED if small else interval(did, d_did),
                         "folds_did_below_0": SUPPRESSED if small else int(np.sum(np.array(per_fold) < 0))})
    return rows


def queue_positions(ft, fold: int, test_pos: np.ndarray, score: np.ndarray, capacity: float) -> np.ndarray:
    """Cohort positions of the first floor(capacity x n) reports of the fold queue (same tie-break as the metrics).
    The fractional last report of the metrics is left out: overlap is a description, not a metric."""
    order = test_pos[ft.rank_order(score, ft.SEED + fold)]
    return order[:int(math.floor(capacity * len(test_pos)))]


def overlap_rows(ft, cohort, scores_a: dict, scores_b: dict, long_report: np.ndarray, names=("B3", "ENC")) -> list:
    """Positives found by both, only A, only B, neither; queue overlap; truncated share of queues and of the
    exclusive positives. Pooled over folds."""
    a, b = names
    rows = []
    for j, label in enumerate(ft.LABELS):
        y = cohort.y[:, j] > 0
        for f in ft.CAPACITIES:
            n = {key: 0 for key in ("P", "both", "only_a", "only_b", "neither", "queue", "queue_both",
                                    "long_in_a", "long_in_b", "long_only_a", "long_only_b", "reports", "long_reports")}
            for fold in range(ft.N_FOLDS):
                test_pos = np.flatnonzero(cohort.fold == fold)
                in_a = np.zeros(cohort.n, dtype=bool)
                in_b = np.zeros(cohort.n, dtype=bool)
                in_a[queue_positions(ft, fold, test_pos, scores_a[fold][:, j], f)] = True
                in_b[queue_positions(ft, fold, test_pos, scores_b[fold][:, j], f)] = True
                t = np.zeros(cohort.n, dtype=bool)
                t[test_pos] = True
                pos = t & y
                n["P"] += pos.sum()
                n["both"] += (pos & in_a & in_b).sum()
                n["only_a"] += (pos & in_a & ~in_b).sum()
                n["only_b"] += (pos & ~in_a & in_b).sum()
                n["neither"] += (pos & ~in_a & ~in_b).sum()
                n["queue"] += in_a.sum()
                n["queue_both"] += (in_a & in_b).sum()
                n["long_in_a"] += (in_a & long_report).sum()
                n["long_in_b"] += (in_b & long_report).sum()
                n["long_only_a"] += (pos & in_a & ~in_b & long_report).sum()
                n["long_only_b"] += (pos & ~in_a & in_b & long_report).sum()
                n["reports"] += t.sum()
                n["long_reports"] += (t & long_report).sum()
            rows.append({"outcome": label, "capacity_%": int(round(100 * f)), "positives": count_or_hidden(n["P"]),
                         "found by both": count_or_hidden(n["both"]), f"only {a}": count_or_hidden(n["only_a"]),
                         f"only {b}": count_or_hidden(n["only_b"]), "by neither": count_or_hidden(n["neither"]),
                         "queue overlap_%": pct_or_hidden(n["queue_both"], n["queue"]),
                         "truncated share, all reports_%": pct_or_hidden(n["long_reports"], n["reports"]),
                         f"truncated share, {a} queue_%": pct_or_hidden(n["long_in_a"], n["queue"]),
                         f"truncated share, {b} queue_%": pct_or_hidden(n["long_in_b"], n["queue"]),
                         f"truncated share, only-{a} positives_%": pct_or_hidden(n["long_only_a"], n["only_a"]),
                         f"truncated share, only-{b} positives_%": pct_or_hidden(n["long_only_b"], n["only_b"]),
                         "_counts": {k: int(v) for k, v in n.items()}})
    return rows


def describe_truncation(cohort, long_report: np.ndarray, labels) -> list:
    """Share of truncated reports and prevalence of each outcome in truncated and other reports."""
    rows = []
    for j, label in enumerate(labels):
        y = cohort.y[:, j] > 0
        rows.append({"outcome": label,
                     "truncated reports_%": pct_or_hidden(long_report.sum(), cohort.n),
                     "prevalence truncated_%": pct_or_hidden((y & long_report).sum(), long_report.sum()),
                     "prevalence not truncated_%": pct_or_hidden((y & ~long_report).sum(), (~long_report).sum()),
                     "truncated share of positives_%": pct_or_hidden((y & long_report).sum(), y.sum())})
    return rows


# ---------------------------------------------------------------- main

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    files = ["tools/encoder_diagnostics.py", "tools/bootstrap_components.py", "scripts/14_encoder_finetune.py"]
    return {"tool_version": TOOL_VERSION, "code_commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_committed_and_unchanged": all(git("ls-files", f) for f in files)
            and git("status", "--porcelain", "--", *files) == "",
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-fusion", action="store_true", help="only truncation and overlap")
    ap.add_argument("--enc-key", default=ENC_KEY,
                    help=f"settings key of the encoder run to use (default {ENC_KEY}, the original run)")
    ap.add_argument("--base-model", default=None,
                    help="base model of the encoder run (for example radbert): the truncation flag then uses its "
                         "tokenizer, as tools/fusion_stacking.py does; default: Bio_ClinicalBERT, as before")
    args = ap.parse_args()
    enc_run, enc_scores = encoder_names(args.enc_key)
    label = "ENC" if args.base_model is None else args.base_model

    from addenda.config import load_config
    import pandas as pd

    bc, ft = load_tools()
    processed = Path(load_config().processed)
    out_dir = processed / "diagnostics"
    cohort = ft.Cohort(processed, debug=False)
    print(f"encoder run: {enc_run}")
    for needed in [processed / "dev_checkpoints" / enc_run] + [processed / "scores" / enc_scores.format(k=k) for k in range(5)]:
        if not needed.exists():
            sys.exit(f"{needed.name} is missing: the encoder run {args.enc_key} is not complete on this machine.")
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")

    # scores (alignment checked by the readers of bootstrap_components)
    b3_dir = processed / "model_runs" / B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    enc = encoder_scores([processed / "scores" / enc_scores.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    gt_dir = processed / "model_runs" / GT_RUN
    bc.check_name_matches(gt_dir, cohort.fold_hash, cohort.order_hash)
    gt = bc.scores_from_npz(gt_dir, cohort, ft.OUTCOMES, ft.LABELS, "gbm")
    print("scores read: B3 and GBM+text (by position, order hash in the folder name), ENC (by note_id)")

    # truncation flag
    if args.base_model is not None:
        ft.apply_options(base_model=args.base_model)          # after the scores are read, as in fusion_stacking
        print(f"base model: {args.base_model} (tokenizer {ft.MODEL_NAME}, revision {ft.MODEL_REVISION[:12]})")
    lengths = token_lengths(processed, cohort, ft, out_dir)
    long_report = lengths > ft.MAX_LENGTH - 2
    everyone = np.ones(cohort.n, dtype=bool)

    # components: whole cohort, truncated, not truncated
    sets = {"all": everyone, "truncated": long_report, "not truncated": ~long_report}
    comps = {}
    for model, scores in (("B3", b3), ("ENC", enc)):
        for group, keep in sets.items():
            print(f"components: {model}, {group}")
            comps[(model, group)] = fold_components(ft, with_labels(cohort, keep), scores)
    print("components: GBM+text, all")
    comps[("GT", "all")] = fold_components(ft, cohort, gt)

    # check 1: B3 reproduces the committed results
    problems = bc.check_against_results(bc.pooled_rates(comps[("B3", "all")], ft.LABELS, ft.CAPACITIES),
                                        REPO_ROOT / "results" / "models" / "baselines_cv.json", "B3 TF-IDF LR")
    if problems:
        sys.exit("B3 differs from baselines_cv.json:\n  " + "\n  ".join(problems))
    print("check: B3 matches baselines_cv.json within 0.01 points")
    problems = bc.check_against_results(bc.pooled_rates(comps[("GT", "all")], ft.LABELS, ft.CAPACITIES),
                                        REPO_ROOT / "results" / "models" / "gbm_text_cv.json", "GBM+text")
    if problems:
        sys.exit("GBM+text differs from gbm_text_cv.json:\n  " + "\n  ".join(problems))
    print("check: GBM+text matches gbm_text_cv.json within 0.01 points")
    # check 2: ENC reproduces the run's own components exactly
    for fold in range(5):
        with np.load(processed / "dev_checkpoints" / enc_run / f"fold{fold}_components.npz", allow_pickle=False) as z:
            for key in bc.COMPONENT_KEYS:
                if not np.allclose(z[key], comps[("ENC", "all")][fold][key], rtol=0, atol=1e-9):
                    sys.exit(f"ENC fold {fold}: {key} differs from the run's components (alignment or scores wrong).")
    print("check: ENC reproduces the components of the encoder run exactly")
    # check 3: subgroups add up; check 4: everything lines up
    for model in ("B3", "ENC"):
        problems = additivity_problems([comps[(model, "truncated")], comps[(model, "not truncated")]],
                                       comps[(model, "all")])
        if problems:
            sys.exit(f"{model}: " + "; ".join(problems))
    problems = bc.line_up_problems({f"{m} {g}": c for (m, g), c in comps.items() if g == "all"})  # B3, ENC, GBM+text
    if problems:
        sys.exit("components do not line up: " + "; ".join(problems))
    print("check: subgroups add up to the whole cohort; components line up")

    result = {"truncation": describe_truncation(cohort, long_report, ft.LABELS)}

    # A. truncation: subgroup recall and difference of differences
    for group in ("truncated", "not truncated"):
        _, paired = bc.compare_rows({f"{label} ({group})": comps[("ENC", group)], f"B3 ({group})": comps[("B3", group)]})
        result[f"paired {label}-B3, {group}"] = paired
    result["difference_of_differences"] = did_rows(comps[("ENC", "truncated")], comps[("B3", "truncated")],
                                                   comps[("ENC", "not truncated")], comps[("B3", "not truncated")],
                                                   ft.LABELS, ft.CAPACITIES)
    # B. overlap
    result["overlap"] = overlap_rows(ft, cohort, b3, enc, long_report, names=("B3", label))
    # C. fusion
    if not args.skip_fusion:
        print("components: fusion B3+ENC (primary)")
        comps[("FUS", "all")] = fold_components(ft, cohort, {f: rank_fusion(b3[f], enc[f]) for f in range(5)})
        print("components: fusion GBM+text+ENC (secondary)")
        comps[("FUS2", "all")] = fold_components(ft, cohort, {f: rank_fusion(gt[f], enc[f]) for f in range(5)})
        recall, paired = bc.compare_rows({"Fusion B3+ENC": comps[("FUS", "all")], "B3": comps[("B3", "all")],
                                          "GBM+text": comps[("GT", "all")], "ENC": comps[("ENC", "all")]})
        result["fusion recall"] = recall
        result["paired fusion B3+ENC (primary; decision: vs B3, reference, 3 %)"] = paired
        _, paired2 = bc.compare_rows({"Fusion GBM+text+ENC": comps[("FUS2", "all")], "B3": comps[("B3", "all")],
                                      "GBM+text": comps[("GT", "all")], "Fusion B3+ENC": comps[("FUS", "all")]})
        result["paired fusion GBM+text+ENC (secondary)"] = paired2

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 40)
    for name, rows in result.items():
        print(f"\n== {name}")
        print(pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]).to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.enc_key == ENC_KEY else f"_enc{args.enc_key}"
    suffix += "" if args.base_model is None else f"_{args.base_model}"
    path = out_dir / f"encoder_diagnostics_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}{suffix}.json"
    public = {name: [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
              for name, rows in result.items()}
    payload = {"provenance": provenance(), "inputs": {"B3": B3_RUN, "GBM+text": GT_RUN, label: enc_run},
               "settings": {"base_model": args.base_model or "Bio_ClinicalBERT (default)", "seed": ft.SEED, "n_boot": ft.N_BOOT, "capacities": list(ft.CAPACITIES),
                            "truncated": f"more than {ft.MAX_LENGTH - 2} tokens (text_clean, {ft.MODEL_NAME}, "
                                         f"revision {ft.MODEL_REVISION[:12]}, no special tokens)",
                            "fusion": "0.5 x rank percentile + 0.5 x rank percentile within fold, untuned; "
                                      "primary B3+ENC (decision vs B3, reference, 3 %), secondary GBM+text+ENC",
                            "token cache": text_key(processed, cohort, ft),
                            "subgroup recall": "global fold queue; labels 0 outside the subgroup"},
               "results": public}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten (local, not committed): {path}")
    if not payload["provenance"]["code_committed_and_unchanged"]:
        print("Warning: the tools or scripts/14 are not committed or have local changes.")
    print("Nothing about individual reports was printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
