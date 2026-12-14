#!/usr/bin/env python3
"""Windowed scoring of the fine-tuned encoder with saved fold weights (protocol 6i-b). No training.

Reports longer than 510 tokens are cut into windows of 510 tokens (k = ceil((n - 510) / 255) + 1 windows, evenly
spaced from token 0 to a last window ending at the last token; starts at most 255 tokens apart), each scored as [CLS] + window + [SEP] by the fold model that never saw the report; per
outcome the report score is the mean of its two highest window logits. Every other report keeps its stored
head+tail score of the same run (identical by construction; checked).

Before scoring a fold, the loaded weights must reproduce the stored head+tail scores of 64 seeded held-out reports
(32 truncated, 32 not) within 1e-3; otherwise the run stops.

Usage (repository root, encoder environment, on the machine with the weights):
    python tools/encoder_windows.py --debug     # debug weights, about 200 truncated reports of fold 0: checks the
                                                # code end to end and estimates the run time; writes nothing
    python tools/encoder_windows.py             # all five folds of the retrained run; resumable (a finished fold
                                                # is skipped)
Outputs (local only, never committed):
    <processed>/scores/encoder_windows_<run tag>_fold<k>.parquet    primary rule (top-2 mean): note_id, fold, scores
    <processed>/scores/encoder_windows_max_<run tag>_fold<k>.parquet and encoder_windows_meanall_..._fold<k>.parquet
        sensitivity analyses (maximum, mean of all windows; protocol 6i-b amendment); never used for the decision
    <processed>/components/encoder_windows_<run tag>/fold<k>_components.npz and export_meta.json (for compare)

Privacy: no text, note_id or subject_id is printed; counts are rounded.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

TOOL_VERSION = "0.2.0"
RUN_TAG = "7b4d7ed69a97_133ff4e0639e_aafecb1a8f3c_full"
DEBUG_TAG = "7b4d7ed69a97_133ff4e0639e_0700fc495450_debug"
WINDOW = 510
STRIDE = 255
CHECK_N = 64
CHECK_TOL = 1e-3
DEBUG_N = 200
SCORE_BATCH = 32
AGGREGATION = "mean of the two highest window logits, per outcome"
PROTOCOL = "docs/modelling_protocol.md"
DECISION_LOG = "docs/decision_records/decision_log.md"


def load_diag():
    spec = importlib.util.spec_from_file_location("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    return diag


# ---------------------------------------------------------------- windows and aggregation (tested on synthetic data)

def window_starts(n_tokens: int, window: int = WINDOW, stride: int = STRIDE) -> list:
    """k = ceil((n - window) / stride) + 1 windows for a report longer than ``window``, spread evenly from token 0 to a
    last window that ends at the last token (starts rounded). Consecutive starts are at most ``stride`` apart (at
    least 50 % overlap) and more than stride / 2 apart, so no two windows are near copies, except for reports only a
    few tokens longer than the window, which need two windows that overlap almost completely."""
    if n_tokens <= window:
        return [0]
    span = n_tokens - window
    k = -(-span // stride) + 1
    return [int(round(i * span / (k - 1))) for i in range(k)]


def make_windows(ids: list, cls: int, sep: int, window: int = WINDOW, stride: int = STRIDE) -> list:
    return [np.asarray([cls] + list(ids[s:s + window]) + [sep], dtype=np.int32)
            for s in window_starts(len(ids), window, stride)]


def top2_mean(logits: np.ndarray) -> np.ndarray:
    """Per column, the mean of the two highest values (the single value if there is one row)."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape[0] == 1:
        return logits[0]
    top = np.sort(logits, axis=0)[-2:]
    return top.mean(axis=0)


def window_max(logits: np.ndarray) -> np.ndarray:
    return np.asarray(logits, dtype=np.float64).max(axis=0)


def window_mean(logits: np.ndarray) -> np.ndarray:
    return np.asarray(logits, dtype=np.float64).mean(axis=0)


# primary rule first; the other two are sensitivity analyses (protocol 6i-b amendment), never used for the decision
AGGREGATIONS = {"top2": top2_mean, "max": window_max, "meanall": window_mean}


def score_windowed(token_lists: list, score_fn, cls: int, sep: int, batch: int = SCORE_BATCH) -> tuple:
    """Aggregated scores {aggregation: (n_reports, n_outcomes)} and the number of windows.
    ``score_fn(list of int arrays)`` returns logits (len, n_outcomes)."""
    windows, owner = [], []
    for i, ids in enumerate(token_lists):
        ws = make_windows(ids, cls, sep)
        windows.extend(ws)
        owner.extend([i] * len(ws))
    owner = np.asarray(owner, dtype=np.int64)
    logits = None
    for s in range(0, len(windows), batch):
        out = np.asarray(score_fn(windows[s:s + batch]), dtype=np.float64)
        if logits is None:
            logits = np.empty((len(windows), out.shape[1]))
        logits[s:s + batch] = out
    return {name: aggregate(logits, owner, len(token_lists), fn) for name, fn in AGGREGATIONS.items()}, len(windows)


def aggregate(logits: np.ndarray, owner: np.ndarray, n_reports: int, fn=top2_mean) -> np.ndarray:
    """``fn`` (default top2_mean) of the window logits of each report (owner = report index of each window)."""
    order = np.argsort(owner, kind="stable")
    owner_sorted, logits_sorted = owner[order], logits[order]
    bounds = np.searchsorted(owner_sorted, np.arange(n_reports + 1))
    out = np.empty((n_reports, logits.shape[1]))
    for i in range(n_reports):
        out[i] = fn(logits_sorted[bounds[i]:bounds[i + 1]])
    return out


def merge(stored: np.ndarray, rescored_rows: np.ndarray, rescored: np.ndarray) -> np.ndarray:
    """Stored head+tail scores with the rescored rows replaced; all other rows are the stored values exactly."""
    out = np.array(stored, dtype=np.float64, copy=True)
    out[rescored_rows] = rescored
    keep = np.ones(len(out), dtype=bool)
    keep[rescored_rows] = False
    if not np.array_equal(out[keep], np.asarray(stored, dtype=np.float64)[keep]):
        raise AssertionError("rows that are not rescored changed")
    return out


def check_rows(long_rows: np.ndarray, short_rows: np.ndarray, seed: int, n: int = CHECK_N) -> np.ndarray:
    """Seeded sample for the weight check: n/2 truncated and n/2 other rows (fewer if a group is small)."""
    rng = np.random.default_rng(seed)
    half = n // 2
    a = rng.choice(long_rows, size=min(half, len(long_rows)), replace=False) if len(long_rows) else np.empty(0, int)
    b = rng.choice(short_rows, size=min(half, len(short_rows)), replace=False) if len(short_rows) else np.empty(0, int)
    return np.sort(np.concatenate([a, b]).astype(np.int64))


# ---------------------------------------------------------------- data on the machine

def raw_tokens(processed: Path, cohort, wanted: np.ndarray, tok, ft) -> dict:
    """Token ids without special tokens for the wanted cohort rows, {cohort position: list}."""
    import pyarrow.parquet as pq

    out = {}
    pf = pq.ParquetFile(processed / "text_clean.parquet")
    for batch in pf.iter_batches(batch_size=ft.TEXT_BATCH, columns=["note_id", "text_clean"]):
        part = batch.to_pandas()
        pos = part["note_id"].astype(str).map(cohort.position)
        keep = pos.notna().to_numpy()
        p = pos[keep].to_numpy(dtype=np.int64)
        inside = wanted[p]
        if not inside.any():
            continue
        texts = part.loc[keep, "text_clean"].fillna("").to_numpy(dtype=object)[inside].tolist()
        for q, ids in zip(p[inside], tok(texts, add_special_tokens=False, truncation=False)["input_ids"]):
            out[int(q)] = ids
    if len(out) != int(wanted.sum()):
        sys.exit("Some wanted reports have no text row.")
    return out


def stored_scores(path: Path, cohort, labels: tuple, rows: np.ndarray, complete: bool) -> tuple:
    """Stored head+tail scores of the run for cohort rows; with complete=False only the rows present in the file."""
    import pandas as pd

    frame = pd.read_parquet(path)
    frame["note_id"] = frame["note_id"].astype(str)
    pos = frame["note_id"].map(cohort.position)
    if pos.isna().any():
        sys.exit(f"{path.name}: reports outside the train cohort.")
    table = np.full((cohort.n, len(labels)), np.nan)
    table[pos.to_numpy(dtype=np.int64)] = frame[[f"score_{l}" for l in labels]].to_numpy(dtype=np.float64)
    present = ~np.isnan(table[rows, 0])
    if complete and not present.all():
        sys.exit(f"{path.name}: some reports of the fold have no stored score.")
    return rows[present], table[rows[present]]


def provenance() -> dict:
    import subprocess
    from datetime import datetime, timezone

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    files = ["tools/encoder_windows.py", "tools/windows_pilot_analysis.py", "tools/encoder_diagnostics.py",
             "tools/bootstrap_components.py",
             "scripts/14_encoder_finetune.py", PROTOCOL, DECISION_LOG]
    return {"tool_version": TOOL_VERSION, "code_commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_committed_and_unchanged": all(git("ls-files", f) for f in files)
            and git("status", "--porcelain", "--", *files) == "",
            "protocol_6i_b_committed": "## 6i-b." in git("show", f"HEAD:{PROTOCOL}"),
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def make_score_fn(env, model):
    torch = env.torch

    def fn(arrays):
        with torch.inference_mode():
            input_ids, mask = env.batch(arrays)
            return model(input_ids=input_ids, attention_mask=mask).logits.float().cpu().numpy()
    return fn


def run_fold(fold, ft, diag, env, cohort, processed, run_dir, scores_file, long_report, debug: bool) -> dict:
    torch = env.torch
    test_pos = np.flatnonzero(cohort.fold == fold)
    rows, stored = stored_scores(scores_file, cohort, ft.LABELS, test_pos, complete=not debug)
    is_long = long_report[rows]
    long_rows = rows[is_long]
    if debug:
        long_rows = np.sort(np.random.default_rng(ft.SEED + 700).choice(
            long_rows, size=min(DEBUG_N, len(long_rows)), replace=False))
    checks = check_rows(rows[is_long], rows[~is_long], ft.SEED + 800 + fold)
    wanted = np.zeros(cohort.n, dtype=bool)
    wanted[long_rows] = True
    wanted[checks] = True
    t0 = time.time()
    tokens = raw_tokens(processed, cohort, wanted, env.tok, ft)
    print(f"fold {fold}: tokenised in {(time.time() - t0) / 60:.1f} min")

    model = env.new_model(ft.SEED + fold)
    model.load_state_dict(torch.load(run_dir / f"fold{fold}_model.pt", map_location="cpu", weights_only=True))
    model.eval()
    score_fn = make_score_fn(env, model)

    # check: the weights reproduce the stored head+tail scores
    cls, sep = env.tok.cls_token_id, env.tok.sep_token_id
    ht = [np.asarray([cls] + ft.truncate_head_tail(tokens[int(r)]) + [sep], dtype=np.int32) for r in checks]
    recomputed = np.vstack([score_fn(ht[s:s + SCORE_BATCH]) for s in range(0, len(ht), SCORE_BATCH)])
    stored_check = stored[np.searchsorted(rows, checks)]
    diff = float(np.max(np.abs(recomputed - stored_check)))
    if diff > CHECK_TOL:
        sys.exit(f"fold {fold}: the weights do not reproduce the stored scores (max difference {diff:.2e}).")
    print(f"fold {fold}: weight check passed on {len(checks)} reports (max difference {diff:.1e})")

    # windowed scores of the truncated reports (every window has 512 ids, so batches need no padding)
    t0 = time.time()
    rescored, n_windows = score_windowed([tokens[int(r)] for r in long_rows], score_fn, cls, sep)
    env.sync()
    minutes = (time.time() - t0) / 60
    print(f"fold {fold}: about {int(round(len(long_rows), -2)):,} truncated reports, about "
          f"{int(round(n_windows, -2)):,} windows scored in {minutes:.1f} min")
    del model
    env.empty_cache()
    if debug:
        return {"windows": n_windows, "minutes": minutes}
    at = np.searchsorted(rows, long_rows)
    merged = {name: merge(stored, at, sc) for name, sc in rescored.items()}
    return {"rows": rows, "scores": merged, "windows": n_windows, "minutes": minutes}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--debug", action="store_true", help="debug weights, about 200 truncated reports of fold 0; writes nothing")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--allow-other-versions", action="store_true")
    args = ap.parse_args()

    from addenda.config import load_config
    import pandas as pd

    diag = load_diag()
    bc, ft = diag.load_tools()
    processed = Path(load_config().processed)
    cohort = ft.Cohort(processed, debug=False)
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")
    tag = DEBUG_TAG if args.debug else RUN_TAG
    run_dir = processed / "dev_checkpoints" / f"encft_{tag}"
    folds = [0] if args.debug else args.folds
    for fold in folds:
        if not (run_dir / f"fold{fold}_model.pt").is_file():
            sys.exit(f"{run_dir.name}: fold{fold}_model.pt is missing.")
    lengths = diag.token_lengths(processed, cohort, ft, processed / "diagnostics")
    long_report = lengths > ft.MAX_LENGTH - 2
    n_windows_all = sum(len(window_starts(int(n))) for n in lengths[long_report])
    print(f"truncated train reports: {long_report.mean() * 100:.1f} %; windows needed in all folds: about "
          f"{int(round(n_windows_all, -3)):,}")
    prov = provenance()
    if not args.debug and not (prov["code_committed_and_unchanged"] and prov["protocol_6i_b_committed"]):
        sys.exit("Stopped: commit the tools, scripts/14, the protocol (with section 6i-b) and the decision log before "
                 "the real run (protocol 6i-b: rules recorded before any windowed score).")
    env = ft.Env(args.device, args.allow_other_versions)
    scores_dir = processed / "scores"

    if args.debug:
        info = run_fold(0, ft, diag, env, cohort, processed, run_dir,
                        scores_dir / f"encoder_finetuned_{tag}_fold0.parquet", long_report, debug=True)
        per_window = info["minutes"] / max(info["windows"], 1)
        print(f"debug: {info['windows']:,} windows in {info['minutes']:.1f} min; estimated full run "
              f"{per_window * n_windows_all / 60:.1f} h of window scoring (plus tokenising and checks)")
        print("debug run: nothing written. Nothing about individual reports was printed.")
        return 0

    out_files = {k: scores_dir / f"encoder_windows_{tag}_fold{k}.parquet" for k in range(5)}       # primary (top2)
    sens_files = {name: {k: scores_dir / f"encoder_windows_{name}_{tag}_fold{k}.parquet" for k in range(5)}
                  for name in AGGREGATIONS if name != "top2"}                                        # sensitivity
    for fold in folds:
        if out_files[fold].is_file() and all(f[fold].is_file() for f in sens_files.values()):
            print(f"fold {fold}: already scored, skipped")
            continue
        info = run_fold(fold, ft, diag, env, cohort, processed, run_dir,
                        scores_dir / f"encoder_finetuned_{tag}_fold{fold}.parquet", long_report, debug=False)
        targets = {**{name: f[fold] for name, f in sens_files.items()}, "top2": out_files[fold]}
        for name, target in targets.items():                   # primary written last, so a fold counts only when all exist
            table = pd.DataFrame({"note_id": cohort.note_id[info["rows"]], "fold": np.int8(fold),
                                  **{f"score_{l}": info["scores"][name][:, j].astype(np.float32)
                                     for j, l in enumerate(ft.LABELS)}})
            tmp = target.with_suffix(".parquet.tmp")
            table.to_parquet(tmp, index=False)
            tmp.replace(target)
        print(f"fold {fold}: written {out_files[fold].name} and the two sensitivity files")

    if all(f.is_file() for f in out_files.values()):
        win = diag.encoder_scores([out_files[k] for k in range(5)], cohort, bc, ft.LABELS)
        meta = {"model": "Encoder windows (top-2 mean)", "source": "tools/encoder_windows.py", "input": tag,
                "window": WINDOW, "stride": STRIDE, "aggregation": AGGREGATION, **provenance(), "fold_hash": cohort.fold_hash, "order_hash": cohort.order_hash,
                "subject_hash": cohort.subject_hash, "seed": int(ft.SEED), "n_boot": int(ft.N_BOOT)}
        out_dir = processed / "components" / f"encoder_windows_{tag}"
        bc.export_components(cohort, win, ft, out_dir, meta)
        print(f"components folder: {out_dir}")
    print("Nothing about individual reports was printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
