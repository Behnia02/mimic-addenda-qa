#!/usr/bin/env python3
"""Final fit of the fine-tuned encoder: one model trained on the whole train split, then scores for the validation split.

scripts/14_encoder_finetune.py is not changed. This script imports it and reuses its training code
(`train_fold`, `Env`, `stream_tokens`) exactly as the cross-validation uses them:

  - training: `train_fold` is called with fold number 5, which no report has, so no report is held out and the
    training sample is drawn from the whole train cohort: all reference positives + 10 % of the negatives
    (default_rng(SEED + 5)), the same weights, `--pos-repeat`, optimiser, schedule and checkpoints as in the CV.
    The progress lines therefore say "fold 5"; that is the final fit.
  - scoring: every report of the validation split (addendum-only reports excluded, as in the train cohort), head+tail
    input, three logits per report.

The labels of the validation split are never read: this script only reads note_id, subject_id, the split and the text.
Recall on validation is computed later, by the selection step fixed in the validation protocol.

The test split is refused. It is scored once, by the locked pipeline, after the validation selection (protocol
section 2); that step gets its own entry before it is enabled here.

Outputs (local only, never committed):
    <processed>/dev_checkpoints/encfinal_<order hash>_<key>_<full|debug>/
        fold5_model.pt          the final weights (kept: the test run needs them)
        final_meta.json         provenance, settings, training summary
    <processed>/scores/encoder_final_<order hash>_<key>_<full|debug>_validation.parquet
        note_id, split, score_reference, score_c1, score_c3

A real run stops unless this script and scripts/14 are committed and unchanged. Resumable: rerun the same command.

Usage (repository root, encoder environment, GPU free):
    python scripts/16_encoder_final.py --pos-repeat 2 --debug-frac 0.01     # pilot, about 15 min, files get _debug
    python scripts/16_encoder_final.py --pos-repeat 2                       # final fit (several hours) and scoring
    python scripts/16_encoder_final.py --pos-repeat 2 --base-model radbert --micro-batch 8   # protocol 6w
Without --base-model the settings, and so the run folder and score file, are those of the ENC final fit (v0.1.0).

--pos-repeat has no default: it must be the value of the adopted encoder (protocol 6i-c / 6s).

Privacy: no report text, note_id or subject_id is printed. Output: checks, progress, timings, rounded row counts.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

SCRIPT_VERSION = "0.2.0"
FINAL_FOLD = 5                       # a fold number no report has: nothing is held out
SPLITS = ("validation",)             # the test split is enabled only by its own protocol entry
FILES = ["scripts/16_encoder_final.py", "scripts/14_encoder_finetune.py"]


def load_ft():
    """scripts/14_encoder_finetune.py as a module (unchanged; torch is imported only inside its functions)."""
    spec = importlib.util.spec_from_file_location("encoder_finetune", REPO_ROOT / "scripts" / "14_encoder_finetune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pos-repeat", type=int, required=True, choices=[1, 2, 3],
                    help="the value of the adopted encoder (protocol 6i-c / 6s); no default on purpose")
    ap.add_argument("--split", default="validation", choices=["validation", "test"],
                    help="split to score; test is refused until its protocol entry exists")
    ap.add_argument("--debug-frac", type=float, default=None,
                    help="pilot: random fraction of the training sample and of the scored split (outputs get _debug)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--micro-batch", type=int, default=4, choices=[4, 8, 16],
                    help="as scripts/14; use the value of the adopted CV run")
    ap.add_argument("--base-model", default="bioclinicalbert",
                    help="pretrained encoder as in scripts/14 (protocol 6w); the default is ENC and keeps its run key")
    ap.add_argument("--allow-other-versions", action="store_true")
    args = ap.parse_args(argv)
    if args.debug_frac is not None and not 0 < args.debug_frac < 1:
        ap.error("--debug-frac must be between 0 and 1")
    return args


def configure(ft, pos_repeat: int, micro_batch: int, base_model: str = "bioclinicalbert") -> dict:
    """Set the module settings of scripts/14 with its own apply_options (as its main() does), plus the mark of the
    final fit. With the default base model the settings equal those of v0.1.0, so the ENC final fit keeps its key."""
    if base_model not in ft.BASE_MODELS:
        sys.exit(f"--base-model {base_model!r}: expected one of {sorted(ft.BASE_MODELS)}")
    ft.apply_options(micro_batch=micro_batch, pos_repeat=pos_repeat, keep_weights=False, base_model=base_model)
    ft.SETTINGS["final_fit"] = "whole train split, no held-out fold"
    return ft.SETTINGS


def split_cohort(processed: Path, split: str, ft) -> SimpleNamespace:
    """Reports of one split in dataset order, addendum-only reports excluded (as the train cohort). No label is read."""
    ds = ft.read(processed / "dataset.parquet", ["note_id", "subject_id"])
    manifest = ft.read(processed / "subject_split.parquet", ["subject_id", "split"])
    clean = ft.read(processed / "text_clean.parquet", ["note_id", "addendum_only_report", "rules_version", "cleaning_rule"])
    for name, frame in (("dataset", ds), ("clean", clean)):
        if not frame["note_id"].is_unique or len(frame) != len(ds):
            sys.exit(f"{name}: duplicate note_id or a different number of reports than the dataset")
    if set(clean["rules_version"].astype(str)) != {ft.RULES_VERSION} or set(clean["cleaning_rule"].astype(str)) != {"R1"}:
        sys.exit(f"text_clean.parquet is not {ft.RULES_VERSION} / R1. Run tools/check_local_data.py.")
    ds["subject_id"] = ds["subject_id"].astype(str)
    manifest["subject_id"] = manifest["subject_id"].astype(str)
    df = ds.merge(manifest, on="subject_id", how="left", validate="many_to_one")
    if df["split"].isna().any():
        sys.exit("Some reports have no split.")
    df = df[df["split"] == split].drop(columns="split")
    if df.empty:
        sys.exit(f"No report in the split {split!r}.")
    df = df.merge(clean.loc[clean["note_id"].isin(set(df["note_id"])), ["note_id", "addendum_only_report"]],
                  on="note_id", how="left", validate="one_to_one")
    if df["addendum_only_report"].isna().any():
        sys.exit("Some reports of the split have no row in text_clean.parquet.")
    df = df[df["addendum_only_report"] == 0].reset_index(drop=True)
    note_id = df["note_id"].astype(str).to_numpy()
    return SimpleNamespace(n=len(df), note_id=note_id, position=pd.Series(np.arange(len(df)), index=note_id),
                           n_subjects=int(df["subject_id"].nunique()), order_hash=ft.sha("\n".join(note_id)))


def score_split(ft, env, processed: Path, run_dir: Path, cohort, split: str, debug_frac) -> tuple[np.ndarray, np.ndarray]:
    """Three logits for every report of the split (a seeded sample in a debug run), with the final weights.
    Same input, batching and checkpoints as `score_fold` of scripts/14."""
    torch = env.torch
    rows = np.arange(cohort.n)
    if debug_frac:
        rows = np.sort(np.random.default_rng(ft.SEED + 600 + FINAL_FOLD).choice(
            rows, size=min(cohort.n, max(ft.SCORE_BATCH, round(debug_frac * cohort.n))), replace=False))
    wanted = np.zeros(cohort.n, dtype=bool)
    wanted[rows] = True
    partial, progress = run_dir / f"{split}_scores_partial.npy", run_dir / f"{split}_scores_progress.json"
    scores = np.full((cohort.n, len(ft.OUTCOMES)), np.nan, dtype=np.float32)
    next_batch = 0
    if partial.is_file() and progress.is_file():
        saved = np.load(partial)
        if saved.shape == scores.shape:
            scores, next_batch = saved, json.loads(progress.read_text())["next_batch"]
            print(f"{split}: resuming scoring at text batch {next_batch}")
    model = env.new_model(ft.SEED + FINAL_FOLD)
    model.load_state_dict(torch.load(run_dir / f"fold{FINAL_FOLD}_model.pt", map_location="cpu", weights_only=True))
    model.eval()
    print(f"{split}: scoring {ft.about(len(rows))} reports")
    t0 = time.time()
    with torch.inference_mode():
        for bi, pos, ids in ft.stream_tokens(processed, cohort, wanted, env.tok, skip_before=next_batch):
            if len(pos):
                order = np.argsort(np.array([len(a) for a in ids]), kind="stable")
                for s in range(0, len(order), ft.SCORE_BATCH):
                    sel = order[s:s + ft.SCORE_BATCH]
                    scores[pos[sel]] = model(*env.batch([ids[i] for i in sel])).logits.float().cpu().numpy()
            if (bi + 1) % ft.SCORE_SAVE_EVERY == 0:
                np.save(partial, scores)
                progress.write_text(json.dumps({"next_batch": bi + 1}))
    env.sync()
    out = scores[rows]
    if np.isnan(out).any():
        sys.exit(f"Some reports of the {split} split were not scored (no text row?).")
    if not np.isfinite(out).all():
        sys.exit("Non-finite scores.")
    print(f"{split}: scored in {(time.time() - t0) / 60:.1f} min")
    del model
    env.empty_cache()
    return rows, out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    return {"script_version": SCRIPT_VERSION, "code_commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "scripts_committed_and_unchanged": all(git("ls-files", f) for f in FILES)
            and git("status", "--porcelain", "--", *FILES) == ""}


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.split not in SPLITS:
        sys.exit("The test split is not scored by this version: it is scored once, by the locked pipeline, after "
                 "the validation selection (protocol section 2). That step needs its own protocol entry first.")
    debug = args.debug_frac is not None
    prov = provenance()
    if not debug and not prov["scripts_committed_and_unchanged"]:
        sys.exit("Stopped: commit scripts/16_encoder_final.py and scripts/14_encoder_finetune.py before the final fit.")

    from addenda.config import load_config

    ft = load_ft()
    settings = {**configure(ft, args.pos_repeat, args.micro_batch, args.base_model), "debug_frac": args.debug_frac}
    processed = Path(load_config().processed)
    cohort = ft.Cohort(processed, debug)                       # train cohort, with the hash checks of the CV
    print(f"train cohort OK: {cohort.n:,} reports, order hash {cohort.order_hash[:12]}")
    env = ft.Env(args.device, args.allow_other_versions)
    key = ft.sha(json.dumps(settings, sort_keys=True))[:12]
    tag = f"{cohort.order_hash[:12]}_{key}_{'debug' if debug else 'full'}"
    run_dir = processed / "dev_checkpoints" / f"encfinal_{tag}"
    out_file = processed / "scores" / f"encoder_final_{tag}_{args.split}.parquet"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"run folder: {run_dir.name} | base model {ft.BASE_MODEL} | pos-repeat {ft.POS_REPEAT} | device {env.device.type} | "
          f"micro-batch {ft.MICRO_BATCH} x accumulation {ft.ACCUMULATION}")
    if out_file.is_file():
        print(f"{out_file.name} exists already: nothing to do.")
        return 0

    info_path = run_dir / "final_train_info.json"
    if not (run_dir / f"fold{FINAL_FOLD}_model.pt").is_file():
        print(f"final fit on the whole train split (shown as fold {FINAL_FOLD} in the progress lines)")
        info_path.write_text(json.dumps(ft.train_fold(FINAL_FOLD, cohort, env, processed, run_dir, args.debug_frac)))
    else:
        print("final weights found: training skipped")
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    train_hash = cohort.order_hash
    del cohort

    target = split_cohort(processed, args.split, ft)
    print(f"{args.split} split: {ft.about(target.n)} reports (labels not read)")
    rows, scores = score_split(ft, env, processed, run_dir, target, args.split, args.debug_frac)
    table = pd.DataFrame({"note_id": target.note_id[rows], "split": args.split,
                          **{f"score_{label}": scores[:, j] for j, label in enumerate(ft.LABELS)}})
    table.to_parquet(out_file, index=False)
    meta = {**prov, "settings": settings, **env.versions, "device": env.device.type, "train_order_hash": train_hash,
            f"{args.split}_order_hash": target.order_hash, f"{args.split}_reports_scored": int(len(rows)), **info,
            "scores_file": out_file.name, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "local_only": "never commit; weights and scores stay on this machine"}
    (run_dir / "final_meta.json").write_text(json.dumps(meta, indent=2))
    for name in (f"{args.split}_scores_partial.npy", f"{args.split}_scores_progress.json"):
        (run_dir / name).unlink(missing_ok=True)
    print(f"written (local, not committed): {out_file.name}; final weights kept in {run_dir.name}")
    print("Nothing about individual reports was printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
