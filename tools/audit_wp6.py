#!/usr/bin/env python3
"""WP6: audit of the review queue's "false positives" (protocol section 6l). Train split only; aggregates only leave
the laptop.

Steps, in this order (each refuses to run out of order):
  pilot      10 reports outside the sample (5 top-queue, 5 control, mixed), for trying the draft guideline
             -> <processed>/audit_wp6/pilot_sheet.csv (local)
  draw       after the guideline is frozen AND committed: the sample (100 + 50, one report per patient, blind order,
             30 second readings) -> <processed>/audit_wp6/key.csv (local) and results/audit_wp6_seal.json (commit it
             before reading anything)
  sheets     the reading sheets: primary_sheet.csv (all items) and second_sheet.csv (the 30), local
  analyse    after reading: labels only (no text) -> results/audit_wp6_summary.json

The queue is the main B3 run (reference outcome, out-of-fold scores of the 5-fold CV) whose checkpoints are on this
laptop; its recall and precision at 3 % are recomputed and must match results/models/baselines_cv.json within 0.05
points (the laptop rerun of 2026-11-05 reproduces it within 0.04). Groups: T = top 3 % of the fold's queue without a
linked addendum; C = ranked below the top 20 % without a linked addendum.

Usage (repository root, project environment):
    python tools/audit_wp6.py pilot
    python tools/audit_wp6.py draw --guideline docs/audit_wp6_guideline_v1.0.md
    python tools/audit_wp6.py sheets
    python tools/audit_wp6.py analyse --primary <filled primary sheet.csv> [--second <filled second sheet.csv>]

Privacy: sheets hold report text and stay in the local processed folder; never commit them, never paste their text into
any AI tool. The seal and the summary hold hashes, sizes and aggregates only (counts of 1 to 9 hidden).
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
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda import audit_wp6 as W  # noqa: E402
from addenda.audit_readers import read_label_csv  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import metrics as M  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.cohort import prepare  # noqa: E402

TOOL_VERSION = "0.1.0"
SEAL = REPO_ROOT / "results" / "audit_wp6_seal.json"
SUMMARY = REPO_ROOT / "results" / "audit_wp6_summary.json"
REPRODUCTION_TOLERANCE = 0.05


class Refused(RuntimeError):
    pass


def folder(processed: Path) -> Path:
    out = processed / "audit_wp6"
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_baselines():
    spec = importlib.util.spec_from_file_location("baselines_wp6", Path(__file__).resolve().parents[1] / "scripts" / "11_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def queue_frame(processed: Path, repo: Path | None = None, log=print):
    """Train cohort with the B3 queue group of every report, the queue's precision at 3 % and its provenance."""
    repo = repo or REPO_ROOT
    df, _versions, fhash, ohash = prepare(processed, None, log)
    b3 = load_baselines().main_run_scores(processed, df, df["fold"].to_numpy(), fhash, ohash, False)
    score, y, folds = b3["has_addendum"], df["has_addendum"].to_numpy(), df["fold"].to_numpy()
    summary = M.summarise(M.fold_rows("B3 TF-IDF LR", "reference", y, score, folds, S.SEED))
    row = summary[summary["capacity_%"] == 3].iloc[0]
    published = [r for r in json.loads((repo / "results/models/baselines_cv.json").read_text())["summary"]
                 if r["model"] == "B3 TF-IDF LR" and r["outcome"] == "reference" and r["capacity_%"] == 3][0]
    for column in ("recall_%", "precision_%"):
        if abs(float(row[column]) - float(published[column])) > REPRODUCTION_TOLERANCE:
            raise Refused(f"the B3 queue on this laptop gives {column} {row[column]} at 3 %, the committed result "
                          f"{published[column]}: not the published queue")
    frame = df[["note_id", "subject_id", "main_exam_name"]].copy()
    frame["group"] = W.queue_groups(score, y, folds)
    info = {"queue": "B3 TF-IDF LR, reference outcome, out-of-fold scores of the 5-fold train CV (main run)",
            "queue_recall_at_3_%": float(row["recall_%"]), "queue_precision_at_3_%": float(row["precision_%"]),
            "fold_hash": fhash, "order_hash_prefix": ohash[:12],
            "pool_T": int((frame["group"] == "T").sum()), "pool_C": int((frame["group"] == "C").sum())}
    return frame, info


def texts_for(processed: Path, frame: pd.DataFrame, note_ids) -> pd.Series:
    wanted = set(map(str, note_ids))
    mask = frame["note_id"].astype(str).isin(wanted).to_numpy()
    reader = D.TextReader(D.files(processed)["clean"], frame["note_id"].astype(str), S.B3_TEXT_COLUMN, S.B3_BATCH)
    out = {}
    ids = frame["note_id"].astype(str).to_numpy()
    for pos, texts in reader.batches(mask):
        for p, t in zip(pos, texts):
            out[ids[p]] = t
    if set(out) != wanted:
        raise Refused("some sampled reports have no text row")
    return pd.Series(out)


def write_sheet(path: Path, sheet: pd.DataFrame) -> None:
    if path.exists():
        raise Refused(f"{path.name} exists already; it is never overwritten (your answers could be in it)")
    sheet.to_csv(path, index=False, encoding="utf-8-sig")


def guideline_committed(path: Path) -> None:
    rel = path.resolve().relative_to(REPO_ROOT)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(rel)], cwd=REPO_ROOT, capture_output=True).returncode == 0
    changed = subprocess.run(["git", "status", "--porcelain", "--", str(rel)], cwd=REPO_ROOT, capture_output=True,
                             text=True).stdout.strip()
    if not tracked or changed:
        raise Refused(f"{rel} must be committed and unchanged before the draw (it is the frozen guideline)")


def cmd_pilot(processed: Path, log=print) -> dict:
    frame, info = queue_frame(processed, log=log)
    pilot, _ = W.draw(frame)
    out = folder(processed)
    text = texts_for(processed, frame, pilot["note_id"])
    exam = frame.set_index(frame["note_id"].astype(str))["main_exam_name"]
    pilot = pilot.assign(note_id=pilot["note_id"].astype(str))
    write_sheet(out / "pilot_sheet.csv", W.reading_sheet(pilot, exam, text))
    pilot.to_csv(out / "pilot_key.csv", index=False)
    log(f"pilot sheet written: {len(pilot)} reports, mixed and blind (local folder audit_wp6)")
    log(f"queue: recall {info['queue_recall_at_3_%']} % and precision {info['queue_precision_at_3_%']} % at 3 %; "
        f"pool T {info['pool_T']:,}, pool C {info['pool_C']:,}")
    return info


def cmd_draw(processed: Path, guideline: Path, overwrite: bool = False, prov: dict | None = None, log=print) -> dict:
    guideline_committed(guideline)
    if SEAL.exists() and not overwrite:
        raise Refused(f"{SEAL.name} exists already: the sample is drawn once")
    prov = prov or R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/audit_wp6.py", TOOL_VERSION)
    R.assert_full_run_allowed(prov)
    frame, info = queue_frame(processed, log=log)
    _, sample = W.draw(frame)
    g_hash = W.text_sha256(guideline.read_text(encoding="utf-8"))
    seal = W.seal(sample.assign(note_id=sample["note_id"].astype(str)), g_hash, info["queue"])
    sample.to_csv(folder(processed) / "key.csv", index=False)
    content = {"audit_wp6_version": W.WP6_VERSION, "tool_version": TOOL_VERSION, "seed": W.WP6_SEED,
               "guideline": guideline.name, "guideline_sha256": g_hash, "sample_sha256": seal,
               "items_per_group": {g: int((sample["group"] == g).sum()) for g in W.GROUPS},
               "second_readings": int(sample["second"].sum()), "groups": {
                   "T": f"top {W.TOP_SHARE:.0%} of the fold's queue, no linked addendum",
                   "C": f"ranked below the top {W.CONTROL_FROM:.0%} of the fold's queue, no linked addendum"},
               **info, "provenance": prov,
               "note": "Sample and guideline fixed before any item was read. Ids and report text stay local."}
    SEAL.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    log(f"sample drawn and sealed: {content['items_per_group']}, {content['second_readings']} second readings; "
        f"commit {SEAL.relative_to(REPO_ROOT)} before reading")
    return content


def check_seal(processed: Path) -> tuple[pd.DataFrame, dict]:
    if not SEAL.exists():
        raise Refused("no seal: run the draw first")
    sealed = json.loads(SEAL.read_text(encoding="utf-8"))
    key = pd.read_csv(folder(processed) / "key.csv", dtype={"note_id": str})
    if W.seal(key, sealed["guideline_sha256"], sealed["queue"], sealed["seed"]) != sealed["sample_sha256"]:
        raise Refused("key.csv does not reproduce the committed seal")
    return key, sealed


def cmd_sheets(processed: Path, log=print) -> None:
    key, _ = check_seal(processed)
    frame, _ = queue_frame(processed, log=log)
    text = texts_for(processed, frame, key["note_id"])
    exam = frame.set_index(frame["note_id"].astype(str))["main_exam_name"]
    out = folder(processed)
    write_sheet(out / "primary_sheet.csv", W.reading_sheet(key, exam, text))
    write_sheet(out / "second_sheet.csv", W.reading_sheet(key[key["second"]], exam, text))
    log(f"sheets written in the local folder audit_wp6: primary ({len(key)} items), second ({int(key['second'].sum())} items)")


def cmd_analyse(processed: Path, primary_csv: Path, second_csv: Path | None, overwrite: bool = False,
                prov: dict | None = None, log=print) -> dict:
    key, sealed = check_seal(processed)
    wanted = ["item_no", "label", "type"]
    primary = W.normalise_labels(read_label_csv(primary_csv, wanted), key["item_no"])
    second = None
    if second_csv is not None:
        second = W.normalise_labels(read_label_csv(second_csv, wanted), key.loc[key["second"], "item_no"])
    result = W.analyse(key, primary, second, sealed["queue_precision_at_3_%"])
    if SUMMARY.exists() and not overwrite:
        raise Refused(f"{SUMMARY.name} exists already; use --overwrite after checking it")
    prov = prov or R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/audit_wp6.py", TOOL_VERSION)
    content = {"audit_wp6_version": W.WP6_VERSION, "sample_sha256": sealed["sample_sha256"],
               "guideline_sha256": sealed["guideline_sha256"], "provenance": prov, **result,
               "wording": "reviewer-judged need for supplementation, not an error rate"}
    SUMMARY.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(result, indent=2))
    return content


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("pilot")
    d = sub.add_parser("draw")
    d.add_argument("--guideline", required=True)
    d.add_argument("--overwrite", action="store_true")
    sub.add_parser("sheets")
    a = sub.add_parser("analyse")
    a.add_argument("--primary", required=True)
    a.add_argument("--second", default=None)
    a.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    from addenda.config import load_config

    processed = Path(load_config().processed)
    try:
        if args.step == "pilot":
            cmd_pilot(processed)
        elif args.step == "draw":
            cmd_draw(processed, Path(args.guideline), args.overwrite)
        elif args.step == "sheets":
            cmd_sheets(processed)
        else:
            cmd_analyse(processed, Path(args.primary), Path(args.second) if args.second else None, args.overwrite)
    except (Refused, ValueError, D.CheckFailed, R.RefusedToWrite, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
