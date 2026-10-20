#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import audit_draw_sample as draw  # noqa: E402
import audit_frame_counts as counts  # noqa: E402

from addenda.audit_analysis import (  # noqa: E402
    AUDIT_ANALYSIS_VERSION, BOOTSTRAP_REPS, KAPPA_CLEARLY_POOR, analyse, design_table, final_labels, normalise_sheet,
)
from addenda.audit_frame import AUDIT_FRAME_VERSION, AUDIT_SEED, assign_strata, seal  # noqa: E402
from addenda.config import load_config  # noqa: E402
from addenda.small_cells import suppress  # noqa: E402

REPO_ROOT = counts.REPO_ROOT
CONSENSUS_NAME = "audit_consensus.csv"
LOCAL_RESULT_NAME = "audit_stage1_results_local.json"
REPO_SUMMARY_NAME = "audit_stage1_summary.json"
SHEET_COLUMNS = ["item_no", "label", "also_A", "comment", "pending"]   # comment / pending: only to find the "pending" items


def read_sheet(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=lambda column: column in SHEET_COLUMNS, dtype=str, encoding="utf-8-sig",
                      keep_default_na=False)
    return normalise_sheet(raw)


def verify_seal(folder: Path, key: pd.DataFrame, guideline: Path) -> dict:
    path = folder / draw.SEAL_NAME
    if not path.is_file():
        raise RuntimeError(f"no seal at {path}: the sample was not drawn with the draw tool.")
    sealed = json.loads(path.read_text(encoding="utf-8"))
    guideline_hash = draw.file_sha256(guideline)
    if guideline_hash != sealed["guideline_sha256"]:
        raise RuntimeError("the guideline differs from the sealed guideline.")
    sample_hash = seal(key, AUDIT_SEED, extra=f"guideline_sha256={guideline_hash}")
    if sample_hash != sealed["sample_sha256"]:
        raise RuntimeError("the sample key differs from the sealed sample.")
    return sealed


def load_inputs(processed: Path, guideline: Path, primary_labels: Path | None = None,
                second_labels: Path | None = None) -> dict:
    folder = counts.audit_dir(processed)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    key["note_id"] = key["note_id"].astype(str)
    key["subject_id"] = key["subject_id"].astype(str)
    sealed = verify_seal(folder, key, guideline)
    frame = counts.load_train_frame(processed)
    census = counts.load_census(processed)
    if census is None:
        raise RuntimeError("the census file is missing.")
    items = design_table(assign_strata(frame, census), key)
    consensus_path = folder / CONSENSUS_NAME
    return {
        "folder": folder,
        "sealed": sealed,
        "items": items,
        "reader1": read_sheet(primary_labels or folder / draw.SHEET_NAMES[1]),
        "reader2": read_sheet(second_labels or folder / draw.SHEET_NAMES[2]),
        "consensus": read_sheet(consensus_path) if consensus_path.is_file() else None,
    }


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


def repo_summary(result: dict, info: dict, sealed: dict) -> dict:
    precision = result["precision"]
    agreement = result["agreement"]
    return clean({
        "audit_analysis_version": AUDIT_ANALYSIS_VERSION,
        "audit_frame_version": AUDIT_FRAME_VERSION,
        "sample_sha256": sealed["sample_sha256"],
        "guideline_sha256": sealed["guideline_sha256"],
        "items_planned": suppress(info["items_planned"]),
        "items_read": suppress(info["items_read"]),
        "reading_complete": info["complete"],
        "unclear_items": suppress(result["unclear_items"]),
        "pending_items": suppress(result["pending_items"]),
        "precision": {
            "estimate": precision["estimate"], "ci95": precision["ci95"],
            "target_point": precision["target_point"], "target_lower": precision["target_lower"], "met": precision["met"],
            "by_period": {p: {"estimate": v["estimate"], "ci95": v["ci95"]} for p, v in precision["by_period"].items()},
            "period_gap": precision["period_gap"], "period_gap_over_limit": precision["period_gap_over_limit"],
        },
        "recall_overall": result["recall_overall"],
        "recall_biopsy": result["recall_biopsy"],
        "type_b_share": result["type_b_share"],
        "census": {"items": suppress(result["census"]["items"]), "type_a": suppress(result["census"]["type_a"]),
                   "unclear": suppress(result["census"]["unclear"])},
        "sensitivity_unclear": result["sensitivity_unclear"],
        "agreement": {
            "items": suppress(agreement["items"]),
            "kappa_a_vs_not_a": agreement["kappa_a_vs_not_a"], "kappa_a_vs_not_a_ci95": agreement["kappa_a_vs_not_a_ci95"],
            "percent_agreement_a_vs_not_a": agreement["percent_agreement_a_vs_not_a"],
            "kappa_three_class": agreement["kappa_three_class"],
            "clearly_poor_threshold": KAPPA_CLEARLY_POOR, "clearly_poor": agreement["clearly_poor"],
        },
        "targets_met": result["targets_met"],
        "interval_methods": {
            "precision": "Wilson 95 % with effective sample size (linearised Hajek variance, finite-population correction)",
            "ratios_and_shares": "Jeffreys posterior draws within the six cells with finite-population draw of the unread items, census fixed, percentile 95 % (2,000 draws)",
            "kappa": "bootstrap over the double-read items, percentile 95 %",
        },
    })


def local_result(result: dict, info: dict, labelled: pd.DataFrame) -> dict:
    cells = labelled.assign(label=labelled["label"].where(labelled["label"].ne(""), "none"))
    table = cells.groupby(["stratum", "period", "label"]).size().unstack(fill_value=0)
    return clean({"info": info, "result": result,
                  "labels_per_cell": {f"{s}|{p}": {k: int(v) for k, v in row.items()} for (s, p), row in table.iterrows()}})


def run(processed: Path, guideline: Path, allow_partial: bool, reps: int, primary_labels: Path | None = None,
        second_labels: Path | None = None) -> dict:
    inputs = load_inputs(processed, guideline, primary_labels, second_labels)
    labelled, extra = final_labels(inputs["items"], inputs["reader1"], inputs["reader2"], inputs["consensus"], allow_partial)
    result = analyse(labelled, extra["double"], reps)
    return {"folder": inputs["folder"], "sealed": inputs["sealed"], "labelled": labelled, "info": extra["info"],
            "result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-1 analysis of the manual audit of the type-A rule (C7 section 8.1).")
    parser.add_argument("--guideline", required=True, type=Path, help="the frozen reading guideline (must match the seal)")
    parser.add_argument("--allow-partial", action="store_true", help="analyse the longest labelled prefix of the reading order")
    parser.add_argument("--reps", type=int, default=BOOTSTRAP_REPS, help="number of draws of the intervals (posterior draws and kappa bootstrap)")
    parser.add_argument("--repo-summary", type=Path, default=REPO_ROOT / "results" / REPO_SUMMARY_NAME)
    parser.add_argument("--primary-labels", type=Path, default=None,
                        help="labels of the first reading (item_no, label, also_A); default: the sheet of reader 1. "
                             "With two readers sharing the work: the file written by tools/audit_split_readers.py merge")
    parser.add_argument("--second-labels", type=Path, default=None,
                        help="labels of the second reading; default: the sheet of reader 2 (see --primary-labels)")
    args = parser.parse_args()
    if not args.guideline.is_file():
        print(f"ERROR: guideline not found: {args.guideline}")
        return 1
    if (args.primary_labels is None) != (args.second_labels is None):
        print("ERROR: give both --primary-labels and --second-labels, or neither.")
        return 1
    try:
        out = run(Path(load_config().processed), args.guideline, args.allow_partial, args.reps,
                  args.primary_labels, args.second_labels)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1
    summary = repo_summary(out["result"], out["info"], out["sealed"])
    summary["reading_design"] = ("two readers share the first reading; second readings cross over"
                                 if args.primary_labels else "one reader for all items; a second reader for a random subset")
    (out["folder"] / LOCAL_RESULT_NAME).write_text(
        json.dumps(local_result(out["result"], out["info"], out["labelled"]), indent=2) + "\n", encoding="utf-8")
    args.repo_summary.parent.mkdir(parents=True, exist_ok=True)
    args.repo_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    p, r = summary["precision"], summary["recall_overall"]
    print(f"items read: {summary['items_read']} of {summary['items_planned']}  (complete: {summary['reading_complete']})")
    print(f"precision of the type-A rule: {p['estimate']}  95 % CI {p['ci95']}  target met: {p['met']}")
    print(f"overall recall:               {r['estimate']}  95 % CI {r['ci95']}  target met: {r['met']}")
    print(f"kappa A vs not A:             {summary['agreement']['kappa_a_vs_not_a']}  "
          f"95 % CI {summary['agreement']['kappa_a_vs_not_a_ci95']}  clearly poor: {summary['agreement']['clearly_poor']}  "
          f"raw agreement: {summary['agreement']['percent_agreement_a_vs_not_a']}")
    print(f"ALL TARGETS MET: {summary['targets_met']}")
    print(f"local result: {out['folder'] / LOCAL_RESULT_NAME}\nrepository summary: {args.repo_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
