#!/usr/bin/env python3
"""Stage 2 of the manual audit: the planned-marker flags that define c3 (decision record C7, section 8.1, "Stage 2").

Runs on each reader's own machine; report text stays in the local folder <processed>/audit_stage2/ and is never
committed. Only results/audit_stage2_seal.json (hashes, sizes) and results/audit_stage2_summary.json (aggregates,
counts of 1 to 9 hidden) go into the repository.

Roles: P is the primary reader (all 180 items), A and B the two second readers (30 of the random 60 each).

Steps, in this order:
  counts    frame and strata, checked against the targets; finds the reports that mention an addendum (ids only, cached)
  draw      --guideline PATH [--dry-run]: the sample, the reading order, the second readings and the seal; without
            --dry-run it also reads the texts of the 180 items into the local folder. The seal of the repository must be
            reproduced on every machine (git diff of results/audit_stage2_seal.json must be empty)
  sheets    --role P|A|B --guideline PATH --part q1|q2: the sheet of one reader, in two parts. Part q1 has the report
            only (the first question is answered without the addendum); part q2 is written only when every q1 answer
            is saved, it has the addendum and the q1 answers, which can no longer be changed
  export    --role P|A|B --sheet PATH: the answers only (task, item number, q1, q2), no text, no comment
  analyse   --guideline PATH --primary PATH [--second-a PATH] [--second-b PATH] [--allow-partial]: estimates and targets

Usage:  python tools/audit_stage2.py counts
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import audit_draw_sample as draw  # noqa: E402
import audit_frame_counts as counts  # noqa: E402

from addenda.audit_readers import read_label_csv  # noqa: E402
from addenda.audit_markers import (  # noqa: E402
    KEY2_COLUMNS, REPS2, ROLES, STAGE2_SEED, STAGE2_VERSION, STRATA2, TARGETS2, addendum_mentioned, analyse2,
    assign_strata2, check_answers, check_q1_complete, check_q1_locked, design2, draw_stage2, final_answers,
    normalise_answers, normalise_q1, order_stage2, q1_sheet, reading_sheet2, role_rows, seal2, second_readings,
    stage2_counts, unblind_sheet,
)
from addenda.config import load_config  # noqa: E402
from addenda.small_cells import MIN_CELL, suppress  # noqa: E402
from addenda.text import RULES_VERSION  # noqa: E402
from addenda.text_features import TEXT_FEATURES_VERSION  # noqa: E402

REPO_ROOT = counts.REPO_ROOT
FOLDER = "audit_stage2"
MENTION_FILE = "mention_ids.parquet"
SEAL_NAME = "audit_stage2_seal.json"
KEY_NAME = "audit_stage2_key.parquet"
TEXT_NAME = "audit_stage2_texts.parquet"
SHEET_FILE = "audit_stage2_sheet_{role}.csv"
SHEET_Q1_FILE = "audit_stage2_sheet_{role}_q1.csv"
EXPORT_FILE = "audit_stage2_answers_{role}.csv"
CONSENSUS_NAME = "audit_stage2_consensus.csv"
LOCAL_RESULT_NAME = "audit_stage2_results_local.json"
SUMMARY_NAME = "audit_stage2_summary.json"
DATASET_COLUMNS = ["note_id", "subject_id", "has_addendum", "has_unplanned_addendum", "main_exam_name"]
MARKERS = ["marker_announced", "marker_comparison_pending", "marker_birads0", "marker_prior_retrieval"]
ANSWER_COLUMNS = ["task", "item_no", "q1_announced", "q2_planned"]
BATCH = 100_000


def stage2_dir(processed: Path) -> Path:
    return Path(processed) / FOLDER


def train_reports(processed: Path) -> pd.DataFrame:
    data = pd.read_parquet(processed / "dataset.parquet", columns=DATASET_COLUMNS)
    split = pd.read_parquet(processed / "subject_split.parquet", columns=["subject_id", "split"])
    data["subject_id"] = data["subject_id"].astype(str)
    split["subject_id"] = split["subject_id"].astype(str)
    data = data.merge(split, on="subject_id", how="left", validate="many_to_one")
    if data["split"].isna().any():
        raise RuntimeError("some reports have no split; run the audit and split step first.")
    train = data.loc[data["split"].eq("train")].drop(columns="split").copy()
    train["note_id"] = train["note_id"].astype(str)
    return train.reset_index(drop=True)


def read_features(processed: Path, ids: set) -> pd.DataFrame:
    columns = ["note_id", "text_rule", "rules_version", "text_features_version", "provisional", *MARKERS]
    features = pd.read_parquet(processed / "text_features_R1.parquet", columns=columns)
    features["note_id"] = features["note_id"].astype(str)
    features = features.loc[features["note_id"].isin(ids)]
    if not (features["text_rule"].eq("R1").all() and features["rules_version"].eq(RULES_VERSION).all()
            and features["text_features_version"].eq(TEXT_FEATURES_VERSION).all() and features["provisional"].eq(0).all()):
        raise RuntimeError(f"text_features_R1.parquet is not the final version (R1, {RULES_VERSION}, "
                           f"{TEXT_FEATURES_VERSION}, provisional 0); run scripts/08_text_features.py first.")
    return features[["note_id", *MARKERS]]


def find_mentions(processed: Path, ids: set) -> tuple[list[str], list[str]]:
    source = pq.ParquetFile(processed / "text_clean.parquet")
    mentions, addendum_only = [], []
    for batch in source.iter_batches(batch_size=BATCH, columns=["note_id", "text_clean", "addendum_only_report", "cleaning_rule"]):
        frame = batch.to_pandas()
        if not frame["cleaning_rule"].eq("R1").all():
            raise RuntimeError("text_clean.parquet is not the R1 text.")
        frame["note_id"] = frame["note_id"].astype(str)
        frame = frame.loc[frame["note_id"].isin(ids)]
        addendum_only.extend(frame.loc[frame["addendum_only_report"].astype(bool), "note_id"])
        hit = frame["text_clean"].map(addendum_mentioned)
        mentions.extend(frame.loc[hit, "note_id"])
    return sorted(mentions), sorted(addendum_only)


def load_frame(processed: Path, refresh: bool = False) -> pd.DataFrame:
    train = train_reports(processed)
    ids = set(train["note_id"])
    folder = stage2_dir(processed)
    cache = folder / MENTION_FILE
    if cache.is_file() and not refresh:
        cached = pd.read_parquet(cache)
        mentions = list(cached.loc[cached["kind"].eq("mention"), "note_id"])
        addendum_only = list(cached.loc[cached["kind"].eq("addendum_only"), "note_id"])
    else:
        print("Reading the cleaned texts once to find the reports that mention an addendum (ids only are kept) ...")
        mentions, addendum_only = find_mentions(processed, ids)
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"note_id": [*mentions, *addendum_only],
                      "kind": ["mention"] * len(mentions) + ["addendum_only"] * len(addendum_only)}).to_parquet(cache, index=False)
    train = train.loc[~train["note_id"].isin(set(addendum_only))]
    train = train.merge(read_features(processed, ids), on="note_id", how="left", validate="one_to_one")
    if train[MARKERS].isna().any().any():
        raise RuntimeError("some training reports have no text features.")
    train["mention"] = train["note_id"].isin(set(mentions)).astype(int)
    return train.reset_index(drop=True)


def draw_all2(processed: Path, guideline_sha256: str) -> dict:
    staged = assign_strata2(load_frame(processed))
    sample, report = draw_stage2(staged)
    short = [s for s, r in report.items() if r["drawn"] < r["planned"]]
    if short:
        raise RuntimeError("the sample cannot reach its targets: " + ", ".join(short))
    key = second_readings(order_stage2(sample))
    return {"key": key, "report": report, "staged": staged,
            "seal": seal2(key, STAGE2_SEED, extra=f"guideline_sha256={guideline_sha256}")}


def repo_seal2(result: dict, guideline_sha256: str) -> dict:
    key = result["key"]
    return {
        "audit_stage2_version": STAGE2_VERSION,
        "seed": STAGE2_SEED,
        "targets": TARGETS2,
        "items_in_sample": int(len(key)),
        "items_per_stratum": {s: suppress(int(key["stratum"].eq(s).sum())) for s in STRATA2},
        "second_readings": int(key["second_reader"].sum()),
        "text_features_version": TEXT_FEATURES_VERSION,
        "rules_version": RULES_VERSION,
        "guideline_sha256": guideline_sha256,
        "sample_sha256": result["seal"],
        "note": "Sample and guideline of stage 2 fixed before any item was read. Ids and report text stay local.",
    }


def read_texts2(build, processed: Path, key: pd.DataFrame) -> pd.DataFrame:
    ids = key["note_id"].tolist()
    dataset = pq.read_table(processed / "dataset.parquet", columns=["note_id", "main_exam_name"],
                            filters=[("note_id", "in", ids)]).to_pandas().set_index("note_id")
    clean = pq.read_table(processed / "text_clean.parquet", columns=["note_id", "text_clean"],
                          filters=[("note_id", "in", ids)]).to_pandas().set_index("note_id")
    with_addendum = key.loc[key["has_addendum"].eq(1), "note_id"].tolist()
    valid = counts.read_links(build)
    links = valid.loc[valid["parent_id"].isin(with_addendum)]
    if links["parent_id"].duplicated().any():
        raise RuntimeError("a sampled report has more than one addendum; the frame assumes one addendum per report.")
    to_addendum = dict(zip(links["parent_id"], links["addendum_id"]))
    texts: dict[str, str] = {}
    counts.stream_addenda(build, set(to_addendum.values()), lambda chunk: texts.update(dict(zip(chunk["note_id"], chunk["text"]))))
    addendum = pd.Series({i: texts.get(to_addendum.get(i)) for i in with_addendum}, dtype="object")
    if addendum.isna().any() or clean["text_clean"].reindex(ids).isna().any():
        raise RuntimeError("some sampled items have no report or no addendum text; nothing was written.")
    return pd.DataFrame({"note_id": ids, "exam_name": dataset["main_exam_name"].reindex(ids).to_numpy(),
                         "report_text": clean["text_clean"].reindex(ids).to_numpy(),
                         "addendum_text": addendum.reindex(ids).to_numpy()})


def verify_seal2(folder: Path, key: pd.DataFrame, guideline: Path) -> dict:
    path = folder / SEAL_NAME
    if not path.is_file():
        raise RuntimeError(f"no stage-2 seal at {path}: run the draw first.")
    sealed = json.loads(path.read_text(encoding="utf-8"))
    guideline_hash = draw.file_sha256(guideline)
    if guideline_hash != sealed["guideline_sha256"]:
        raise RuntimeError("the guideline differs from the sealed stage-2 guideline.")
    if seal2(key, STAGE2_SEED, extra=f"guideline_sha256={guideline_hash}") != sealed["sample_sha256"]:
        raise RuntimeError("the stage-2 key differs from the sealed sample.")
    return sealed


def load_key2(folder: Path) -> pd.DataFrame:
    key = pd.read_parquet(folder / KEY_NAME)
    key["note_id"] = key["note_id"].astype(str)
    key["subject_id"] = key["subject_id"].astype(str)
    key["second_role"] = key["second_role"].fillna("").astype(str)
    return key


def read_answers(path: Path) -> pd.DataFrame:
    return normalise_answers(read_label_csv(path, [*ANSWER_COLUMNS, "comment"]))


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


def planned_entry(share: dict) -> dict:
    """A planned share for the repository: no estimate when fewer than 10 reports with an addendum stand behind it (small-cell rule)."""
    items = int(share["n"])
    if 0 < items < MIN_CELL:
        return {"items": suppress(items), "estimate": None, "ci95": None}
    return {"items": items, "estimate": share["estimate"], "ci95": share["ci95"]}


def repo_summary2(result: dict, info: dict, sealed: dict) -> dict:
    agreement = result["agreement"]
    return clean({
        "audit_stage2_version": STAGE2_VERSION,
        "sample_sha256": sealed["sample_sha256"],
        "guideline_sha256": sealed["guideline_sha256"],
        "items_planned": suppress(info["items_planned"]),
        "items_read": suppress(info["items_read"]),
        "reading_complete": info["complete"],
        "announcement_precision": {k: result["announcement_precision"][k] for k in ("estimate", "ci95", "target_lower", "met")},
        "announcement_recall": result["announcement_recall"],
        "planned_share": {s: planned_entry(v) for s, v in result["planned_share"].items()},
        "unclear_q1": suppress(result["unclear_q1"]),
        "unclear_q2": suppress(result["unclear_q2"]),
        "sensitivity_unclear": result["sensitivity_unclear"],
        "agreement": {
            q: {"items": suppress(agreement[q]["items"]), "kappa": agreement[q]["kappa"],
                "kappa_ci95": agreement[q]["kappa_ci95"], "percent_agreement": agreement[q]["percent_agreement"]}
            for q in ("q1", "q2")
        } | {"clearly_poor": agreement["clearly_poor"]},
        "announcement_target_met": result["announcement_target_met"],
        "interval_methods": {
            "precision_and_shares": "Wilson 95 % with effective sample size (Hajek, finite-population correction)",
            "recall": "Jeffreys posterior draws of the two strata with a finite-population draw, 2,000 draws",
            "kappa": "bootstrap over the double-read items, percentile 95 %",
        },
    })


def cmd_counts(args, processed: Path) -> int:
    staged = assign_strata2(load_frame(processed, refresh=args.refresh))
    table = stage2_counts(staged)
    shown = table.apply(lambda column: column.map(suppress))
    print("\nStage-2 frame (training reports, addendum-only excluded; counts of 1 to 9 hidden):")
    print(shown.to_string())
    short = [s for s in STRATA2 if table.loc[s, "patients"] < TARGETS2[s]]
    print(f"\n[{'PASS' if not short else 'FAIL'}] every stratum reaches its target" + (f" ({', '.join(short)})" if short else ""))
    return 0 if not short else 1


def cmd_draw(args, processed: Path) -> int:
    folder = stage2_dir(processed)
    if (folder / SEAL_NAME).exists() and not args.dry_run:
        print(f"ERROR: {folder / SEAL_NAME} exists: the stage-2 sample was already drawn. Nothing was done.")
        return 1
    guideline_hash = draw.file_sha256(args.guideline)
    result = draw_all2(processed, guideline_hash)
    seal = repo_seal2(result, guideline_hash)
    print(f"sample items: {seal['items_in_sample']}  (second readings: {seal['second_readings']})")
    for stratum, size in seal["items_per_stratum"].items():
        print(f"  {stratum:<28} {size}")
    print(f"guideline sha256: {guideline_hash}")
    print(f"sample sha256:    {result['seal']}")
    if args.dry_run:
        print("dry run: nothing was read or written.")
        return 0
    build = counts.load_build_module()
    build.set_large_csv_limit()
    texts = read_texts2(build, processed, result["key"])
    folder.mkdir(parents=True, exist_ok=True)
    result["key"][KEY2_COLUMNS].to_parquet(folder / KEY_NAME, index=False)
    texts.to_parquet(folder / TEXT_NAME, index=False)
    (folder / SEAL_NAME).write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.repo_seal.parent.mkdir(parents=True, exist_ok=True)
    args.repo_seal.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nlocal files written to {folder}")
    print(f"seal for the repository: {args.repo_seal}  -> commit it before anybody reads an item "
          "(on a second machine: git diff of this file must be empty).")
    return 0


def cmd_sheets(args, processed: Path) -> int:
    folder = stage2_dir(processed)
    key = load_key2(folder)
    verify_seal2(folder, key, args.guideline)
    q1_path = folder / SHEET_Q1_FILE.format(role=args.role)
    full_path = folder / SHEET_FILE.format(role=args.role)
    texts = pd.read_parquet(folder / TEXT_NAME).set_index("note_id")
    full = reading_sheet2(key, args.role, texts["exam_name"], texts["report_text"], texts["addendum_text"])
    if args.part == "q1":
        for target in (q1_path, full_path):
            if target.exists():
                print(f"ERROR: {target} exists. It may hold answers already; it is never overwritten. Nothing was done.")
                return 1
        q1_sheet(full).to_csv(q1_path, index=False, encoding="utf-8-sig")
        print(f"part 1 of the sheet of reader {args.role}: {q1_path}   items: {len(full)}")
        print("Answer q1_announced for EVERY row from the report alone. The addendum texts are not in this file; "
              "they come in part 2 (the command with --part q2), after all q1 answers are saved as CSV UTF-8.")
        return 0
    if not q1_path.is_file():
        print(f"ERROR: {q1_path} not found: write part 1 first (--part q1). Nothing was done.")
        return 1
    if full_path.exists():
        print(f"ERROR: {full_path} exists. It may hold answers already; it is never overwritten. Nothing was done.")
        return 1
    q1 = normalise_q1(read_label_csv(q1_path, ["item_no", "q1_announced", "comment"]))
    check_q1_complete(q1, role_rows(key, args.role)["read_order"])
    unblind_sheet(full, q1).to_csv(full_path, index=False, encoding="utf-8-sig")
    q1_path.chmod(0o444)
    print(f"part 2 of the sheet of reader {args.role}: {full_path}   items: {len(full)}")
    print("The q1 answers are written in and are not changed any more. Answer q2_planned for the rows that have an addendum. "
          "The sheet contains report text: keep it in this folder.")
    return 0


def cmd_export(args, processed: Path) -> int:
    folder = stage2_dir(processed)
    key = load_key2(folder)
    raw = read_label_csv(args.sheet, [*ANSWER_COLUMNS, "comment"])
    answers = normalise_answers(raw)
    check_answers(answers, key, args.role)
    q1_path = folder / SHEET_Q1_FILE.format(role=args.role)
    if not q1_path.is_file():
        raise RuntimeError(f"no record of the q1 answers at {q1_path}: the sheet has to come from the two-part reading.")
    check_q1_locked(answers, normalise_q1(read_label_csv(q1_path, ["item_no", "q1_announced", "comment"])))
    out = folder / EXPORT_FILE.format(role=args.role)
    pd.DataFrame({"task": raw["task"].to_numpy(), "item_no": answers["item_no"], "q1_announced": answers["q1_announced"],
                  "q2_planned": answers["q2_planned"]}).to_csv(out, index=False, encoding="utf-8")
    print(f"answers of reader {args.role} (no text, no comments): {out}   rows: {len(answers)}   "
          f"without q1: {int(answers['q1_announced'].eq('').sum())}")
    return 0


def run_analysis(processed: Path, guideline: Path, primary: Path, second_a: Path | None, second_b: Path | None,
                 allow_partial: bool, reps: int) -> dict:
    folder = stage2_dir(processed)
    key = load_key2(folder)
    sealed = verify_seal2(folder, key, guideline)
    items = design2(assign_strata2(load_frame(processed)), key)
    answers_p = read_answers(primary)
    check_answers(answers_p, key, "P")
    seconds = {}
    for role, path in (("A", second_a), ("B", second_b)):
        if path is not None:
            seconds[role] = read_answers(path)
            check_answers(seconds[role], key, role)
    consensus_path = folder / CONSENSUS_NAME
    consensus = read_answers(consensus_path) if consensus_path.is_file() else None
    labelled, extra = final_answers(items, answers_p, seconds.get("A"), seconds.get("B"), consensus, allow_partial)
    return {"folder": folder, "sealed": sealed, "info": extra["info"], "result": analyse2(labelled, extra["double"], reps)}


def cmd_analyse(args, processed: Path) -> int:
    out = run_analysis(processed, args.guideline, args.primary, args.second_a, args.second_b, args.allow_partial, args.reps)
    summary = repo_summary2(out["result"], out["info"], out["sealed"])
    (out["folder"] / LOCAL_RESULT_NAME).write_text(json.dumps(clean({"info": out["info"], "result": out["result"]}), indent=2) + "\n",
                                                   encoding="utf-8")
    args.repo_summary.parent.mkdir(parents=True, exist_ok=True)
    args.repo_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    p = summary["announcement_precision"]
    print(f"items read: {summary['items_read']} of {summary['items_planned']}  (complete: {summary['reading_complete']})")
    print(f"precision of the announcement rule: {p['estimate']}  95 % CI {p['ci95']}  target met: {p['met']}")
    print(f"recall of the announcement rule:    {summary['announcement_recall']['estimate']}  "
          f"95 % CI {summary['announcement_recall']['ci95']}")
    print(f"kappa q1: {summary['agreement']['q1']['kappa']}  clearly poor: {summary['agreement']['clearly_poor']}")
    print(f"local result: {out['folder'] / LOCAL_RESULT_NAME}\nrepository summary: {args.repo_summary}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("counts", help="frame and strata")
    p.add_argument("--refresh", action="store_true", help="read the cleaned texts again to find the mentions")
    p = sub.add_parser("draw", help="draw and seal the stage-2 sample")
    p.add_argument("--guideline", required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--repo-seal", type=Path, default=REPO_ROOT / "results" / SEAL_NAME)
    p = sub.add_parser("sheets", help="the sheet of one reader, in two parts (q1 without the addendum, then q2)")
    p.add_argument("--role", required=True, choices=ROLES)
    p.add_argument("--guideline", required=True, type=Path)
    p.add_argument("--part", required=True, choices=("q1", "q2"))
    p = sub.add_parser("export", help="answers only, no text")
    p.add_argument("--role", required=True, choices=ROLES)
    p.add_argument("--sheet", required=True, type=Path)
    p = sub.add_parser("analyse", help="estimates and targets")
    p.add_argument("--guideline", required=True, type=Path)
    p.add_argument("--primary", required=True, type=Path)
    p.add_argument("--second-a", type=Path)
    p.add_argument("--second-b", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--reps", type=int, default=REPS2)
    p.add_argument("--repo-summary", type=Path, default=REPO_ROOT / "results" / SUMMARY_NAME)
    args = parser.parse_args()
    if getattr(args, "guideline", None) is not None and not args.guideline.is_file():
        print(f"ERROR: guideline not found: {args.guideline}")
        return 1
    processed = Path(load_config().processed)
    commands = {"counts": cmd_counts, "draw": cmd_draw, "sheets": cmd_sheets, "export": cmd_export, "analyse": cmd_analyse}
    try:
        return commands[args.command](args, processed)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
