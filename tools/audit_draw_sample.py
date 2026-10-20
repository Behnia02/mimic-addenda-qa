#!/usr/bin/env python3
"""Draw and seal the sample of the manual audit of the type-A rule (decision record C7, section 8.1).

Runs on your machine, after tools/audit_frame_counts.py has passed all its checks and after the reading guideline
has been written. It draws the sample once, with the fixed seed of ``addenda.audit_frame``, writes the reading sheets
for the readers, and writes a seal: the SHA-256 of the whole sample together with the SHA-256 of the guideline.
Commit the seal (results/audit_seal.json) BEFORE anybody reads an item: the history of the repository then shows that
the sample and the guideline were fixed first.

Local files, written under <processed>/audit/ (never inside the repository; they contain report text):
    audit_sample_key.parquet        note id, patient, stratum, period, weight, reading order, second-reader flag
    audit_reading_sheet_reader1.csv every item in the reading order: exam name, original report, addendum, empty labels
    audit_reading_sheet_reader2.csv the random 60 for the second reader, in their own order
    audit_seal.json                 the seal and the sizes (also copied to results/ without any id)

What a reader sees: item number, exam name, original report as written, addendum, and empty columns for the label
(A / B / C / unclear), the tick "also_A" and a comment. No note id, no stratum, no period, no flag.

Safety
- Nothing is drawn twice: if audit_seal.json exists the tool stops. Delete the folder only on purpose, and say so in the thesis.
- --dry-run does everything except reading the texts and writing files, and prints the seal, so the draw can be
  checked first. The draw is deterministic: the dry-run seal is the real seal.
- Printed numbers are the design numbers of the plan; small cells are not shown.

Usage:  python tools/audit_draw_sample.py --guideline PATH_TO_THE_GUIDELINE [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import audit_frame_counts as counts  # noqa: E402

from addenda.audit_frame import (  # noqa: E402
    AUDIT_FRAME_VERSION, AUDIT_SEED, CENSUS, PERIODS, STRATA, TARGETS, assign_reading_order, assign_strata,
    draw_sample, frame_counts, plan_allocation, reading_sheet, seal, second_reader_subset,
)
from addenda.config import load_config  # noqa: E402
from addenda.periods import PERIODS_VERSION  # noqa: E402
from addenda.small_cells import suppress  # noqa: E402

REPO_ROOT = counts.REPO_ROOT
SEAL_NAME = "audit_seal.json"
KEY_NAME = "audit_sample_key.parquet"
SHEET_NAMES = {1: "audit_reading_sheet_reader1.csv", 2: "audit_reading_sheet_reader2.csv"}


def file_sha256(path: Path) -> str:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def draw_all(processed: Path, guideline_sha256: str) -> dict:
    """Frame -> strata -> plan -> draw -> order -> second reader -> seal. Nothing is written."""
    frame = counts.load_train_frame(processed)
    census = counts.load_census(processed)
    if census is None:
        raise RuntimeError("run tools/audit_frame_counts.py first: the census file is missing.")
    staged = assign_strata(frame, census)
    if staged["period"].eq("unknown").any():
        raise RuntimeError("some addenda have no exam period; fix the frame first (audit_frame_counts.py).")
    patients = frame_counts(staged)["patients"]
    available = {(s, p): int(patients.loc[s, p]) for s in STRATA for p in PERIODS}
    allocation = plan_allocation(available)
    sample, report = draw_sample(staged, allocation["plan"])
    short_cells = [f"{c[0]}/{c[1]}" for c, r in report.items() if r["drawn"] < r["planned"]]
    if allocation["short"] or short_cells:
        raise RuntimeError("the sample cannot reach its targets: " + ", ".join(allocation["short"] + short_cells))
    ordered = second_reader_subset(assign_reading_order(sample))
    return {
        "sample": ordered,
        "report": report,
        "seal": seal(ordered, AUDIT_SEED, extra=f"guideline_sha256={guideline_sha256}"),
        "staged": staged,
    }


def repo_seal(result: dict, guideline_sha256: str) -> dict:
    """The seal for the repository: hashes, version, seed and sizes. No id, no text. Sizes of 1 to 9 are hidden."""
    sample = result["sample"]
    sizes = {s: suppress(int((sample["stratum"] == s).sum())) for s in [*STRATA, CENSUS]}
    return {
        "audit_frame_version": AUDIT_FRAME_VERSION,
        "periods_version": PERIODS_VERSION,
        "seed": AUDIT_SEED,
        "targets": TARGETS,
        "items_in_sample": int(len(sample)),
        "items_per_stratum": sizes,
        "second_reader_items": int(sample["second_reader"].sum()),
        "guideline_sha256": guideline_sha256,
        "sample_sha256": result["seal"],
        "note": "The sample (ids, strata, periods, order) and the reading guideline were fixed before any item was read. "
                "Ids and report text stay in the local folder.",
    }


def read_texts(build, processed: Path, sample: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Exam name and original report (dataset.parquet) and addendum text (radiology notes) of the sampled items."""
    import pyarrow.parquet as pq

    ids = sample["note_id"].tolist()
    table = pq.read_table(Path(processed) / "dataset.parquet", columns=["note_id", "main_exam_name", "text"],
                          filters=[("note_id", "in", ids)])
    data = table.to_pandas().set_index("note_id")
    valid = counts.read_links(build)
    if valid.loc[valid["parent_id"].isin(ids), "parent_id"].duplicated().any():
        raise RuntimeError("a sampled report has more than one addendum; the frame assumes one addendum per report.")
    to_addendum = dict(zip(valid["parent_id"], valid["addendum_id"]))
    wanted = {to_addendum[i] for i in ids}
    texts: dict[str, str] = {}

    def handle(chunk: pd.DataFrame) -> None:
        texts.update(dict(zip(chunk["note_id"], chunk["text"])))

    counts.stream_addenda(build, wanted, handle)
    addendum = pd.Series({i: texts.get(to_addendum[i]) for i in ids}, dtype="object")
    if addendum.isna().any() or data["text"].reindex(ids).isna().any():
        raise RuntimeError("some sampled items have no report or no addendum text; nothing was written.")
    return data["main_exam_name"].reindex(ids), data["text"].reindex(ids), addendum


def write_outputs(folder: Path, result: dict, seal_data: dict, texts: tuple[pd.Series, pd.Series, pd.Series]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    sample = result["sample"]
    exam_name, report_text, addendum_text = texts
    key = sample[["note_id", "subject_id", "stratum", "period", "weight", "read_order", "second_reader", "reader2_order"]]
    key.to_parquet(folder / KEY_NAME, index=False)
    for reader in (1, 2):
        sheet = reading_sheet(sample, exam_name, report_text, addendum_text, reader=reader)
        sheet.to_csv(folder / SHEET_NAMES[reader], index=False, encoding="utf-8-sig")
    (folder / SEAL_NAME).write_text(json.dumps(seal_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--guideline", required=True, type=Path, help="the frozen reading guideline (its hash goes into the seal)")
    parser.add_argument("--dry-run", action="store_true", help="draw and print the seal; read no text, write nothing")
    parser.add_argument("--repo-seal", type=Path, default=REPO_ROOT / "results" / SEAL_NAME,
                        help="where the seal for the repository is written")
    args = parser.parse_args()

    if not args.guideline.is_file():
        print(f"ERROR: guideline not found: {args.guideline}")
        return 1
    processed = Path(load_config().processed)
    folder = counts.audit_dir(processed)
    if (folder / SEAL_NAME).exists() and not args.dry_run:
        print(f"ERROR: {folder / SEAL_NAME} exists: the sample was already drawn and sealed. Nothing was done.")
        return 1

    guideline_hash = file_sha256(args.guideline)
    result = draw_all(processed, guideline_hash)
    seal_data = repo_seal(result, guideline_hash)
    print(f"sample items: {seal_data['items_in_sample']}  (second reader: {seal_data['second_reader_items']})")
    for stratum, size in seal_data["items_per_stratum"].items():
        print(f"  {stratum:<18} {size}")
    print(f"guideline sha256: {guideline_hash}")
    print(f"sample sha256:    {result['seal']}")
    if args.dry_run:
        print("dry run: nothing was read or written.")
        return 0

    build = counts.load_build_module()
    build.set_large_csv_limit()
    texts = read_texts(build, processed, result["sample"])
    write_outputs(folder, result, seal_data, texts)
    args.repo_seal.parent.mkdir(parents=True, exist_ok=True)
    args.repo_seal.write_text(json.dumps(seal_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nlocal files written to {folder}")
    print(f"seal for the repository: {args.repo_seal}  -> commit it before anybody reads an item.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())