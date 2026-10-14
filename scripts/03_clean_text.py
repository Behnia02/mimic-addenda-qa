
#!/usr/bin/env python3
"""Apply a C1 text-cleaning rule to the canonical report dataset.

This is the data-preparation stage between the canonical dataset build and
downstream section extraction / modelling.

Rules
-----
R1 is the provisional rule (used in the EDA); R2 is the alternative to test.
The choice between them is pending (see eda-change-log-post-handover.md, K2).
Both are produced; R2 is only the default file name, not a decision.

Inputs (local / restricted)
---------------------------
<processed>/dataset.parquet

Outputs
-------
<processed>/text_clean.parquet (R2)
    Restricted sidecar containing one row per original report:
    note_id, text_clean, addendum_only_report,
    text_n_chars_clean, text_n_words_clean, rules_version, cleaning_rule.

results/cleaning_summary.json
    Shareable aggregate-only cleaning summary. No report text or identifiers.

R1 / debug runs
---------------
R1 full:
    <processed>/text_clean_R1.parquet
    results/cleaning_summary_R1.json

Debug runs:
    Written only under <processed>/ with a _debug suffix.
    They are smoke-test artefacts and are never committed or used for analysis.

Methodological constraints
--------------------------
- The cleaning rule was selected using training-split evidence only.
- The transformation itself never uses the outcome or split assignment.
- Full runs apply the same fixed rule to the entire dataset.
- Debug runs are smoke tests only and are never analysis artefacts.
- dataset.parquet is read-only and is never modified.
- MIMIC text and identifiers remain outside the Git repository.

See:
    docs/decision_record_C1_inline_addenda.md
    docs/data_preparation_handover.md
    docs/analysis_specification.md

Usage from the repository root (environment activated):
    python scripts/03_clean_text.py

Optional runtime controls
-------------------------
CLEAN_RULE:
    "R2" (default file name) or "R1".
CLEAN_BATCH_SIZE:
    Rows per Arrow batch (default: 50000).
CLEAN_DEBUG_MAX_BATCHES:
    Process only the first N batches for smoke testing (default: 0 = full run).
CLEAN_OVERWRITE:
    "1" allows replacement of an existing artefact; default "0".
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from addenda.config import load_config
from addenda.text import (
    RULES_VERSION,
    VALID_RULES,
    clean_report_text,
    find_addendum_cut_position,
    normalize_unicode_whitespace,
)


MIN_CELL = 10

SCRIPT_VERSION = "0.2.0"

CFG = load_config()
REPO_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = Path(CFG.processed)
INPUT_DATASET = PROCESSED_DIR / "dataset.parquet"

BATCH_SIZE = int(os.environ.get("CLEAN_BATCH_SIZE", "50000"))
DEBUG_MAX_BATCHES = int(os.environ.get("CLEAN_DEBUG_MAX_BATCHES", "0"))
RULE = os.environ.get("CLEAN_RULE", "R2").upper()

if RULE not in VALID_RULES:
    raise SystemExit(
        f"ERROR: CLEAN_RULE must be one of {sorted(VALID_RULES)}, "
        f"got {RULE!r}."
    )

if BATCH_SIZE <= 0:
    raise SystemExit("ERROR: CLEAN_BATCH_SIZE must be > 0.")

if DEBUG_MAX_BATCHES < 0:
    raise SystemExit("ERROR: CLEAN_DEBUG_MAX_BATCHES must be >= 0.")

if RULE == "R2":
    output_stem = "text_clean"
else:
    output_stem = "text_clean_R1"

if DEBUG_MAX_BATCHES:
    output_stem += "_debug"

OUTPUT_TEXT = PROCESSED_DIR / f"{output_stem}.parquet"

if DEBUG_MAX_BATCHES:
    OUTPUT_SUMMARY = PROCESSED_DIR / f"{output_stem}_summary.json"
elif RULE == "R2":
    OUTPUT_SUMMARY = REPO_ROOT / "results" / "cleaning_summary.json"
else:
    OUTPUT_SUMMARY = REPO_ROOT / "results" / "cleaning_summary_R1.json"

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("note_id", pa.large_string(), nullable=False),
        pa.field("text_clean", pa.large_string(), nullable=False),
        pa.field("addendum_only_report", pa.int8(), nullable=False),
        pa.field("text_n_chars_clean", pa.int32(), nullable=False),
        pa.field("text_n_words_clean", pa.int32(), nullable=False),
        pa.field("rules_version", pa.string(), nullable=False),
        pa.field("cleaning_rule", pa.string(), nullable=False),
    ]
)

OVERWRITE_RAW = os.environ.get("CLEAN_OVERWRITE", "0")

if OVERWRITE_RAW not in {"0", "1"}:
    raise SystemExit(
        "ERROR: CLEAN_OVERWRITE must be '0' or '1'."
    )

OVERWRITE = OVERWRITE_RAW == "1"


def suppress_small_count(value: int) -> int | str:
    """Suppress non-zero aggregate cells below the project threshold."""
    value = int(value)

    if 0 < value < MIN_CELL:
        return f"<{MIN_CELL}"

    return value


def round_small_volume_count(value: int) -> int | str:
    value = int(value)

    if 0 < value < MIN_CELL:
        return f"<{MIN_CELL}"

    return int(round(value, -1))


def build_summary(
    counts: Counter,
    input_rows: int,
    input_path: Path,
    rule: str,
    batch_size: int,
    max_batches: int,
    output_path: Path,
) -> dict:
    """Build an aggregate-only, shareable cleaning summary."""
    rows = int(counts["rows"])

    if rows <= 0:
        raise RuntimeError("Cannot build summary with zero processed rows.")

    complete_run = max_batches == 0

    summary = {
        "script_version": SCRIPT_VERSION,
        "rules_version": RULES_VERSION,
        "cleaning_rule": rule,
        "run_mode": "full" if complete_run else "debug",
        "complete_run": complete_run,
        "input_file": input_path.name,
        "output_file": output_path.name,
        "batch_size": int(batch_size),
        "debug_max_batches": int(max_batches),
        "batches_processed": int(counts["batches_processed"]),
        "input_rows": int(input_rows),
        "rows_processed": rows,
        "reports_changed": suppress_small_count(
            counts["reports_changed"]
        ),
        "reports_words_removed": suppress_small_count(
            counts["reports_words_removed"]
        ),
        "addendum_only_reports_rounded_to_10": round_small_volume_count(
            counts["addendum_only_reports"]
        ),
        "empty_clean_text_rounded_to_10": round_small_volume_count(
            counts["empty_clean_text"]
        ),
        "unicode_whitespace_remaining": suppress_small_count(
            counts["unicode_whitespace_remaining"]
        ),
        "removable_headers_remaining": suppress_small_count(
            counts["headers_remaining"]
        ),
        "mean_chars_before": round(
            counts["chars_before_total"] / rows, 1
        ),
        "mean_chars_after": round(
            counts["chars_after_total"] / rows, 1
        ),
        "mean_words_before": round(
            counts["words_before_total"] / rows, 1
        ),
        "mean_words_after": round(
            counts["words_after_total"] / rows, 1
        ),
    }

    if complete_run and rows != input_rows:
        raise RuntimeError(
            "Full-run summary row count does not match input metadata."
        )

    return summary


def write_summary(
    summary: dict,
    output_path: Path,
    overwrite: bool = False,
) -> None:
    """Write an aggregate summary atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    partial_path = output_path.with_suffix(".partial.json")

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Summary already exists: {output_path}. "
            "Use overwrite=True only after verifying the existing artefact."
        )

    if partial_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Stale partial summary exists: {partial_path}."
            )
        partial_path.unlink()

    try:
        partial_path.write_text(
            json.dumps(
                summary,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        # Verify that what we wrote is valid JSON before exposing the
        # final filename.
        json.loads(partial_path.read_text(encoding="utf-8"))

        partial_path.replace(output_path)

    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise


def validate_paths() -> None:
    """Validate required local inputs and safe output locations."""
    if not INPUT_DATASET.is_file():
        raise SystemExit(
            f"ERROR: canonical dataset not found: {INPUT_DATASET}"
        )

    OUTPUT_TEXT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)


def transform_batch(
    batch: pa.RecordBatch,
    rule: str,
) -> tuple[pa.Table, Counter]:
    """Apply C1 cleaning to one Arrow batch.

    Only note_id and text are required from the canonical dataset.
    No outcome or split information is used.

    Parameters
    ----------
    batch:
        Arrow RecordBatch containing note_id and raw text.

    rule:
        Frozen C1 cleaning rule to apply ("R1" or "R2").

    Returns
    -------
    tuple[pa.Table, Counter]
        Output table matching OUTPUT_SCHEMA and aggregate diagnostics
        for this batch.
    """
    if rule not in VALID_RULES:
        raise ValueError(
            f"Unknown cleaning rule {rule!r}. "
            f"Expected one of {sorted(VALID_RULES)}."
        )

    required_columns = {"note_id", "text"}
    missing = required_columns.difference(batch.schema.names)

    if missing:
        raise RuntimeError(
            f"Input batch is missing required columns: {sorted(missing)}"
        )

    note_ids = batch.column(
        batch.schema.get_field_index("note_id")
    ).to_pylist()

    raw_texts = batch.column(
        batch.schema.get_field_index("text")
    ).to_pylist()

    if any(note_id is None for note_id in note_ids):
        raise RuntimeError("Null note_id found in canonical dataset.")

    if any(text is None for text in raw_texts):
        raise RuntimeError("Null report text found in canonical dataset.")

    clean_texts: list[str] = []
    addendum_only_flags: list[int] = []
    clean_char_counts: list[int] = []
    clean_word_counts: list[int] = []

    counts: Counter = Counter()
    counts["rows"] = batch.num_rows

    for raw_text in raw_texts:
        if not raw_text.strip():
            raise RuntimeError(
                "Blank report text found in canonical dataset."
            )

        text_clean, addendum_only = clean_report_text(
            raw_text,
            rule=rule,
        )

        n_chars_clean = len(text_clean)
        n_words_clean = len(text_clean.split())
        n_words_raw = len(raw_text.split())

        # C1 only normalises or removes content; it must never make
        # a report longer than its raw input.
        if n_chars_clean > len(raw_text):
            raise RuntimeError(
                "Cleaned report is longer than the raw report."
            )

        if addendum_only and n_words_clean >= 20:
            raise RuntimeError(
                "addendum_only_report is inconsistent with the "
                "20-word C1 threshold."
            )

        if not text_clean and not addendum_only:
            raise RuntimeError(
                "Cleaning produced an empty report without "
                "addendum_only_report=1."
            )

        if text_clean != raw_text:
            counts["reports_changed"] += 1

        if n_words_clean < n_words_raw:
            counts["reports_words_removed"] += 1

        if addendum_only:
            counts["addendum_only_reports"] += 1

        if not text_clean:
            counts["empty_clean_text"] += 1

        if normalize_unicode_whitespace(text_clean) != text_clean:
            counts["unicode_whitespace_remaining"] += 1

        if find_addendum_cut_position(text_clean, rule=rule) is not None:
            counts["headers_remaining"] += 1

        counts["chars_before_total"] += len(raw_text)
        counts["chars_after_total"] += n_chars_clean
        counts["words_before_total"] += n_words_raw
        counts["words_after_total"] += n_words_clean

        clean_texts.append(text_clean)
        addendum_only_flags.append(int(addendum_only))
        clean_char_counts.append(n_chars_clean)
        clean_word_counts.append(n_words_clean)

    output = pa.Table.from_pydict(
        {
            "note_id": note_ids,
            "text_clean": clean_texts,
            "addendum_only_report": addendum_only_flags,
            "text_n_chars_clean": clean_char_counts,
            "text_n_words_clean": clean_word_counts,
            "rules_version": [RULES_VERSION] * batch.num_rows,
            "cleaning_rule": [rule] * batch.num_rows,
        },
        schema=OUTPUT_SCHEMA,
    )

    if output.num_rows != batch.num_rows:
        raise RuntimeError(
            "Output row count differs from input batch row count."
        )

    return output, counts


def run_cleaning(
    input_path: Path,
    output_path: Path,
    rule: str,
    batch_size: int,
    max_batches: int = 0,
    overwrite: bool = False,
) -> Counter:
    """Transform a Parquet dataset into the C1 cleaned-text sidecar.

    Data are written first to a partial Parquet file. The partial file is
    validated and only then atomically moved to the requested final path.

    Parameters
    ----------
    input_path:
        Input Parquet containing at least note_id and text.
    output_path:
        Final cleaned-text Parquet path.
    rule:
        Frozen C1 cleaning rule ("R1" or "R2").
    batch_size:
        Maximum number of rows per Arrow batch.
    max_batches:
        Optional positive debug limit. Zero means process all batches.
    overwrite:
        Whether an existing final or stale partial output may be replaced.

    Returns
    -------
    Counter
        Aggregate processing diagnostics only; never report text or IDs.
    """
    if rule not in VALID_RULES:
        raise ValueError(
            f"Unknown cleaning rule {rule!r}. "
            f"Expected one of {sorted(VALID_RULES)}."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")

    if max_batches < 0:
        raise ValueError("max_batches must be >= 0.")

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input Parquet not found: {input_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    partial_path = output_path.with_suffix(".partial.parquet")

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use overwrite=True only after verifying the existing artefact."
        )

    if partial_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Stale partial output exists: {partial_path}. "
                "Inspect it before retrying, or use overwrite=True."
            )
        partial_path.unlink()

    source = pq.ParquetFile(input_path)

    required_input_columns = {"note_id", "text"}
    missing_input_columns = required_input_columns.difference(
        source.schema_arrow.names
    )

    if missing_input_columns:
        raise RuntimeError(
            "Input Parquet is missing required columns: "
            f"{sorted(missing_input_columns)}"
        )

    totals: Counter = Counter()
    writer: pq.ParquetWriter | None = None

    try:
        for batch_number, batch in enumerate(
            source.iter_batches(
                batch_size=batch_size,
                columns=["note_id", "text"],
            ),
            start=1,
        ):
            if max_batches and batch_number > max_batches:
                break

            output_table, batch_counts = transform_batch(
                batch,
                rule=rule,
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    partial_path,
                    OUTPUT_SCHEMA,
                    compression="zstd",
                )

            writer.write_table(output_table)

            totals.update(batch_counts)
            totals["batches_processed"] += 1

            if batch_number % 5 == 0:
                print(
                    f"  {totals['rows']:,} rows processed "
                    f"({batch_number} batches) ..."
                )

    except Exception:
        if writer is not None:
            writer.close()
            writer = None

        if partial_path.exists():
            partial_path.unlink()

        raise

    finally:
        if writer is not None:
            writer.close()

    if totals["batches_processed"] == 0:
        if partial_path.exists():
            partial_path.unlink()

        raise RuntimeError("No batches were processed.")

    written_schema = pq.read_schema(partial_path)
    written_rows = pq.read_metadata(partial_path).num_rows

    if not written_schema.equals(
        OUTPUT_SCHEMA,
        check_metadata=False,
    ):
        partial_path.unlink()
        raise RuntimeError(
            "Written Parquet schema does not match OUTPUT_SCHEMA."
        )

    if written_rows != totals["rows"]:
        partial_path.unlink()
        raise RuntimeError(
            "Written Parquet row count does not match processed rows."
        )

    if max_batches == 0:
        if totals["rows"] != source.metadata.num_rows:
            partial_path.unlink()
            raise RuntimeError(
                "Full cleaning run did not process every input row."
            )

    if totals["unicode_whitespace_remaining"] != 0:
        partial_path.unlink()
        raise RuntimeError(
            "C1 acceptance check failed: prohibited Unicode "
            "whitespace remains in cleaned text."
        )

    if totals["headers_remaining"] != 0:
        partial_path.unlink()
        raise RuntimeError(
            "C1 acceptance check failed: removable addendum "
            "headers remain in cleaned text."
        )

    partial_path.replace(output_path)

    return totals


def main() -> None:
    """Run the C1 text-cleaning preparation stage."""
    validate_paths()

    mode = "DEBUG" if DEBUG_MAX_BATCHES else "FULL"

    print(f"Mode: {mode}")
    print(f"Cleaning rule: {RULE} ({RULES_VERSION})")
    print(f"Batch size: {BATCH_SIZE:,}")

    if DEBUG_MAX_BATCHES:
        print(f"Debug max batches: {DEBUG_MAX_BATCHES}")

    print(f"Input: {INPUT_DATASET}")
    print(f"Output: {OUTPUT_TEXT}")

    # Fail before processing if the summary would collide with an
    # existing artefact.
    if OUTPUT_SUMMARY.exists() and not OVERWRITE:
        raise SystemExit(
            f"ERROR: summary already exists: {OUTPUT_SUMMARY}. "
            "Set CLEAN_OVERWRITE=1 only after verifying it."
        )

    source = pq.ParquetFile(INPUT_DATASET)
    input_rows = source.metadata.num_rows

    counts = run_cleaning(
        input_path=INPUT_DATASET,
        output_path=OUTPUT_TEXT,
        rule=RULE,
        batch_size=BATCH_SIZE,
        max_batches=DEBUG_MAX_BATCHES,
        overwrite=OVERWRITE,
    )

    summary = build_summary(
        counts=counts,
        input_rows=input_rows,
        input_path=INPUT_DATASET,
        rule=RULE,
        batch_size=BATCH_SIZE,
        max_batches=DEBUG_MAX_BATCHES,
        output_path=OUTPUT_TEXT,
    )

    write_summary(
        summary,
        OUTPUT_SUMMARY,
        overwrite=OVERWRITE,
    )

    print(f"Done. rows={counts['rows']:,}")
    print(
        "Reports changed:",
        suppress_small_count(counts["reports_changed"]),
    )
    print(
        "Reports with words removed:",
        suppress_small_count(counts["reports_words_removed"]),
    )
    print(
        "Addendum-only reports (rounded to 10):",
        round_small_volume_count(counts["addendum_only_reports"]),
    )
    print(f"Summary: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()