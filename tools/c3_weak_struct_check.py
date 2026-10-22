#!/usr/bin/env python3
"""Local check: why is weak_struct 11 reports lower than the EDA value? (first full run of the text features).

The first full run of ``scripts/08_text_features.py`` gave 65,444 weakly structured reports in the training
scope, the EDA (6.4c) 65,455. The difference is inside the tolerance; this tool was written to find its cause.

Result of the first full run (R1, 2026-10-18): the EDA patterns on the same cleaned texts give 65,455, so the
whole difference is the white space inside labels (the pipeline collapses it, the EDA patterns do not).
See data-quality log H6 and the C3 record, section 9.

This tool counts the same quantity with two definitions on the SAME cleaned texts:
  pipeline   header segmentation of ``addenda.sections`` (C3-v1): the label is read from the header pattern,
             runs of white space inside the label are collapsed, then the label is looked up;
  EDA        the per-section patterns of EDA 6.4b, copied verbatim: ^[ \\t]*(?:LABELS)[ \\t]*: on the text.
It reports where they disagree and, for the sections that only the pipeline finds, whether the label has
repeated spaces (the one deliberate difference between the two).

Reading the result:
  - EDA patterns on our texts give the EDA number  -> the cause is the pipeline (collapsed white space in labels,
    or another pattern difference listed in the output); document it in the C3 record.
  - EDA patterns on our texts give our number      -> the pipeline and the EDA patterns agree, the difference
    lies in the texts or the population the EDA used; document it only.

Output (terminal): aggregates only. Counts of 1 to 9 are written "<10"; a total of hidden cells is never shown;
the net difference between the two definitions is shown only when it is 0 or at least 10, and the number of
reports that disagree only when neither direction is a small cell. No text, note_id or subject_id is printed.
Exact numbers go to a local JSON in the processed folder, which must not be shared.

Usage (activated .venv, repository root, a few minutes):
    python tools/c3_weak_struct_check.py [--text-rule R1] [--max-batches N]
"""

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

from addenda.sections import CORE_SECTIONS, HEADER_RE, canonical_section, sections_present
from addenda.small_cells import MIN_CELL, SUPPRESSED, suppress

TOOL_VERSION = "0.1.0"
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "08_text_features.py"

# Per-section labels of EDA 6.4b (the five core sections), copied verbatim.
EDA_CORE_LABELS = {
    "impression": r"IMPRESSIONS?|CONCLUSION",
    "findings": r"FINDINGS?",
    "indication_history": (
        r"INDICATION|CLINICAL INDICATION|HISTORY|CLINICAL HISTORY|CLINICAL INFORMATION|REASON FOR EXAM(?:INATION)?"
    ),
    "comparison": r"COMPARISONS?",
    "technique": r"TECHNIQUE",
}
EDA_PATTERNS = {
    name: re.compile(r"^[ \t]*(?:" + labels + r")[ \t]*:", re.MULTILINE) for name, labels in EDA_CORE_LABELS.items()
}
if tuple(EDA_PATTERNS) != tuple(CORE_SECTIONS):
    raise RuntimeError("The core sections of the EDA and of the pipeline must be the same five, in the same order.")

EDA_WEAK_STRUCT = 65_455           # EDA 6.4c: train reports, addendum-only ones excluded
PIPELINE_WEAK_STRUCT = 65_444      # first full run of 08_text_features.py (R1), same scope
MAX_CORE_FOR_WEAK = 1
_REPEATED_SPACES = re.compile(r"\s{2,}")


def pipeline_core(text: str) -> frozenset:
    """Core sections found by the pipeline (header segmentation of addenda.sections)."""
    return frozenset(sections_present(text).intersection(CORE_SECTIONS))


def eda_core(text: str) -> frozenset:
    """Core sections found by the EDA 6.4b patterns."""
    return frozenset(name for name, pattern in EDA_PATTERNS.items() if pattern.search(text))


def has_repeated_spaces(text: str, section: str) -> bool:
    """True if a header that the pipeline maps to ``section`` has repeated white space inside its label."""
    for match in HEADER_RE.finditer(text):
        raw = match.group(1).strip()
        if canonical_section(raw) == section and _REPEATED_SPACES.search(raw):
            return True
    return False


@dataclass
class Tally:
    """Counts only; nothing of the texts is kept."""

    reports: int = 0
    weak_pipeline: int = 0
    weak_eda: int = 0
    weak_only_pipeline: int = 0          # weak by the pipeline, not weak by the EDA patterns
    weak_only_eda: int = 0               # weak by the EDA patterns, not weak by the pipeline
    found_only_by_pipeline: dict = field(default_factory=lambda: {"repeated_spaces_in_label": 0, "other": 0})
    found_only_by_eda: int = 0           # occurrences (report x section)
    sections_found_only_by_pipeline: dict = field(default_factory=lambda: {s: 0 for s in CORE_SECTIONS})
    sections_found_only_by_eda: dict = field(default_factory=lambda: {s: 0 for s in CORE_SECTIONS})

    def add(self, text: str) -> None:
        ours, theirs = pipeline_core(text), eda_core(text)
        weak_ours, weak_theirs = len(ours) <= MAX_CORE_FOR_WEAK, len(theirs) <= MAX_CORE_FOR_WEAK
        self.reports += 1
        self.weak_pipeline += weak_ours
        self.weak_eda += weak_theirs
        self.weak_only_pipeline += weak_ours and not weak_theirs
        self.weak_only_eda += weak_theirs and not weak_ours
        for section in ours - theirs:
            cause = "repeated_spaces_in_label" if has_repeated_spaces(text, section) else "other"
            self.found_only_by_pipeline[cause] += 1
            self.sections_found_only_by_pipeline[section] += 1
        for section in theirs - ours:
            self.found_only_by_eda += 1
            self.sections_found_only_by_eda[section] += 1


def shown_difference(difference: int):
    """A net difference of two large counts: shown if it is 0 or at least 10 in size (else it could be a small cell)."""
    if difference == 0 or abs(difference) >= MIN_CELL:
        return difference
    return f"fewer than {MIN_CELL} (size not shown)"


def shown_disagreement(only_pipeline: int, only_eda: int):
    """Reports that disagree on weak_struct: shown if both directions are 0 or at least 10 (and then as a sum)."""
    if only_pipeline == 0 and only_eda == 0:
        return 0
    if only_pipeline >= MIN_CELL and only_eda >= MIN_CELL:
        return only_pipeline + only_eda
    return "not shown (one direction has fewer than 10 reports)"


def shareable(tally: Tally) -> dict:
    """What may be printed or pasted: large counts, "<10" for 1 to 9, no total of hidden cells."""
    return {
        "tool_version": TOOL_VERSION,
        "reports_in_scope": tally.reports,
        "weak_struct_pipeline_C3_v1": tally.weak_pipeline,
        "weak_struct_pipeline_equals_the_run_of_script_08": tally.weak_pipeline == PIPELINE_WEAK_STRUCT,
        "weak_struct_EDA_6_4b_patterns_on_the_same_texts": (
            tally.weak_eda if tally.weak_eda == tally.weak_pipeline or abs(tally.weak_eda - tally.weak_pipeline) >= MIN_CELL
            else SUPPRESSED + " from the pipeline value (size not shown)"
        ),
        "weak_struct_value_in_the_EDA_notebook": EDA_WEAK_STRUCT,
        "net_difference_EDA_patterns_minus_pipeline": shown_difference(tally.weak_eda - tally.weak_pipeline),
        "reports_where_the_two_definitions_disagree": shown_disagreement(tally.weak_only_pipeline, tally.weak_only_eda),
        "core_section_found_by_the_pipeline_only": {
            "label_has_repeated_spaces": suppress(tally.found_only_by_pipeline["repeated_spaces_in_label"]),
            "other_reason": suppress(tally.found_only_by_pipeline["other"]),
        },
        "core_section_found_by_the_EDA_patterns_only": suppress(tally.found_only_by_eda),
    }


def load_script():
    """The text-feature script, so that the scope and the metadata come from exactly the same code."""
    spec = importlib.util.spec_from_file_location("text_features_script_for_weak_struct_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan(processed: Path, rule: str = "R1", batch_size: int = 50_000, max_batches: int = 0, log=print) -> Tally:
    """Train reports (addendum-only ones excluded) of the cleaned-text sidecar of one rule."""
    script = load_script()
    sidecar = processed / ("text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet")
    if not sidecar.is_file():
        raise SystemExit(f"{sidecar.name} not found in {processed}")
    ids = pq.read_table(sidecar, columns=["note_id", "addendum_only_report"]).to_pandas()
    if max_batches:
        ids = ids.iloc[: max_batches * batch_size].reset_index(drop=True)
    info = script.read_metadata(processed, ids["note_id"], complete=max_batches == 0)
    in_scope = (info["split"].to_numpy() == "train") & (ids["addendum_only_report"].to_numpy() == 0)
    note_ids = ids["note_id"].to_numpy()
    log(f"Reports in scope (train, addendum-only excluded): {int(in_scope.sum()):,} of {len(ids):,}")
    tally = Tally()
    offset = 0
    for number, batch in enumerate(pq.ParquetFile(sidecar).iter_batches(batch_size=batch_size, columns=["note_id", "text_clean"]), 1):
        if max_batches and number > max_batches:
            break
        frame = batch.to_pandas()
        size = len(frame)
        if not (frame["note_id"].to_numpy() == note_ids[offset: offset + size]).all():
            raise SystemExit("The order of the reports changed between the two readings of the file.")
        for text, wanted in zip(frame["text_clean"], in_scope[offset: offset + size]):
            if wanted:
                tally.add(text)
        offset += size
        if number % 5 == 0:
            log(f"  {offset:,} reports read ...")
    if offset != len(ids):
        raise SystemExit("Not all reports of the file were read.")
    if tally.reports != int(in_scope.sum()):
        raise SystemExit("The number of reports analysed is not the number in scope.")
    return tally


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--text-rule", default="R1", choices=["R1", "R2"])
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--max-batches", type=int, default=0, help="smoke test: read only this many batches")
    args = parser.parse_args(argv)

    from addenda.config import load_config      # local settings; imported here so the module imports without them

    processed = Path(load_config().processed)
    tally = scan(processed, args.text_rule, args.batch_size, args.max_batches)
    name = f"c3_weak_struct_check_{args.text_rule}{'_smoke' if args.max_batches else ''}_exact_local_only.json"
    exact = {
        **shareable(tally),
        "exact_local_only": {
            "weak_only_pipeline": tally.weak_only_pipeline,
            "weak_only_eda": tally.weak_only_eda,
            "weak_eda": tally.weak_eda,
            "found_only_by_pipeline": tally.found_only_by_pipeline,
            "found_only_by_eda": tally.found_only_by_eda,
            "sections_found_only_by_pipeline": tally.sections_found_only_by_pipeline,
            "sections_found_only_by_eda": tally.sections_found_only_by_eda,
        },
    }
    (processed / name).write_text(json.dumps(exact, indent=1, sort_keys=True), encoding="utf-8")
    print("\n########## COLA ISTO NO CHAT (so agregados) ##########")
    print(json.dumps(shareable(tally), indent=1))
    print("########## FIM ##########")
    print(f"\n(os numeros exatos ficam so no teu computador: {name}; nao partilhes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
