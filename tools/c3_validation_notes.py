"""Counts the words of the reader's notes in the manual C3 validation, and tests the acceptance rule under the stricter reading.

This is an additional, exploratory analysis. It is run after `c3_validation_sample.py analyse`; it does not replace it and does
not change the acceptance rule (decision record C3, section 10). It uses the random sample of reader 1 only.

What it does
  1. For each word of the fixed note vocabulary (decision record C3, section 10.1) it counts the random-sample reports whose note
     contains the word, and how many of them were answered "no" on each question.
  2. It counts the reports answered "no" on the findings question whose note has none of the words. Their review ids go to the
     local file only, so that the reader can look at them again.
  3. Stricter reading (the wording of the first guide: an exam title that introduces the findings is the findings header, so the
     headers answer is "no"). Every report whose note contains "title as findings" is counted as "no" on the headers question and
     the acceptance statement for the headers question is recomputed. This is a sensitivity analysis, not the rule.

Privacy
  Notes are never printed or written: only counts of vocabulary words. A count between 1 and 9 is shown as "<10" (project rule,
  `addenda.small_cells`). Exact counts and the review ids go to a local file in the processed folder (not in the repository).

Usage (inside the activated .venv, repository root)
    python tools/c3_validation_notes.py --reader1 ~/Downloads/c3_review_reader1_<id>.csv [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

TOOL_VERSION = "0.1.0"
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import c3_validation_sample as V  # noqa: E402
from addenda.small_cells import suppress, wilson_interval  # noqa: E402

# word -> spellings that count as that word (after lower-casing, hyphens and underscores read as spaces)
VOCABULARY: dict[str, tuple[str, ...]] = {
    "sub header": ("sub header", "subheader", "sub heading", "subheading"),
    "variant name": ("variant name",),
    "title as findings": ("title as findings",),
    "long label": ("long label",),
    "lower case": ("lower case", "lowercase"),
    "no colon": ("no colon",),
    "combined label": ("combined label",),
    "synonym label": ("synonym label",),
    "inline comparison": ("inline comparison",),
    "assumed": ("assumed",),
}
STRICT_WORD = "title as findings"
LOCAL_FILE = "c3_validation_notes_exact_local.json"
QUESTIONS = tuple(V.QUESTIONS)


def normalise(note: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[-_]", " ", (note or "").lower())).strip()


def words_in(note: str) -> set[str]:
    """The vocabulary words contained in a note."""
    text = normalise(note)
    squeezed = text.replace(" ", "")
    found = set()
    for word, spellings in VOCABULARY.items():
        for spelling in spellings:
            if spelling in text or spelling.replace(" ", "") in squeezed:
                found.add(word)
                break
    return found


def read_notes(path: Path, key: dict) -> dict[str, str]:
    """Notes by review id, from a file that `read_ratings` has already accepted."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["review_id"]: row.get("notes") or "" for row in rows if row["review_id"] in key["items"]}


def analyse_notes(key: dict, ratings: dict[str, dict[str, str]], notes: dict[str, str]) -> tuple[dict, dict]:
    """(safe summary with hidden small cells, exact numbers and review ids). Random sample only."""
    random_ids = sorted(r for r, info in key["items"].items() if info["stratum"] == "random")
    found = {r: words_in(notes.get(r, "")) for r in random_ids}

    def count(condition) -> int:
        return sum(1 for r in random_ids if condition(r))

    per_word_exact, per_word_safe = {}, {}
    for word in VOCABULARY:
        row = {"reports": count(lambda r: word in found[r])}
        for question in QUESTIONS:
            row[f"{question}_no"] = count(lambda r: word in found[r] and ratings[r].get(question) == "no")
        per_word_exact[word] = row
        per_word_safe[word] = {name: suppress(value) for name, value in row.items()}

    findings_no = [r for r in random_ids if ratings[r].get("findings_ok") == "no"]
    unexplained = [r for r in findings_no if not found[r]]
    n_with_note = count(lambda r: bool(normalise(notes.get(r, ""))))

    tagged = [r for r in random_ids if STRICT_WORD in found[r]]
    n_headers = count(lambda r: ratings[r].get("headers_ok") in ("yes", "no"))
    yes_headers = count(lambda r: ratings[r].get("headers_ok") == "yes")
    strict_yes = count(lambda r: ratings[r].get("headers_ok") == "yes" and STRICT_WORD not in found[r])
    as_rated = bool(wilson_interval(yes_headers, n_headers)[0] >= V.ACCEPTANCE_THRESHOLD)
    strict = bool(wilson_interval(strict_yes, n_headers)[0] >= V.ACCEPTANCE_THRESHOLD)
    changed = yes_headers - strict_yes

    exact = {
        "note": "EXACT numbers and review ids. Local file: do not commit, do not paste into chats.",
        "n_random_reports": len(random_ids),
        "reports_with_a_note": n_with_note,
        "per_word": per_word_exact,
        "findings_no": {"reports": len(findings_no), "without_a_vocabulary_word": len(unexplained),
                        "review_ids_without_a_vocabulary_word": unexplained},
        "strict_reading": {"reports_with_the_word": len(tagged), "headers_yes_changed_to_no": changed,
                           "headers_rated": n_headers, "headers_yes_as_rated": yes_headers,
                           "headers_yes_strict": strict_yes, "rule_true_as_rated": as_rated, "rule_true_strict": strict},
    }
    safe = {
        "tool_version": TOOL_VERSION,
        "draw_id": key["draw_id"],
        "scope": "random sample of the manual C3 validation, reader 1; counts of words of the reader's notes, no note text",
        "counts_note": "a count between 1 and 9 is shown as '<10'",
        "n_random_reports": len(random_ids),
        "reports_with_a_note": suppress(n_with_note),
        "per_word": per_word_safe,
        "findings_no": {"reports": suppress(len(findings_no)), "without_a_vocabulary_word": suppress(len(unexplained))},
        "strict_reading_exploratory": {
            "description": "reports whose note says 'title as findings' counted as no on the headers question",
            "reports_with_the_word": suppress(len(tagged)),
            "headers_rule_true_as_rated": as_rated,
            "headers_rule_true_under_the_stricter_reading": strict,
            "status": "additional analysis after the result was known; not the acceptance rule",
        },
    }
    return safe, exact


def run_notes(processed: Path, reader1: Path, overwrite: bool = False, log=print) -> dict:
    key_path = processed / V.VIEW_DIR / V.KEY_FILE
    if not key_path.is_file():
        raise V.ToolError(f"{key_path} not found. Run the draw step first.")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    ratings = V.read_ratings(reader1, key, "reader1")                      # complete files only
    notes = read_notes(reader1, key)
    safe, exact = analyse_notes(key, ratings, notes)
    local = processed / V.VIEW_DIR / LOCAL_FILE
    V.write_json_atomic(exact, local, overwrite)
    log(f"Exact numbers and review ids: {local} (local only).")
    log(f"Random sample: {safe['n_random_reports']} reports; reports with a note: {safe['reports_with_a_note']}.")
    log("Reports per note word (any answer) / of them 'no' on headers, impression, findings, comparison:")
    for word, row in safe["per_word"].items():
        log(f"  {word:18} {row['reports']!s:>5} / {row['headers_ok_no']!s:>4} {row['impression_ok_no']!s:>4} "
            f"{row['findings_ok_no']!s:>4} {row['comparison_ok_no']!s:>4}")
    log(f"Findings answered 'no': {safe['findings_no']['reports']}; of them without any vocabulary word: "
        f"{safe['findings_no']['without_a_vocabulary_word']} (review ids in the local file).")
    strict = safe["strict_reading_exploratory"]
    log("Stricter reading (exploratory, after the result was known): reports with 'title as findings': "
        f"{strict['reports_with_the_word']}.")
    log(f"  Headers: lower end of the 95 % interval at least 0.90 as rated: {strict['headers_rule_true_as_rated']}; "
        f"under the stricter reading: {strict['headers_rule_true_under_the_stricter_reading']}.")
    return safe


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reader1", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config      # local settings; imported here so the module imports without them

    try:
        run_notes(Path(load_config().processed), args.reader1.expanduser(), args.overwrite)
    except (V.ToolError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
