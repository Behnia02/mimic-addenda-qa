"""Tests for tools/guard.py — uses only synthetic strings, no MIMIC data."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import guard  # noqa: E402

FAKE_ID = "1234" + "5678" + "-RR-" + "12"  # assembled so this file has no literal ID


def test_blocks_data_extensions():
    assert guard.check_file("notes.csv")
    assert guard.check_file("radiology.csv.gz")
    assert guard.check_file("features.parquet")
    assert guard.check_file("model.safetensors")


def test_aggregate_csv_in_results_tables_is_not_blocked_by_extension():
    problems = guard.check_file("results/tables/does_not_exist.csv")
    assert not any("blocked" in p for p in problems)


def test_report_text_detected():
    text = "EXAMINATION: CHEST (PA AND LAT)\nIMPRESSION: No acute process."
    assert len(guard.scan_text(text, "x.md")) == 2


def test_deid_placeholder_detected_but_markdown_rule_is_not():
    assert guard.scan_text("Findings discussed with Dr. ___ at 10am.", "x.md")
    assert not guard.scan_text("___", "x.md")


def test_note_id_detected():
    assert guard.scan_text(f"see {FAKE_ID}", "x.md")


def test_allow_token_skips_line():
    assert not guard.scan_text("IMPRESSION: pattern used in parser  # guard:allow", "x.py")


def test_notebook_with_outputs_blocked():
    nb = {"cells": [{"cell_type": "code", "source": ["1+1"], "execution_count": 1,
                     "outputs": [{"output_type": "execute_result", "data": {"text/plain": "2"}}]}]}
    assert guard.check_notebook("a.ipynb", json.dumps(nb).encode())


def test_clean_notebook_passes():
    nb = {"cells": [{"cell_type": "code", "source": ["df.shape"], "execution_count": None,
                     "outputs": []}]}
    assert not guard.check_notebook("a.ipynb", json.dumps(nb).encode())


def test_long_free_text_in_results_blocked():
    csv_text = "modality,n\nCT," + "x" * 300 + "\n"
    assert guard.check_results_table("results/tables/t.csv", csv_text)

def test_long_regex_under_named_key_passes():
    obj = {"settings": {"s12_mask_pattern": "(?:a|b)" * 60}}
    assert not guard.check_results_table("results/models/s.json", json.dumps(obj))


def test_long_string_under_other_key_still_blocked():
    obj = {"settings": {"note": "x" * 300}, "rows": [{"s12_mask_pattern": "short"}, "y" * 300]}
    assert guard.check_results_table("results/models/s.json", json.dumps(obj))

