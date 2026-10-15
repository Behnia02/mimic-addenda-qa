"""Synthetic tests for BCR-3: type-A flag read from addendum text in the build (no real data)."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from addenda.outcomes import pathology_correlation, unplanned_addendum

BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "01_build_dataset.py"


def load_flag_reader(radiology_path, chunk_size=2):
    """Load read_addendum_outcome_flags() without running the build."""
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef)
             and n.name in {"clean_str", "read_addendum_outcome_flags"}]
    namespace = {
        "pd": pd,
        "pathology_correlation": pathology_correlation,
        "RADIOLOGY": radiology_path,
        "CHUNK_SIZE": chunk_size,
        "DEBUG_MAX_CHUNKS": 0,
        "log": lambda message: None,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace["read_addendum_outcome_flags"]


@pytest.fixture
def radiology(tmp_path):
    rows = [
        ("P1", "S1", "RR", "Chest report."),
        ("A1", "S1", "AR", "Concordant with pathology."),
        ("P2", "S2", "RR", "Breast report."),
        ("A2", "S2", "AR", "Clarified the laterality."),
        ("P3", "S3", "RR", "Another report."),
        ("A3", "S3", "AR", "Pathology from the biopsy was benign."),
        ("A9", "S9", "AR", "Concordant (orphan addendum, not a validated link)."),
        ("P4", "S4", "RR", "Concordant with pathology (RR text must be ignored)."),
    ]
    path = tmp_path / "radiology.csv"
    pd.DataFrame(rows, columns=["note_id", "subject_id", "note_type", "text"]).to_csv(path, index=False)
    return path


def test_flags_are_keyed_by_parent_and_contain_no_text(radiology):
    valid = pd.DataFrame({"parent_id": ["P1", "P2", "P3"], "addendum_id": ["A1", "A2", "A3"]})
    flags, stats = load_flag_reader(radiology)(valid)

    assert list(flags.columns) == ["note_id", "addendum_pathology_correlation"]
    assert flags.set_index("note_id")["addendum_pathology_correlation"].to_dict() == {"P1": 1, "P2": 0, "P3": 1}
    assert str(flags["addendum_pathology_correlation"].dtype) == "int8"
    assert stats == {"addendum_text_found": 3, "addendum_text_blank": 0, "type_a_flagged": 2}


def test_orphan_addenda_and_rr_text_do_not_count(radiology):
    valid = pd.DataFrame({"parent_id": ["P2"], "addendum_id": ["A2"]})
    flags, stats = load_flag_reader(radiology)(valid)
    assert flags["note_id"].tolist() == ["P2"]
    assert stats["type_a_flagged"] == 0


def test_blank_addendum_text_is_counted(tmp_path):
    path = tmp_path / "radiology.csv"
    pd.DataFrame([("P1", "RR", "Report."), ("A1", "AR", "   ")],
                 columns=["note_id", "note_type", "text"]).assign(subject_id="S1").to_csv(path, index=False)
    valid = pd.DataFrame({"parent_id": ["P1"], "addendum_id": ["A1"]})
    flags, stats = load_flag_reader(path)(valid)
    assert stats["addendum_text_blank"] == 1
    assert flags["addendum_pathology_correlation"].tolist() == [0]


def test_unplanned_is_addendum_minus_type_a():
    has_addendum = pd.Series([1, 1, 0, 1], dtype="int8")
    type_a = pd.Series([1, 0, 0, 0], dtype="int8")
    assert unplanned_addendum(has_addendum, type_a).tolist() == [0, 1, 0, 1]
