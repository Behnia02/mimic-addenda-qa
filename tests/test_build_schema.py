"""Regression checks for BCR-2 canonical build/audit schema."""

import ast
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OBSOLETE = {
    "inline_addendum_section",
    "addendum_mention",
    "possible_inline_addendum",
    "addendum_header_at_start",
}


def extract(path, functions, variables):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in functions
        ) or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in variables
                for target in node.targets
            )
        )
    ]
    namespace = {"pd": pd}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_revised_build_schema_and_audit():
    build = extract(
        ROOT / "scripts/01_build_dataset.py",
        {"coerce_output_dtypes"},
        {"OUTPUT_COLUMNS", "STRING_COLUMNS", "INT_FILL_COLUMNS"},
    )
    audit = extract(
        ROOT / "scripts/02_audit_and_split.py",
        {"run_audit"},
        {"REQUIRED_COLUMNS"},
    )

    columns = build["OUTPUT_COLUMNS"]
    assert len(columns) == len(set(columns)) == 54
    assert not OBSOLETE.intersection(columns)
    assert set(audit["REQUIRED_COLUMNS"]).issubset(columns)

    rows = [
        {
            "note_id": "synthetic_001",
            "subject_id": "synthetic_patient_001",
            "hadm_id": None,
            "charttime": "2020-01-01",
            "text": "A short synthetic report.",
            "has_addendum": 0,
            "addendum_pathology_correlation": 0,
            "has_unplanned_addendum": 0,
            "n_addenda": 0,
            "has_exam_name": 0,
            "n_exam_lines": 0,
            "n_regular_exam_lines": 0,
            "n_exam_codes_unique": 0,
            "n_cpt_code_rows": 0,
            "has_cpt": 0,
            "has_hadm_id": 0,
            "short_report": 1,
            "text_n_words": 4,
            "text_n_chars": 25,
            "age_at_report": 50,
            "years_from_anchor": 2,
            "approx_exam_year": 2015,
            "exam_hour": 10,
            "exam_weekday": 2,
        },
        {
            "note_id": "synthetic_002",
            "subject_id": "synthetic_patient_002",
            "hadm_id": "synthetic_hadm_002",
            "charttime": "2020-01-02",
            "text": "Another synthetic report.",
            "has_addendum": 1,
            "addendum_pathology_correlation": 1,
            "has_unplanned_addendum": 0,
            "n_addenda": 1,
            "has_exam_name": 1,
            "main_exam_name": "CHEST",
            "modality_group": "xray",
            "n_exam_lines": 1,
            "n_regular_exam_lines": 1,
            "n_exam_codes_unique": 1,
            "n_cpt_code_rows": 0,
            "has_cpt": 0,
            "has_hadm_id": 1,
            "short_report": 1,
            "text_n_words": 3,
            "text_n_chars": 25,
            "age_at_report": 65,
            "years_from_anchor": 5,
            "approx_exam_year": 2018,
            "exam_hour": 14,
            "exam_weekday": 3,
        },
    ]

    frame = build["coerce_output_dtypes"](pd.DataFrame(rows))
    assert frame.columns.tolist() == columns
    assert not OBSOLETE.intersection(frame.columns)

    expected = {"dataset": {"eligible_rows": 2, "positives": 1}}
    checks = audit["run_audit"](frame, expected)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}

    invalid = frame.copy()
    invalid.loc[0, "has_addendum"] = 1
    invalid_checks = audit["run_audit"](invalid, expected)
    assert not invalid_checks["outcome_matches_n_addenda"]
    assert not invalid_checks["positive_count_matches_build_summary"]


    inconsistent = frame.copy()
    inconsistent.loc[0, "addendum_pathology_correlation"] = 1   # type A without an addendum
    bad = audit["run_audit"](inconsistent, expected)
    assert not bad["type_a_only_on_reports_with_addendum"]
    assert not bad["unplanned_equals_addendum_minus_type_a"]
