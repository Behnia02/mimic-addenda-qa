"""Synthetic tests for BCR-1 language recoding."""

import ast
from pathlib import Path

import pandas as pd
import pytest


BUILD_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "01_build_dataset.py"
)


def load_recode():
    """Load only the recoding functions, without running the build."""
    source = ast.parse(BUILD_SCRIPT.read_text())

    functions = [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"clean_str", "recode_language_group"}
    ]

    namespace = {"pd": pd}

    # The selected functions use numpy for the recoding.
    import numpy as np

    namespace["np"] = np

    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, str(BUILD_SCRIPT), "exec"), namespace)

    return namespace["recode_language_group"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ENGLISH", "english"),
        (" english ", "english"),
        ("?", "unknown"),
        (" ? ", "unknown"),
        (None, "missing"),
        ("", "missing"),
        ("SPANISH", "non_english"),
    ],
)
def test_language_recode(value, expected):
    result = load_recode()(pd.Series([value], dtype="string"))
    assert result.iloc[0] == expected


def test_language_recode_preserves_index():
    values = pd.Series(
        ["ENGLISH", "?", None],
        index=[10, 20, 30],
        dtype="string",
    )

    result = load_recode()(values)

    assert result.index.equals(values.index)
    assert result.tolist() == ["english", "unknown", "missing"]


# --- BCR-1 completion: end-to-end behaviour in add_derived and summary helper ---

def load_build_namespace():
    """Load the pure helpers of the build script (no data access, no main())."""
    import numpy as np

    source = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    wanted_functions = {
        "clean_str", "recode_language_group", "suppress", "suppress_category_counts",
        "calculate_age_at_report", "approx_exam_year", "add_derived",
    }
    wanted_variables = {"MIN_CELL", "LANGUAGE_GROUPS", "AGE_CAP", "SHORT_REPORT_WORDS"}
    nodes = [
        node for node in source.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted_functions)
        or (isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted_variables for t in node.targets))
    ]
    namespace = {"pd": pd, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace


def test_question_mark_is_unknown_for_linked_stay_and_no_admission_otherwise():
    ns = load_build_namespace()
    chunk = pd.DataFrame({
        "charttime": ["2150-01-01 10:00:00"] * 3,
        "anchor_age": [50, 50, 50],
        "anchor_year": [2150, 2150, 2150],
        "anchor_year_group": ["2014 - 2016"] * 3,
        "hadm_id": ["h1", "h2", None],
        "admittime": pd.to_datetime(["2150-01-01"] * 3),
        "dischtime": pd.to_datetime(["2150-01-05"] * 3),
        "edregtime": pd.to_datetime([None] * 3),
        "edouttime": pd.to_datetime([None] * 3),
        "admission_type_group": ["x", "x", "x"],
        "admission_location": ["x", "x", "x"],
        "insurance": ["x", "x", "x"],
        "marital_status": ["x", "x", "x"],
        "race_group": ["x", "x", "x"],
        "language": ["?", "SPANISH", "?"],
        "text": ["a b c"] * 3,
    })
    chunk["language_group"] = ns["recode_language_group"](chunk["language"])
    out = ns["add_derived"](chunk)
    assert out["language_group"].tolist() == ["unknown", "non_english", "no_admission"]


def test_category_suppression_hides_two_smallest_when_one_is_small():
    ns = load_build_namespace()
    out = ns["suppress_category_counts"](
        {"english": 1000, "non_english": 500, "unknown": 4, "missing": 30, "no_admission": 900})
    assert out["unknown"] == "<10"
    assert out["missing"] == "<10"          # complementary cell
    assert out["english"] == "1000"
    assert sum(v == "<10" for v in out.values()) == 2


def test_category_suppression_leaves_large_and_zero_cells_alone():
    ns = load_build_namespace()
    out = ns["suppress_category_counts"](
        {"english": 1000, "non_english": 500, "unknown": 40, "missing": 0, "no_admission": 900})
    assert out == {"english": "1000", "missing": "0", "no_admission": "900",
                   "non_english": "500", "unknown": "40"}