"""Synthetic tests for the coarse exam periods (outline M10, BCR-6). No MIMIC data is used.

The tests lock three things: the bins themselves, their alignment with the anchor windows (so the
midpoint rule of the build and the bins cannot drift apart), and that the audit script and the EDA
notebooks use this module instead of their own bins.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from addenda.periods import EXAM_PERIOD_LABELS, EXAM_PERIOD_UPPER_EDGES, exam_period

ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = ROOT / "scripts" / "01_build_dataset.py"
AUDIT_SCRIPT = ROOT / "scripts" / "02_audit_and_split.py"
EDA_NOTEBOOKS = [
    ROOT / "notebooks" / "exploration" / "03_eda_B.ipynb",
    ROOT / "notebooks" / "exploration" / "03_eda_Combination.ipynb",
]

# The windows MIMIC-IV uses for anchor_year_group.
ANCHOR_WINDOWS = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019"]


def build_approx_exam_year():
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "approx_exam_year"]
    namespace = {"pd": pd}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace["approx_exam_year"]


def as_list(series):
    return [None if pd.isna(value) else str(value) for value in series]


# --- the bins -------------------------------------------------------------------------------


def test_labels_and_edges_fit_together():
    assert len(EXAM_PERIOD_LABELS) == len(EXAM_PERIOD_UPPER_EDGES) + 1
    assert list(EXAM_PERIOD_UPPER_EDGES) == sorted(set(EXAM_PERIOD_UPPER_EDGES))


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (2005, "<=2010"), (2010, "<=2010"),
        (2011, "2011-2013"), (2013, "2011-2013"),
        (2014, "2014-2016"), (2016, "2014-2016"),
        (2017, "2017-2019"), (2019, "2017-2019"),
        (2020, ">=2020"), (2021, ">=2020"),
    ],
)
def test_bin_boundaries(year, expected):
    assert as_list(exam_period(pd.Series([year], dtype="Int16"))) == [expected]


def test_result_is_ordered_and_keeps_index_and_missing():
    values = pd.Series([2015, None, 2009], index=[7, 8, 9], dtype="Int16")
    result = exam_period(values)
    assert result.index.tolist() == [7, 8, 9]
    assert as_list(result) == ["2014-2016", None, "<=2010"]
    assert list(result.cat.categories) == list(EXAM_PERIOD_LABELS)
    assert result.cat.ordered


@pytest.mark.parametrize("bad", [0, -5, 3001])
def test_invalid_year_raises(bad):
    with pytest.raises(ValueError):
        exam_period(pd.Series([2012, bad], dtype="Int32"))


def test_same_result_as_the_expression_used_in_the_audit_script_before_M10():
    """The refactoring must not change a single period assignment (split_summary.json stays identical)."""
    years = pd.Series(list(range(1990, 2031)) + [None] * 3, dtype="Int16")
    before = pd.cut(
        years.astype("float"),
        bins=[0, 2010, 2013, 2016, 2019, 3000],
        labels=["<=2010", "2011-2013", "2014-2016", "2017-2019", ">=2020"],
    )
    assert as_list(exam_period(years)) == as_list(before)


# --- alignment with the anchor windows and the midpoint rule of the build -------------------------


@pytest.mark.parametrize("window", ANCHOR_WINDOWS)
def test_report_at_the_anchor_year_falls_in_its_own_window_bin(window):
    """years_from_anchor = 0 -> the midpoint of the window -> the bin that carries the window's years."""
    year = build_approx_exam_year()(pd.Series([window], dtype="string"), pd.Series([0], dtype="Int16"))
    label = as_list(exam_period(year))[0]
    start, end = window.split(" - ")
    assert label == (f"{start}-{end}" if int(start) > 2008 else "<=2010")


def test_estimate_is_at_most_one_year_from_the_true_year():
    """True anchor year can be any year of the window; the midpoint is never more than 1 year away."""
    approx = build_approx_exam_year()
    for window in ANCHOR_WINDOWS:
        start, end = (int(part) for part in window.split(" - "))
        assert end - start == 2                                   # windows have 3 years
        for true_anchor in range(start, end + 1):
            for years_from_anchor in (-2, 0, 3):
                true_year = true_anchor + years_from_anchor
                estimate = int(approx(pd.Series([window], dtype="string"),
                                      pd.Series([years_from_anchor], dtype="Int16")).iloc[0])
                assert abs(estimate - true_year) <= 1


def test_old_eda_bins_were_this_set_shifted_by_one_year():
    """Documents why the two sets differed: the old EDA edges (2009, 2012, 2015) are ours minus one year."""
    old_eda_edges = (2009, 2012, 2015)
    assert tuple(edge - 1 for edge in EXAM_PERIOD_UPPER_EDGES[:3]) == old_eda_edges


# --- one definition for everybody --------------------------------------------------------------


def test_audit_script_uses_the_shared_bins():
    tree = ast.parse(AUDIT_SCRIPT.read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module == "addenda.periods" for alias in node.names}
    called = {node.func.id for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "exam_period" in imported and "exam_period" in called
    own_bins = [node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "cut"
                and "approx_exam_year" in ast.unparse(node)]
    assert not own_bins, "02_audit_and_split.py defines its own period bins"


@pytest.mark.parametrize("path", EDA_NOTEBOOKS, ids=lambda p: p.name)
def test_eda_notebooks_use_the_shared_bins(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert "from addenda.periods import exam_period" in code
    assert 'exam_period(train["approx_exam_year"])' in code
    assert '"<=2009"' not in code and "2009, 2012, 2015" not in code, "old EDA period bins are still defined"


def test_midpoint_is_start_year_plus_one_so_old_and_new_bins_select_the_same_reports():
    """For 3-year windows the midpoint rule moves every report up by exactly one year (BCR-6).

    So the old EDA bins on the start-year values and the project bins on the midpoint values select the
    same reports (the two highest bins are merged in the old set). This is why the EDA period results
    keep their values under labels shifted by one year.
    """
    approx = build_approx_exam_year()
    pairs = [(window, years) for window in ANCHOR_WINDOWS for years in range(-3, 17)]
    windows = pd.Series([w for w, _ in pairs], dtype="string")
    years_from_anchor = pd.Series([y for _, y in pairs], dtype="Int16")
    midpoint = approx(windows, years_from_anchor).astype("float")
    start_year_rule = pd.to_numeric(windows.str.slice(0, 4)).astype("float") + years_from_anchor.astype("float")
    assert (midpoint == start_year_rule + 1).all()

    old_bins = pd.cut(start_year_rule, bins=[-np.inf, 2009, 2012, 2015, np.inf], labels=["a", "b", "c", "d"])
    new_labels = exam_period(midpoint).astype(str)
    expected = {"a": {"<=2010"}, "b": {"2011-2013"}, "c": {"2014-2016"}, "d": {"2017-2019", ">=2020"}}
    for old_label, allowed in expected.items():
        used = set(new_labels[old_bins == old_label])
        assert used and used <= allowed
