"""Synthetic tests for BCR-6: approx_exam_year uses the midpoint of the anchor window."""

import ast
from pathlib import Path

import pandas as pd

BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "01_build_dataset.py"


def load_function():
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "approx_exam_year"]
    namespace = {"pd": pd}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace["approx_exam_year"]


def test_midpoint_of_three_year_window():
    group = pd.Series(["2008 - 2010", "2014 - 2016", "2017 - 2019"], dtype="string")
    years = pd.Series([0, 3, -2], dtype="Int16")
    # midpoints 2009 / 2015 / 2018, then + years from anchor
    assert load_function()(group, years).tolist() == [2009, 2018, 2016]


def test_missing_group_or_years_gives_missing():
    group = pd.Series(["2011 - 2013", None, "2011 - 2013"], dtype="string")
    years = pd.Series([1, 1, None], dtype="Int16")
    result = load_function()(group, years)
    assert result.tolist()[0] == 2013
    assert result.isna().tolist() == [False, True, True]
    assert str(result.dtype) == "Int16"
