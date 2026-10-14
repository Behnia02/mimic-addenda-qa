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