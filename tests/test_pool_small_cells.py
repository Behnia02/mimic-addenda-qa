"""Synthetic tests: pooled breakdowns must not allow a small cell to be derived (build 1.1.6)."""

import ast
from itertools import product
from pathlib import Path

BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "01_build_dataset.py"


def load_pool():
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name == "pool_small_cells")
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in {"MIN_CELL", "POOLED_LABEL"}
                                                   for t in n.targets))]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace["pool_small_cells"], namespace["MIN_CELL"], namespace["POOLED_LABEL"]


def test_two_small_cells_that_sum_to_the_maximum_are_not_recoverable():
    pool, min_cell, label = load_pool()
    counts = {"intervention": 3617, "mammography": 1312, "mr": 15, "ultrasound": 27,
              "unknown": 292, "ct": 9, "other": 9}
    published, pooled = pool(counts)
    assert pooled == ["ct", "mr", "other", "ultrasound"]   # small cells + the two smallest other cells
    assert not {"ct", "other", "mr", "ultrasound"} & set(published)
    assert published[label] == "60"
    assert published["intervention"] == "3617"


def test_all_published_cells_are_at_least_min_cell():
    pool, min_cell, label = load_pool()
    published, _ = pool({"a": 3, "b": 5, "c": 12, "d": 400, "e": 900})
    assert all(int(v) >= min_cell for v in published.values() if not v.startswith("<"))


def test_no_small_cells_means_nothing_is_pooled():
    pool, _, label = load_pool()
    published, pooled = pool({"a": 10, "b": 400})
    assert pooled == [] and label not in published and published == {"a": "10", "b": "400"}


def test_one_small_cell_is_pooled_with_the_two_smallest_other_cells():
    pool, _, label = load_pool()
    published, pooled = pool({"a": 4, "b": 25, "c": 400, "d": 900})
    assert pooled == ["a", "b", "c"] and published == {"d": "900", label: "429"}


def test_only_small_cells_with_small_sum_is_hidden():
    pool, _, label = load_pool()
    published, pooled = pool({"a": 2, "b": 3})
    assert published == {label: "<10"} and pooled == ["a", "b"]


def test_pooled_group_always_contains_a_cell_of_at_least_min_cell_when_one_exists():
    """The pooled sum then contains two unknown values >= 10, so small cells cannot be solved for."""
    pool, min_cell, label = load_pool()
    for ct, other in product(range(1, 10), repeat=2):
        counts = {"big": 500, "mid": 40, "mr": 15, "ct": ct, "other": other}
        published, pooled = pool(counts)
        assert sum(counts[k] >= min_cell for k in pooled) == 2
        assert not {"ct", "other"} & set(published)
        assert all(int(v) >= min_cell for v in published.values())
