"""Synthetic tests for the small-cell helpers (outline M1). No MIMIC data is used."""

import ast
import math
import random
from itertools import product
from pathlib import Path

import pytest

from addenda import small_cells as C

BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "01_build_dataset.py"


def build_pool():
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name == "pool_small_cells")
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in {"MIN_CELL", "POOLED_LABEL"}
                                                   for t in n.targets))]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace["pool_small_cells"], namespace["MIN_CELL"], namespace["POOLED_LABEL"]


def test_constants_equal_the_build_constants():
    _, min_cell, label = build_pool()
    assert C.MIN_CELL == min_cell and C.POOLED_LABEL == label and C.SUPPRESSED == f"<{min_cell}"


def test_pool_gives_the_same_result_as_the_build_script_on_random_breakdowns():
    build, _, _ = build_pool()
    rng = random.Random(1)
    for _ in range(2000):
        counts = {f"c{i}": rng.choice([0, 1, 3, 9, 10, 11, 25, 400, 90000]) for i in range(rng.randint(1, 8))}
        mine, mine_pooled = C.pool_small_cells(counts)
        theirs, theirs_pooled = build(counts)
        assert mine_pooled == theirs_pooled
        assert {k: str(v) for k, v in mine.items()} == theirs


def test_suppress_hides_one_to_nine_only():
    assert [C.suppress(n) for n in (0, 1, 9, 10, 11)] == [0, "<10", "<10", 10, 11]


def test_flag_count_hides_when_either_side_is_small():
    assert C.flag_count(0, 500) == 0
    assert C.flag_count(500, 500) == 500
    assert C.flag_count(4, 500) == "<10"
    assert C.flag_count(495, 500) == "<10"          # the 'no' side is 5: showing 495 would reveal it
    assert C.flag_count(10, 500) == 10 and C.flag_count(490, 500) == 490


def test_flag_count_rejects_impossible_counts():
    for ones, total in [(-1, 10), (11, 10)]:
        with pytest.raises(ValueError):
            C.flag_count(ones, total)


def test_pooled_group_hides_small_cells_behind_two_unknown_cells_of_at_least_ten():
    for a, b in product(range(0, 12), repeat=2):
        counts = {"big": 5000, "mid": 40, "a": a, "b": b}
        published, pooled = C.pool_small_cells(counts)
        assert all(v >= C.MIN_CELL for v in published.values() if isinstance(v, int))
        if any(0 < v < C.MIN_CELL for v in (a, b)):
            assert sum(counts[k] >= C.MIN_CELL for k in pooled) == 2
            assert not ({"a", "b"} & set(published))
        else:
            assert pooled == []


def test_pool_leaves_out_zero_cells_and_keeps_order_stable():
    published, pooled = C.pool_small_cells({"z": 0, "b": 50, "a": 20})
    assert published == {"a": 20, "b": 50} and pooled == []


def test_wilson_interval_known_values():
    low, high = C.wilson_interval(5, 10)
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    low, high = C.wilson_interval(0, 150)
    assert low == pytest.approx(0.0, abs=1e-12) and high == pytest.approx(0.02497, abs=1e-4)
    low, high = C.wilson_interval(150, 150)
    assert low == pytest.approx(1 - 0.02497, abs=1e-4) and high == pytest.approx(1.0, abs=1e-12)


def test_wilson_interval_edges():
    assert all(math.isnan(x) for x in C.wilson_interval(0, 0))
    with pytest.raises(ValueError):
        C.wilson_interval(5, 4)
