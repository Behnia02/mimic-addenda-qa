"""Small-count suppression on the QA manager screen: no hidden count may be worked out from the column total.
All counts here are invented; none come from the data."""
import random

from app.screen1 import _derivable, _pct, _suppress


def _possible(counts: dict[str, int], shown: dict[str, str]) -> dict[str, set[int]]:
    """Values a reader could assign to each hidden cell, knowing the column total,
    that '<10' means 1 to 9 and that '–' means at least 10."""
    hidden = [g for g in counts if shown[g] in ("<10", "–")]
    rest = sum(counts.values()) - sum(n for g, n in counts.items() if g not in hidden)
    out = {}
    for g in hidden:
        values = range(1, 10) if shown[g] == "<10" else range(10, rest + 1)
        others = [h for h in hidden if h != g]
        k = sum(shown[h] == "<10" for h in others)
        m = len(others) - k
        lo, hi = k + 10 * m, (9 * k if m == 0 else float("inf"))
        out[g] = {v for v in values if (lo <= rest - v <= hi if others else rest - v == 0)}
    return out


def _safe(counts: dict[str, int]) -> bool:
    shown = _suppress(counts)
    return all(len(v) > 1 for v in _possible(counts, shown).values())


def test_two_nines_hide_one_more_cell():
    counts = {"a": 9, "b": 9, "c": 11, "d": 30}   # the two hidden cells could only be 9 and 9
    shown = _suppress(counts)
    assert shown["c"] == "–"
    assert _safe(counts)


def test_single_small_count_hides_the_next_smallest():
    counts = {"a": 3, "b": 15, "c": 40}
    assert _suppress(counts)["b"] == "–"
    assert _safe(counts)


def test_all_ones_hide_one_more_cell():
    counts = {"a": 1, "b": 1, "c": 12, "d": 20}
    assert "–" in _suppress(counts).values()
    assert _safe(counts)


def test_safe_table_is_left_alone():
    counts = {"a": 4, "b": 7, "c": 20}
    assert "–" not in _suppress(counts).values()
    assert not _derivable([4, 7], [])


def test_random_tables_never_leak():
    rng = random.Random(20261209)
    for _ in range(2000):
        counts = {f"g{i}": rng.choice([0, rng.randint(1, 9), rng.randint(10, 40)]) for i in range(rng.randint(2, 6))}
        shown = _suppress(counts)
        all_hidden = all(shown[g] in ("<10", "–") for g, n in counts.items() if n > 0)
        assert _safe(counts) or all_hidden, counts


def test_rates_on_few_cases_are_not_shown():
    assert _pct(1, 1) == "too few"
    assert _pct(0, 0) == "–"
    assert _pct(5, 10) == "50%"
