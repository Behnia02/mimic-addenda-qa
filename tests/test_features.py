"""Synthetic tests for addenda.features.time_block (task F6). No MIMIC data is used."""

import pandas as pd
import pytest

from addenda.features import TIME_BLOCKS, TIME_BLOCK_NAMES, time_block


def test_every_hour_belongs_to_exactly_one_block():
    hours = [hour for block in TIME_BLOCKS.values() for hour in block]
    assert sorted(hours) == list(range(24))


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (23, "late_night"), (0, "late_night"), (1, "late_night"), (2, "late_night"),
        (3, "early_morning"), (6, "early_morning"),
        (7, "day"), (12, "day"), (15, "day"),
        (16, "evening"), (22, "evening"),
    ],
)
def test_block_boundaries(hour, expected):
    assert time_block(pd.Series([hour])).iloc[0] == expected


def test_missing_hour_stays_missing_and_index_is_kept():
    values = pd.Series([5, None, 18], index=[10, 20, 30], dtype="Int8")
    result = time_block(values)
    assert result.index.equals(values.index)
    assert result.iloc[0] == "early_morning"
    assert pd.isna(result.iloc[1])
    assert result.iloc[2] == "evening"


def test_all_hours_map_to_known_block_names():
    result = time_block(pd.Series(range(24), dtype="Int8"))
    assert set(result) == set(TIME_BLOCK_NAMES)
    assert result.notna().all()


@pytest.mark.parametrize("bad", [-1, 24, 7.5])
def test_invalid_hour_raises(bad):
    with pytest.raises(ValueError):
        time_block(pd.Series([bad]))