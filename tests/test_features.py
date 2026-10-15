"""Synthetic tests for addenda.features: time_block (F6) and previous_report_count (F7). No MIMIC data is used."""

import pandas as pd
import pytest

from addenda.features import TIME_BLOCKS, TIME_BLOCK_NAMES, previous_report_count, time_block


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


# --- F7: previous-report count ------------------------------------------------------------


def test_previous_report_count_counts_strictly_earlier_reports():
    subject = pd.Series(["a", "a", "a", "b", "b"])
    time = pd.Series(pd.to_datetime([
        "2150-01-03", "2150-01-01", "2150-01-02",   # patient a, shuffled
        "2150-05-01", "2150-05-09",                  # patient b
    ]))
    assert previous_report_count(subject, time).tolist() == [2, 0, 1, 0, 1]


def test_previous_report_count_ties_are_simultaneous():
    subject = pd.Series(["a", "a", "a"])
    time = pd.Series(pd.to_datetime(["2150-01-01", "2150-01-01", "2150-01-02"]))
    assert previous_report_count(subject, time).tolist() == [0, 0, 2]


def test_previous_report_count_missing_time_and_index_alignment():
    subject = pd.Series(["a", "a", "b"], index=[10, 11, 12])
    time = pd.Series(pd.to_datetime(["2150-01-01", None, "2150-01-01"]), index=[10, 11, 12])
    result = previous_report_count(subject, time)
    assert result.index.tolist() == [10, 11, 12]
    assert result.tolist()[0] == 0 and pd.isna(result.tolist()[1]) and result.tolist()[2] == 0
    assert str(result.dtype) == "Int32"


def test_previous_report_count_does_not_depend_on_other_patients():
    subject = pd.Series(["a", "b", "b", "b"])
    time = pd.Series(pd.to_datetime(["2150-01-05"] + ["2150-01-01", "2150-01-02", "2150-01-03"]))
    assert previous_report_count(subject, time).tolist() == [0, 0, 1, 2]
