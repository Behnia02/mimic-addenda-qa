"""WP8 round 2 (protocol 6l-b): patient-history triggers, report properties, binarising and the top-zone check."""

import numpy as np
import pandas as pd

from addenda import wp8_round2 as W2


def header(name):
    return name.upper() + chr(58)


def test_property_row_counts_sections_and_phrases():
    text = "\n".join([header("indication") + " pain", header("findings"),
                      "No fracture. Possible small effusion on the left measuring 5 mm",
                      header("impression"), "Bilateral changes."])
    row = W2.property_row(text)
    assert row["has_indication"] == 1 and row["indication_words"] == 1
    assert row["findings_sentences"] == 2
    assert row["n_negations"] == 1 and row["n_hedges"] == 1 and row["n_measurements"] == 1
    assert row["n_side_words"] == 2
    assert W2.property_row(None)["findings_words"] == 0


def test_history_uses_only_strictly_earlier_reports():
    subject = pd.Series(["a", "a", "a", "a", "b"])
    group = pd.Series(["ct", "ct", "xr", "ct", "ct"])
    t = pd.Series(pd.to_datetime(["2150-01-01 08:00", "2150-01-01 08:00", "2150-01-01 20:00",
                                  "2150-01-02 07:00", "2150-01-01 09:00"]))
    assert W2.earlier_exists(subject, group, t).tolist() == [0, 0, 0, 1, 0]
    prev = W2.previous_time(subject, group, t)
    assert prev.isna().tolist() == [True, True, True, False, True]
    assert prev.iloc[3] == pd.Timestamp("2150-01-01 08:00")
    assert W2.reports_in_window(subject, t, 1.0).tolist() == [0, 0, 2, 3, 0]


def test_trigger_flags():
    frame = pd.DataFrame({
        "subject_id": ["a", "a", "a"], "modality_group": ["ct", "ct", "ct"], "main_exam_name": ["CT A", "CT B", "CT A"],
        "charttime": pd.to_datetime(["2150-01-01 00:00", "2150-01-01 12:00", "2150-03-01 00:00"]),
        "comparison_category": ["none", "none", "prior_referenced"],
        "has_indication": [1, 0, 1], "indication_words": [5, 0, 1]})
    flags = W2.trigger_flags(frame)
    assert flags["T1"].tolist() == [0, 1, 0]
    assert flags["T2"].tolist() == [0, 0, 0]
    assert flags["T3"].tolist() == [0, 1, 1]
    assert flags["T4"].tolist() == [0, 1, 0]


def test_binarise():
    x, rule = W2.binarise(pd.Series([0, 0, 0, 2, np.nan]))
    assert x.tolist() == [0, 0, 0, 1, 0] and rule == "at least one"
    x, rule = W2.binarise(pd.Series([1, 2, 3, 4]))
    assert x.tolist() == [0, 0, 1, 1] and rule.startswith("above the median")


def test_zone_check_uses_only_the_top_two_deciles():
    rng = np.random.default_rng(3)
    n = 50000
    deciles = rng.integers(0, 10, n)
    x = rng.integers(0, 2, n)
    p = np.where(deciles >= 8, 0.05 * (1 + x), 0.01)
    y = (rng.random(n) < p).astype(int)
    rr = W2.zone_mh(y, x, deciles, np.ones(n, dtype=bool))
    assert 1.7 < rr[0] < 2.3
