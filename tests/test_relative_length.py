"""Synthetic tests for F1, the relative report length (train-only lookup). No MIMIC data is used."""

import json

import numpy as np
import pandas as pd
import pytest

from addenda import relative_length as R


def frame(rows):
    """rows: (exam, modality, n_lines, words) tuples -> the four input series."""
    data = pd.DataFrame(rows, columns=["exam", "modality", "lines", "words"])
    return data["exam"], data["modality"], data["lines"], data["words"]


def many(exam, modality, lines, n, base=100, step=1):
    return [(exam, modality, lines, base + step * i) for i in range(n)]


# --- lines group ---------------------------------------------------------------------------------


def test_lines_group_matches_the_eda_groups():
    got = R.lines_group(pd.Series([0, 1, 2, 3, 4, 40], dtype="int32"))
    assert got.tolist() == ["0", "1", "2", ">=3", ">=3", ">=3"]


@pytest.mark.parametrize("bad", [[-1], [1.5], [np.nan]])
def test_lines_group_rejects_invalid_counts(bad):
    with pytest.raises(ValueError):
        R.lines_group(pd.Series(bad))


def test_log_words_rejects_invalid_counts():
    for bad in [[-1], [np.nan]]:
        with pytest.raises(ValueError):
            R.log_words(pd.Series(bad))
    assert R.log_words(pd.Series([0, 9])).tolist() == pytest.approx([0.0, np.log(10)])


# --- fit -------------------------------------------------------------------------------------------


def test_stratum_median_is_the_median_of_log1p_words():
    rows = many("CT ABDOMEN", "ct", 1, 60)
    lookup = R.fit_lookup(*frame(rows))
    expected = float(np.median(np.log1p([r[3] for r in rows])))
    assert lookup["exam_lines"]["CT ABDOMEN"]["1"] == pytest.approx(expected)
    assert lookup["overall"] == pytest.approx(expected)
    assert lookup["modality"]["ct"] == pytest.approx(expected)
    assert lookup["n_fit_reports"] == 60 and lookup["n_strata_stored"] == 1


def test_stratum_is_stored_from_the_minimum_number_of_reports():
    rows = many("A", "xray", 1, 50) + many("B", "xray", 1, 49)
    lookup = R.fit_lookup(*frame(rows))
    assert "A" in lookup["exam_lines"] and "B" not in lookup["exam_lines"]


def test_lines_groups_are_separate_strata():
    rows = many("A", "ct", 1, 60, base=50) + many("A", "ct", 2, 60, base=500) + many("A", "ct", 5, 60, base=900)
    lookup = R.fit_lookup(*frame(rows))
    assert set(lookup["exam_lines"]["A"]) == {"1", "2", ">=3"}
    assert lookup["exam_lines"]["A"]["1"] < lookup["exam_lines"]["A"]["2"] < lookup["exam_lines"]["A"][">=3"]


def test_minimum_below_the_small_cell_threshold_is_rejected():
    with pytest.raises(ValueError):
        R.fit_lookup(*frame(many("A", "ct", 1, 60)), min_reports=9)


def test_empty_fit_is_rejected():
    with pytest.raises(ValueError):
        R.fit_lookup(*frame([]))


def test_missing_exam_or_modality_is_rejected():
    rows = many("A", "ct", 1, 60)
    exam, modality, lines, words = frame(rows)
    exam = exam.astype(object)
    exam.iloc[0] = None
    with pytest.raises(ValueError):
        R.fit_lookup(exam, modality, lines, words)


def test_lookup_is_json_serialisable_and_only_holds_aggregates():
    lookup = R.fit_lookup(*frame(many("A", "ct", 1, 60) + many("RARE", "ct", 1, 3)))
    restored = json.loads(json.dumps(lookup))
    assert restored == lookup
    assert "RARE" not in json.dumps(lookup)             # strata below the minimum are not stored


# --- apply ----------------------------------------------------------------------------------------


def test_relative_length_is_log_words_minus_the_stratum_median():
    rows = many("A", "ct", 1, 61)
    lookup = R.fit_lookup(*frame(rows))
    rel, source = R.apply_lookup(lookup, *frame(rows))
    assert source.eq("exam_lines").all()
    assert rel.median() == pytest.approx(0.0, abs=1e-12)
    assert rel.iloc[0] == pytest.approx(np.log1p(100) - np.log1p(130))


def test_fallback_chain_exam_then_modality_then_overall():
    fit_rows = many("A", "ct", 1, 60, base=100) + many("B", "ct", 1, 10, base=300) + many("C", "xray", 1, 60, base=20)
    lookup = R.fit_lookup(*frame(fit_rows))
    new = [("A", "ct", 1, 130), ("UNSEEN", "ct", 1, 130), ("UNSEEN", "nowhere", 1, 130), ("A", "ct", 2, 130)]
    rel, source = R.apply_lookup(lookup, *frame(new))
    assert source.tolist() == ["exam_lines", "modality", "overall", "modality"]
    assert rel.iloc[0] == pytest.approx(np.log1p(130) - lookup["exam_lines"]["A"]["1"])
    assert rel.iloc[1] == pytest.approx(np.log1p(130) - lookup["modality"]["ct"])
    assert rel.iloc[2] == pytest.approx(np.log1p(130) - lookup["overall"])
    assert rel.iloc[3] == pytest.approx(rel.iloc[1])


def test_modality_below_the_minimum_falls_back_to_overall():
    fit_rows = many("A", "ct", 1, 60) + many("R", "rare_modality", 1, 20)
    lookup = R.fit_lookup(*frame(fit_rows))
    assert "rare_modality" not in lookup["modality"]
    _, source = R.apply_lookup(lookup, *frame([("R", "rare_modality", 1, 100)]))
    assert source.tolist() == ["overall"]


def test_index_is_kept():
    rows = many("A", "ct", 1, 60)
    exam, modality, lines, words = frame(rows)
    for series in (exam, modality, lines, words):
        series.index = np.arange(len(rows)) + 1000
    lookup = R.fit_lookup(exam, modality, lines, words)
    rel, source = R.apply_lookup(lookup, exam, modality, lines, words)
    assert rel.index.equals(exam.index) and source.index.equals(exam.index)


def test_lookup_from_another_version_is_rejected():
    lookup = R.fit_lookup(*frame(many("A", "ct", 1, 60)))
    lookup["version"] = "old"
    with pytest.raises(ValueError):
        R.apply_lookup(lookup, *frame(many("A", "ct", 1, 3)))


def test_applying_does_not_change_the_lookup():
    lookup = R.fit_lookup(*frame(many("A", "ct", 1, 60)))
    before = json.dumps(lookup, sort_keys=True)
    R.apply_lookup(lookup, *frame(many("A", "ct", 1, 500, base=3000)))
    assert json.dumps(lookup, sort_keys=True) == before


def test_matches_the_eda_formula_on_a_random_population():
    """EDA 9.1: log1p(words) minus the groupby-median of log1p(words) in main exam x lines group."""
    rng = np.random.default_rng(4)
    n = 4000
    data = pd.DataFrame({
        "exam": rng.choice(["A", "B", "C"], n),
        "modality": "ct",
        "lines": rng.choice([0, 1, 2, 3, 7], n),
        "words": rng.integers(0, 800, n),
    })
    exam, modality, lines, words = data["exam"], data["modality"], data["lines"], data["words"]
    lookup = R.fit_lookup(exam, modality, lines, words)
    rel, source = R.apply_lookup(lookup, exam, modality, lines, words)
    assert source.eq("exam_lines").all()               # every stratum has far more than 50 reports
    key = data["exam"] + " | " + R.lines_group(data["lines"])
    eda = np.log1p(data["words"]) - data.groupby(key)["words"].transform(lambda x: np.log1p(x).median())
    assert rel.to_numpy() == pytest.approx(eda.to_numpy(), abs=1e-12)


def test_unseen_reports_do_not_change_the_reference_of_the_fit_reports():
    train_rows = many("A", "ct", 1, 60)
    lookup = R.fit_lookup(*frame(train_rows))
    first, _ = R.apply_lookup(lookup, *frame(train_rows))
    other = frame(train_rows + many("A", "ct", 1, 200, base=5000))
    second, _ = R.apply_lookup(lookup, *other)
    assert second.iloc[:60].to_numpy() == pytest.approx(first.to_numpy())


# --- groups of EDA 9.1 --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "label"),
    [(-3.0, "much_shorter"), (-0.5, "much_shorter"), (-0.4999, "shorter"), (-0.15, "shorter"), (-0.1499, "typical"),
     (0.0, "typical"), (0.15, "typical"), (0.1501, "longer"), (0.5, "longer"), (0.5001, "much_longer"), (4.0, "much_longer")],
)
def test_relative_length_groups_use_right_closed_bins(value, label):
    assert str(R.relative_length_group(pd.Series([value])).iloc[0]) == label
