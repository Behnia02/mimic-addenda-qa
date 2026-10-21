import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest

from addenda.fairness_groups import (
    AGE_LABELS, FAIRNESS_GROUPS_VERSION, GROUP_COLUMNS, NOT_RECORDED, age_group, build_groups, hybrid, learn_mapping,
    patient_values, report_level, uninformative_regex,
)

ROOT = Path(__file__).resolve().parents[1]
RX = uninformative_regex()


def admissions(rows):
    frame = pd.DataFrame(rows, columns=["subject_id", "admittime", "raw"])
    frame["admittime"] = pd.to_datetime(frame["admittime"])
    return frame


MAPPING = {"WHITE": "white", "BLACK/AFRICAN AMERICAN": "black", "UNKNOWN": NOT_RECORDED, "ASIAN": "asian"}


def test_the_fallback_takes_the_most_frequent_informative_value_and_ties_go_to_the_latest_admission():
    adm = admissions([
        ("s1", "2150-01-01", "WHITE"), ("s1", "2151-01-01", "WHITE"), ("s1", "2152-01-01", "BLACK/AFRICAN AMERICAN"),
        ("s2", "2150-01-01", "WHITE"), ("s2", "2155-01-01", "ASIAN"),
        ("s3", "2150-01-01", "UNKNOWN"),
    ])
    _, fallback, stats = patient_values(adm, MAPPING, RX)
    assert fallback.to_dict() == {"s1": "white", "s2": "asian"}
    assert stats["patients_with_more_than_one_informative_value"] == 2
    assert stats["patients_with_a_tie_for_most_frequent_informative_value"] == 1


def test_hybrid_uses_the_own_stay_then_the_fallback_then_not_recorded():
    own = report_level(pd.Series(["black", "unknown", "no_admission", "no_admission"]))
    subject = pd.Series(["s1", "s1", "s2", "s9"])
    fallback = pd.Series({"s1": "white", "s2": "asian"})
    assert hybrid(own, subject, fallback, RX).tolist() == ["black", "white", "asian", NOT_RECORDED]


def test_the_build_value_unknown_becomes_not_recorded_and_a_conflicting_mapping_stops():
    pairs = pd.DataFrame({"race": ["UNKNOWN", "WHITE"], "race_group": ["unknown", "white"]})
    assert learn_mapping(pairs, "race", "race_group") == {"UNKNOWN": NOT_RECORDED, "WHITE": "white"}
    bad = pd.DataFrame({"race": ["WHITE", "WHITE"], "race_group": ["white", "other"]})
    with pytest.raises(ValueError, match="more than one"):
        learn_mapping(bad, "race", "race_group")


def test_age_groups_follow_the_eda_edges():
    ages = pd.Series([17, 29, 30, 44, 45, 59, 60, 69, 70, 79, 80, 91, None])
    assert age_group(ages).tolist() == ["17-29", "17-29", "30-44", "30-44", "45-59", "45-59", "60-69", "60-69",
                                         "70-79", "70-79", "80+", "80+", "Missing"]
    assert AGE_LABELS == ("17-29", "30-44", "45-59", "60-69", "70-79", "80+")


def dataset():
    return pd.DataFrame({
        "note_id": ["n1", "n2", "n3", "n4"],
        "subject_id": ["s1", "s1", "s2", "s3"],
        "race": ["BLACK/AFRICAN AMERICAN", None, None, "UNKNOWN"],
        "race_group": ["black", "no_admission", "no_admission", "unknown"],
        "language": ["ENGLISH", None, None, "?"],
        "language_group": ["english", "no_admission", "no_admission", "unknown"],
        "age_at_report": [25, 26, 81, 50],
        "gender": ["F", "F", "M", None],
        "insurance": ["Medicare", "no_admission", "no_admission", "unknown"],
        "marital_status": ["MARRIED", "no_admission", "no_admission", "unknown"],
        "has_hadm_id": [1, 0, 0, 1],
    })


ADMISSIONS = pd.DataFrame({
    "subject_id": ["s1", "s1", "s2", "s3"],
    "admittime": ["2150-01-01", "2151-01-01", "2150-01-01", "2150-01-01"],
    "race": ["BLACK/AFRICAN AMERICAN", "BLACK/AFRICAN AMERICAN", "UNKNOWN", "UNKNOWN"],
    "language": ["ENGLISH", "ENGLISH", "?", "?"],
})


def test_build_groups_gives_one_row_per_report_with_the_decided_definitions():
    groups = build_groups(dataset(), ADMISSIONS)
    assert list(groups.columns) == GROUP_COLUMNS
    assert groups["fairness_groups_version"].eq(FAIRNESS_GROUPS_VERSION).all()
    assert groups["race_group_def"].tolist() == ["black", "black", NOT_RECORDED, NOT_RECORDED]
    assert groups["language_group_def"].tolist() == ["english", "english", NOT_RECORDED, NOT_RECORDED]
    assert groups["age_group"].tolist() == ["17-29", "17-29", "80+", "45-59"]
    assert groups["gender"].tolist() == ["F", "F", "M", NOT_RECORDED]
    assert groups["insurance"].tolist() == ["Medicare", "no_admission", "no_admission", NOT_RECORDED]
    assert groups["has_linked_stay"].tolist() == [1, 0, 0, 1]


def load_script():
    spec = importlib.util.spec_from_file_location("privacy_fairness_06", ROOT / "scripts" / "06_privacy_fairness_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_groups_only_writes_the_local_file_for_all_reports_without_reading_text(tmp_path, monkeypatch, capsys):
    script = load_script()
    dataset().to_parquet(tmp_path / "dataset.parquet", index=False)
    adm_path = tmp_path / "admissions.csv"
    ADMISSIONS.to_csv(adm_path, index=False)
    monkeypatch.setattr(script, "load_config", lambda: SimpleNamespace(processed=tmp_path, mimic_iv=None))
    monkeypatch.setattr(sys, "argv", ["06", "--groups-only", "--admissions", str(adm_path)])
    script.main()
    out = tmp_path / "fairness_groups.parquet"
    table = pq.read_table(out)
    assert table.num_rows == 4 and table.schema.names == GROUP_COLUMNS
    assert "4 reports" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["06", "--groups-only", "--admissions", str(adm_path)])
    with pytest.raises(SystemExit, match="already exists"):
        script.main()
