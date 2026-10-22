import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from addenda import outcomes as O
from addenda import text_features as T
from addenda.text import RULES_VERSION

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "10_c3_outcome.py"


def load_script():
    spec = importlib.util.spec_from_file_location("c3_outcome_script_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_script()
QUIET = lambda *_args, **_kwargs: None      # noqa: E731


def test_c3_function_truth_table():
    c1 = pd.Series([0, 0, 1, 1], dtype="int8")
    marker = pd.Series([0, 1, 0, 1], dtype="int8")
    assert O.unannounced_unplanned_addendum(c1, marker).tolist() == [0, 0, 1, 0]
    assert str(O.unannounced_unplanned_addendum(c1, marker).dtype) == "int8"


def test_c3_function_keeps_the_index():
    c1 = pd.Series([1, 1], index=[10, 20])
    marker = pd.Series([0, 1], index=[10, 20])
    assert O.unannounced_unplanned_addendum(c1, marker).index.tolist() == [10, 20]


def make_data(n=3000, seed=0, n_addendum_only=12):
    rng = np.random.default_rng(seed)
    subject = np.arange(n) // 2
    bucket = subject % 10
    split = np.where(bucket < 6, "train", np.where(bucket < 8, "validation", "test"))
    has_addendum = (rng.random(n) < 0.3).astype("int8")
    type_a = ((rng.random(n) < 0.3) & (has_addendum == 1)).astype("int8")
    c1 = ((has_addendum == 1) & (type_a == 0)).astype("int8")
    marker = (rng.random(n) < 0.2).astype("int8")
    addendum_only = np.zeros(n, dtype="int8")
    addendum_only[np.flatnonzero(split == "train")[:n_addendum_only]] = 1
    return pd.DataFrame({
        "note_id": [f"n{i:06d}" for i in range(n)],
        "subject_id": 7000 + subject,
        "split": split,
        "has_addendum": has_addendum,
        "has_unplanned_addendum": c1,
        "marker_any": marker,
        "addendum_only": addendum_only,
    })


def write_inputs(folder: Path, data: pd.DataFrame, rule="R1", provisional=0, version=None, order=None,
                 features_version=None):
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(
        data[["note_id", "subject_id", "has_addendum", "has_unplanned_addendum"]], preserve_index=False),
        folder / "dataset.parquet")
    pq.write_table(pa.Table.from_pandas(data[["subject_id", "split"]].drop_duplicates(), preserve_index=False),
                   folder / "subject_split.parquet")
    frame = data if order is None else data.iloc[order]
    features = pd.DataFrame({
        "note_id": frame["note_id"].to_numpy(),
        "text_rule": rule,
        "rules_version": version or RULES_VERSION,
        "text_features_version": features_version or T.TEXT_FEATURES_VERSION,
        "provisional": np.int8(provisional),
        "marker_any": frame["marker_any"].to_numpy(),
    })
    pq.write_table(pa.Table.from_pandas(features, preserve_index=False), folder / f"text_features_{rule}.parquet")
    sidecar = pd.DataFrame({"note_id": frame["note_id"].to_numpy(), "addendum_only_report": frame["addendum_only"].to_numpy()})
    name = "text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet"
    pq.write_table(pa.Table.from_pandas(sidecar, preserve_index=False), folder / name)


@pytest.fixture()
def data():
    return make_data()


def run(folder, results, **kwargs):
    kwargs.setdefault("log", QUIET)
    return S.run(folder, results, **kwargs)


def expected_c3(data):
    return ((data["has_unplanned_addendum"] == 1) & (data["marker_any"] == 0)).astype("int8")


def test_output_has_one_row_per_report_and_the_expected_values(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    run(tmp_path / "p", tmp_path / "r")
    frame = pq.read_table(tmp_path / "p" / "outcome_c3_R1.parquet").to_pandas()
    assert frame["note_id"].tolist() == data["note_id"].tolist()
    assert frame[S.OUTCOME_COLUMN].tolist() == expected_c3(data).tolist()
    assert pq.read_schema(tmp_path / "p" / "outcome_c3_R1.parquet").names == S.OUTPUT_SCHEMA.names


def test_rows_are_matched_by_note_id(tmp_path, data):
    order = np.random.default_rng(4).permutation(len(data))
    write_inputs(tmp_path / "p", data, order=order)
    run(tmp_path / "p", tmp_path / "r")
    frame = pq.read_table(tmp_path / "p" / "outcome_c3_R1.parquet").to_pandas()
    assert frame[S.OUTCOME_COLUMN].tolist() == expected_c3(data).tolist()


def test_output_holds_no_split_subject_text_or_other_outcome(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    run(tmp_path / "p", tmp_path / "r")
    names = set(pq.read_schema(tmp_path / "p" / "outcome_c3_R1.parquet").names)
    assert not names & {"split", "subject_id", "text", "text_clean", "has_addendum", "has_unplanned_addendum", "marker_any"}


def test_provenance_columns(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    run(tmp_path / "p", tmp_path / "r")
    frame = pq.read_table(tmp_path / "p" / "outcome_c3_R1.parquet").to_pandas()
    assert set(frame["text_rule"]) == {"R1"} and set(frame["rules_version"]) == {RULES_VERSION}
    assert set(frame["text_features_version"]) == {T.TEXT_FEATURES_VERSION}
    assert set(frame["outcomes_version"]) == {O.OUTCOMES_VERSION}
    assert set(frame["c3_outcome_version"]) == {O.C3_OUTCOME_VERSION}


def test_summary_counts_the_train_scope_only(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    summary = run(tmp_path / "p", tmp_path / "r")
    scope = (data["split"] == "train") & (data["addendum_only"] == 0)
    assert summary["n_reports_in_scope"] == int(scope.sum())
    assert summary["c3_positives"] == int(expected_c3(data)[scope].sum())
    assert summary["c3_positives"] != int(expected_c3(data).sum())
    assert all(summary["checks"].values())
    written = json.loads((tmp_path / "r" / "c3_outcome_summary.json").read_text(encoding="utf-8"))
    assert written == summary


def test_acceptance_block_compares_with_the_eda_reference(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    summary = run(tmp_path / "p", tmp_path / "r")
    acceptance = summary["acceptance_vs_eda"]
    assert acceptance["reference_eda"] == S.EDA_REFERENCE_C3_POSITIVES
    assert acceptance["tolerance_positives"] == S.TOLERANCE_POSITIVES
    assert acceptance["within_tolerance"] is False


def test_a_small_number_of_positives_is_hidden(tmp_path):
    data = make_data()
    data["has_unplanned_addendum"] = 0
    train = np.flatnonzero(((data["split"] == "train") & (data["addendum_only"] == 0)).to_numpy())
    data.loc[train[:4], "has_unplanned_addendum"] = 1
    data.loc[train[:4], "has_addendum"] = 1
    data.loc[train[:4], "marker_any"] = 0
    write_inputs(tmp_path / "p", data)
    summary = run(tmp_path / "p", tmp_path / "r")
    assert summary["c3_positives"] == "<10" and summary["c3_prevalence_pct"] == "<10"
    assert summary["acceptance_vs_eda"]["observed"] == "<10"
    assert summary["acceptance_vs_eda"]["difference"] == "pooled"


def test_r2_summary_has_checks_but_no_counts(tmp_path, data):
    write_inputs(tmp_path / "p", data, rule="R2")
    summary = run(tmp_path / "p", tmp_path / "r", rule="R2")
    assert "c3_positives" not in summary and "acceptance_vs_eda" not in summary and "counts" in summary
    assert (tmp_path / "r" / "c3_outcome_summary_R2.json").is_file()
    assert (tmp_path / "p" / "outcome_c3_R2.parquet").is_file()


def test_provisional_features_are_refused(tmp_path, data):
    write_inputs(tmp_path / "p", data, provisional=1)
    with pytest.raises(S.CheckFailed, match="features_are_final"):
        run(tmp_path / "p", tmp_path / "r")
    assert not (tmp_path / "p" / "outcome_c3_R1.parquet").exists()


def test_features_from_another_cleaning_version_are_refused(tmp_path, data):
    write_inputs(tmp_path / "p", data, version="C1-v2.2")
    with pytest.raises(S.CheckFailed, match="features_rules_version_is_expected"):
        run(tmp_path / "p", tmp_path / "r")


def test_features_from_another_feature_version_are_refused(tmp_path, data):
    write_inputs(tmp_path / "p", data, features_version="F2-F5-v1")
    with pytest.raises(S.CheckFailed, match="features_version_is_expected"):
        run(tmp_path / "p", tmp_path / "r")


def test_features_of_the_other_rule_are_refused(tmp_path, data):
    write_inputs(tmp_path / "p", data, rule="R1")
    (tmp_path / "p" / "text_features_R1.parquet").rename(tmp_path / "p" / "text_features_R2.parquet")
    (tmp_path / "p" / "text_clean.parquet").rename(tmp_path / "p" / "text_clean_R2.parquet")
    with pytest.raises(S.CheckFailed, match="features_text_rule_is_expected"):
        run(tmp_path / "p", tmp_path / "r", rule="R2")


def test_c1_above_has_addendum_is_refused(tmp_path, data):
    data = data.copy()
    row = int(np.flatnonzero((data["has_addendum"] == 0).to_numpy())[0])
    data.loc[row, "has_unplanned_addendum"] = 1
    write_inputs(tmp_path / "p", data)
    with pytest.raises(S.CheckFailed, match="c1_at_most_has_addendum"):
        run(tmp_path / "p", tmp_path / "r")


def test_a_non_binary_value_is_refused(tmp_path, data):
    data = data.copy()
    data.loc[3, "marker_any"] = 2
    write_inputs(tmp_path / "p", data)
    with pytest.raises(S.CheckFailed, match="marker_any_is_binary"):
        run(tmp_path / "p", tmp_path / "r")


def test_different_report_sets_are_refused(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    path = tmp_path / "p" / "text_features_R1.parquet"
    frame = pq.read_table(path).to_pandas()
    frame.loc[0, "note_id"] = "n999999"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    with pytest.raises(S.CheckFailed, match="same reports"):
        run(tmp_path / "p", tmp_path / "r")


def test_a_report_without_split_is_refused(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    split = pq.read_table(tmp_path / "p" / "subject_split.parquet").to_pandas().iloc[1:]
    pq.write_table(pa.Table.from_pandas(split, preserve_index=False), tmp_path / "p" / "subject_split.parquet")
    with pytest.raises(S.CheckFailed, match="no split assignment"):
        run(tmp_path / "p", tmp_path / "r")


def test_one_to_nine_addendum_only_reports_block_publication(tmp_path):
    write_inputs(tmp_path / "p", make_data(n_addendum_only=5))
    with pytest.raises(S.CheckFailed, match="between 1 and 9"):
        run(tmp_path / "p", tmp_path / "r")
    assert not (tmp_path / "r").exists()


def test_missing_features_file_is_named(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    (tmp_path / "p" / "text_features_R1.parquet").unlink()
    with pytest.raises(S.CheckFailed, match="text_features_R1.parquet"):
        run(tmp_path / "p", tmp_path / "r")


def test_existing_outputs_are_not_replaced_without_overwrite(tmp_path, data):
    write_inputs(tmp_path / "p", data)
    run(tmp_path / "p", tmp_path / "r")
    with pytest.raises(FileExistsError):
        run(tmp_path / "p", tmp_path / "r")
    run(tmp_path / "p", tmp_path / "r", overwrite=True)
    assert not list((tmp_path / "p").glob("*.partial")) and not list((tmp_path / "r").glob("*.partial"))


def test_the_summary_passes_the_repository_leak_guard(tmp_path, data):
    guard_path = Path(__file__).resolve().parents[1] / "tools" / "guard.py"
    spec = importlib.util.spec_from_file_location("repo_guard_for_c3", guard_path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    write_inputs(tmp_path / "p", data)
    run(tmp_path / "p", tmp_path / "r")
    text = (tmp_path / "r" / "c3_outcome_summary.json").read_text(encoding="utf-8")
    assert guard.check_results_table("results/c3_outcome_summary.json", text) == []
    assert guard.scan_text(text, "results/c3_outcome_summary.json") == []


def test_command_line(tmp_path, data, monkeypatch, capsys):
    write_inputs(tmp_path / "p", data)
    monkeypatch.setattr(S, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr("addenda.config.load_config", lambda: SimpleNamespace(processed=tmp_path / "p"))
    assert S.main([]) == 0
    assert (tmp_path / "repo" / "results" / "c3_outcome_summary.json").is_file()
    assert S.main([]) == 1
    assert "already exists" in capsys.readouterr().err
    assert S.main(["--overwrite"]) == 0
