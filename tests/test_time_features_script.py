"""End-to-end synthetic tests for scripts/09_time_features.py (F6 and F7). No MIMIC data is used.

A small synthetic dataset and split manifest are written to a temporary "processed" folder; the script runs on
it and every value of the output is compared with a value computed here by a plain loop, with the block
boundaries written out again in this file (not imported from the module under test).
"""

import hashlib
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from addenda import features as FEATURES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "09_time_features.py"
VERIFY = ROOT / "tools" / "verify_f6_f7.py"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load(SCRIPT, "time_features_script_test")
QUIET = lambda *_args, **_kwargs: None      # noqa: E731  (silences the progress messages)

# The blocks of EDA 3.2, written out again here on purpose.
EXPECTED_BLOCK = {}
for _hour in (23, 0, 1, 2):
    EXPECTED_BLOCK[_hour] = "late_night"
for _hour in (3, 4, 5, 6):
    EXPECTED_BLOCK[_hour] = "early_morning"
for _hour in range(7, 16):
    EXPECTED_BLOCK[_hour] = "day"
for _hour in range(16, 23):
    EXPECTED_BLOCK[_hour] = "evening"

REPORTS_PER_PATIENT = [1, 2, 3, 5, 8, 12, 20, 30, 35, 40]
BASE = pd.Timestamp("2150-03-01 00:00:00")


def make_dataset(n_patients: int = 300, seed: int = 1) -> pd.DataFrame:
    """Reports of several patients with ties, shuffled order inside a patient, all 24 hours; plus columns the script must not read."""
    rng = random.Random(seed)
    rows = []
    for subject in range(n_patients):
        count = REPORTS_PER_PATIENT[(subject * 3) % len(REPORTS_PER_PATIENT)]       # not the cycle of the split (subject % 10)
        moments = [(rng.randrange(0, 60), rng.randrange(24), rng.choice([0, 0, 17])) for _ in range(count)]
        if count >= 3:
            moments[1] = moments[0]                            # a tie: two reports at exactly the same time
        for day, hour, minute in moments:
            rows.append({
                "subject_id": 7000 + subject,
                "charttime": BASE + pd.Timedelta(days=day, hours=hour, minutes=minute),
                "exam_hour": hour,
            })
    rng.shuffle(rows)
    frame = pd.DataFrame(rows)
    frame["note_id"] = [f"n{i:06d}" for i in range(len(frame))]
    frame["has_addendum"] = [rng.random() < 0.02 for _ in range(len(frame))]       # must never be read
    frame["has_unplanned_addendum"] = [rng.random() < 0.01 for _ in range(len(frame))]
    frame["text"] = "synthetic text that must never be read"
    return frame[["note_id", "subject_id", "charttime", "exam_hour", "has_addendum", "has_unplanned_addendum", "text"]]


def make_split(dataset: pd.DataFrame) -> pd.DataFrame:
    subjects = sorted(dataset["subject_id"].unique())
    return pd.DataFrame({
        "subject_id": subjects,
        "split": ["train" if i % 10 < 6 else ("validation" if i % 10 < 8 else "test") for i in range(len(subjects))],
    })


def write_inputs(processed: Path, dataset: pd.DataFrame, split: pd.DataFrame | None = None) -> None:
    processed.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(
        dataset.assign(exam_hour=dataset["exam_hour"].astype("Int8"))
        if "exam_hour" in dataset else dataset,
        preserve_index=False,
    )
    pq.write_table(table, processed / "dataset.parquet")
    pq.write_table(pa.Table.from_pandas(make_split(dataset) if split is None else split, preserve_index=False),
                   processed / "subject_split.parquet")


def run_script(processed: Path, results: Path, **kwargs) -> dict:
    return S.run(processed, results, log=QUIET, **kwargs)


@pytest.fixture()
def setup(tmp_path):
    dataset = make_dataset()
    processed = tmp_path / "processed"
    results = tmp_path / "results"
    write_inputs(processed, dataset)
    return SimpleNamespace(dataset=dataset, processed=processed, results=results)


def independent_values(dataset: pd.DataFrame) -> pd.DataFrame:
    """F6 and F7 computed report by report with plain loops."""
    prior = []
    for _, row in dataset.iterrows():
        same = dataset[dataset["subject_id"] == row["subject_id"]]
        prior.append(int((same["charttime"] < row["charttime"]).sum()))
    frame = pd.DataFrame({
        "note_id": dataset["note_id"].to_numpy(),
        "time_block": [EXPECTED_BLOCK[int(h)] for h in dataset["exam_hour"]],
        "n_prior_reports": prior,
    })
    return frame.set_index("note_id")


def small_integers(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from small_integers(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from small_integers(value, f"{path}[{index}]")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------
# the values
# ---------------------------------------------------------------------------------------------------


def test_every_value_equals_the_plain_loop_calculation(setup):
    run_script(setup.processed, setup.results)
    output = pq.read_table(setup.processed / "time_features.parquet").to_pandas().set_index("note_id")
    expected = independent_values(setup.dataset)
    assert len(output) == len(expected) > 4000
    assert output.index.is_unique
    joined = output.join(expected, rsuffix="_expected", how="inner")
    assert len(joined) == len(expected)
    assert (joined["time_block"] == joined["time_block_expected"]).all()
    assert (joined["n_prior_reports"] == joined["n_prior_reports_expected"]).all()
    assert set(output["time_block"]) == set(EXPECTED_BLOCK.values())
    assert output["n_prior_reports"].max() == expected["n_prior_reports"].max() >= 30
    assert (expected["n_prior_reports"] == 0).sum() >= 300                    # at least one first report per patient


def test_the_output_has_exactly_the_documented_columns_and_types(setup):
    run_script(setup.processed, setup.results)
    path = setup.processed / "time_features.parquet"
    schema = pq.read_schema(path)
    assert schema.names == ["note_id", "features_version", "time_block", "n_prior_reports"]
    assert str(schema.field("n_prior_reports").type) == "int32"
    assert not any(schema.field(name).nullable for name in schema.names)
    assert schema.metadata[b"features_version"] == FEATURES.FEATURES_VERSION.encode()
    output = pq.read_table(path).to_pandas()
    assert set(output["features_version"]) == {FEATURES.FEATURES_VERSION}
    assert output["note_id"].tolist() == setup.dataset["note_id"].tolist()          # same order as the dataset
    for forbidden in ("subject_id", "split", "charttime", "exam_hour", "has_addendum", "has_unplanned_addendum", "text"):
        assert forbidden not in output.columns


def test_the_values_do_not_depend_on_the_row_order(setup, tmp_path):
    run_script(setup.processed, setup.results)
    first = pq.read_table(setup.processed / "time_features.parquet").to_pandas().set_index("note_id")
    shuffled = setup.dataset.sample(frac=1.0, random_state=3).reset_index(drop=True)
    other = tmp_path / "other"
    write_inputs(other, shuffled)
    run_script(other, tmp_path / "other_results")
    second = pq.read_table(other / "time_features.parquet").to_pandas().set_index("note_id")
    assert second.loc[first.index].equals(first)


def test_the_values_do_not_depend_on_the_split(setup, tmp_path):
    run_script(setup.processed, setup.results)
    first = pq.read_table(setup.processed / "time_features.parquet").to_pandas()
    split = make_split(setup.dataset)
    split["split"] = ["test" if value == "train" else "train" for value in split["split"]]
    other = tmp_path / "other"
    write_inputs(other, setup.dataset, split)
    run_script(other, tmp_path / "other_results")
    second = pq.read_table(other / "time_features.parquet").to_pandas()
    assert second.equals(first)


def test_a_patient_whose_reports_are_all_simultaneous_has_zeros(tmp_path):
    same_time = BASE + pd.Timedelta(hours=5)
    rows = [{"subject_id": 1, "charttime": same_time, "exam_hour": 5} for _ in range(40)]
    rows += [{"subject_id": 2 + i, "charttime": BASE + pd.Timedelta(hours=h), "exam_hour": h}
             for i, h in enumerate([0, 8, 12, 18] * 20)]
    dataset = pd.DataFrame(rows)
    dataset["note_id"] = [f"n{i:04d}" for i in range(len(dataset))]
    split = pd.DataFrame({"subject_id": sorted(dataset["subject_id"].unique()), "split": "train"})
    write_inputs(tmp_path / "p", dataset, split)
    run_script(tmp_path / "p", tmp_path / "r")
    output = pq.read_table(tmp_path / "p" / "time_features.parquet").to_pandas()
    first_patient = output.iloc[:40]
    assert (first_patient["n_prior_reports"] == 0).all()
    assert (first_patient["time_block"] == "early_morning").all()


# ---------------------------------------------------------------------------------------------------
# the summary
# ---------------------------------------------------------------------------------------------------


def test_summary_counts_the_train_reports_only_and_adds_up(setup):
    summary = run_script(setup.processed, setup.results)
    split = make_split(setup.dataset).set_index("subject_id")["split"]
    train = setup.dataset[setup.dataset["subject_id"].map(split) == "train"]
    expected = independent_values(setup.dataset).loc[train["note_id"]]
    assert summary["n_rows"] == len(setup.dataset)
    assert summary["n_train_reports"] == len(train)
    blocks = summary["time_block_train"]
    assert blocks["marginals_shown"] is True and blocks["pooled_categories"] == []
    assert blocks["order"] == ["late_night", "early_morning", "day", "evening"]
    assert blocks["counts"] == {k: int(v) for k, v in expected["time_block"].value_counts().items()}
    assert sum(blocks["counts"].values()) == len(train)
    bins = summary["n_prior_reports_train"]
    assert bins["order"] == ["0 (first)", "1-3", "4-10", "11-25", ">25"]
    labels = {"0 (first)": (0, 0), "1-3": (1, 3), "4-10": (4, 10), "11-25": (11, 25), ">25": (26, 10**9)}
    for label, (low, high) in labels.items():
        n = int(expected["n_prior_reports"].between(low, high).sum())
        assert bins["counts"][label] == n
        assert bins["share_pct"][label] == round(100 * n / len(train), 3)
    assert sum(bins["counts"].values()) == len(train)
    assert abs(sum(blocks["share_pct"].values()) - 100) < 0.01


def test_validation_and_test_reports_do_not_change_the_summary(setup, tmp_path):
    first = run_script(setup.processed, setup.results)
    split = make_split(setup.dataset).set_index("subject_id")["split"]
    changed = setup.dataset.copy()
    outside = changed["subject_id"].map(split) != "train"
    changed.loc[outside, "exam_hour"] = 12                              # all validation and test reports now in the day block
    other = tmp_path / "other"
    write_inputs(other, changed)
    second = run_script(other, tmp_path / "other_results")
    assert second["time_block_train"] == first["time_block_train"]
    assert second["n_prior_reports_train"] == first["n_prior_reports_train"]
    assert second["n_train_reports"] == first["n_train_reports"]


def test_summary_shows_no_count_between_1_and_9_and_no_identifier(setup):
    summary = run_script(setup.processed, setup.results)
    assert list(small_integers(summary)) == []
    text = (setup.results / "time_features_summary.json").read_text(encoding="utf-8")
    assert json.loads(text) == summary
    assert "n00" not in text and "synthetic" not in text and "2150-" not in text
    assert not any(note_id in text for note_id in setup.dataset["note_id"].head(200))


def test_summary_provenance_and_checks(setup):
    summary = run_script(setup.processed, setup.results)
    assert summary["features_version"] == FEATURES.FEATURES_VERSION
    assert summary["provisional"] is False
    assert summary["output_file"] == "time_features.parquet"
    assert summary["output_columns"] == ["note_id", "features_version", "time_block", "n_prior_reports"]
    assert summary["columns_read_from_dataset"] == ["note_id", "subject_id", "charttime", "exam_hour"]
    assert summary["checks"] and all(value is True for value in summary["checks"].values())
    assert summary["soft_checks"] == {"exam_hour_equals_the_hour_of_charttime": True}
    assert "has_addendum" not in json.dumps(summary)


def test_an_hour_that_disagrees_with_charttime_is_reported_but_does_not_stop_the_run(setup):
    changed = setup.dataset.copy()
    wrong = (int(changed.loc[0, "exam_hour"]) + 5) % 24
    changed.loc[0, "exam_hour"] = wrong
    write_inputs(setup.processed, changed, make_split(setup.dataset))
    summary = run_script(setup.processed, setup.results)
    assert summary["soft_checks"] == {"exam_hour_equals_the_hour_of_charttime": False}
    assert all(summary["checks"].values())
    output = pq.read_table(setup.processed / "time_features.parquet").to_pandas()
    assert output.loc[0, "time_block"] == EXPECTED_BLOCK[wrong]               # F6 follows exam_hour, as documented


def test_small_cells_are_pooled_and_no_share_reveals_them(tmp_path):
    rows = []
    for hour, count in ((12, 40), (18, 30), (0, 25), (4, 3)):             # day, evening, late night, early morning (3)
        rows += [{"hour": hour} for _ in range(count)]
    dataset = pd.DataFrame({
        "note_id": [f"n{i:04d}" for i in range(len(rows))],
        "subject_id": range(100, 100 + len(rows)),                        # one report per patient: F7 is 0 everywhere
        "charttime": [BASE + pd.Timedelta(hours=r["hour"]) for r in rows],
        "exam_hour": [r["hour"] for r in rows],
    })
    split = pd.DataFrame({"subject_id": dataset["subject_id"], "split": "train"})
    write_inputs(tmp_path / "p", dataset, split)
    summary = run_script(tmp_path / "p", tmp_path / "r")
    blocks = summary["time_block_train"]
    assert blocks["pooled_categories"] == ["early_morning", "evening", "late_night"]
    assert blocks["counts"] == {"day": 40, "pooled_small_cells": 58}
    assert blocks["marginals_shown"] is False
    assert blocks["share_pct"]["early_morning"] == "pooled"
    assert blocks["share_pct"]["evening"] == "pooled" and blocks["share_pct"]["late_night"] == "pooled"
    assert blocks["share_pct"]["day"] == round(100 * 40 / 98, 3)
    assert list(small_integers(summary)) == []
    first_only = summary["n_prior_reports_train"]
    assert first_only["counts"] == {"0 (first)": 98}
    assert sorted(first_only["zero_categories"]) == sorted(["1-3", "4-10", "11-25", ">25"])


# ---------------------------------------------------------------------------------------------------
# input problems stop the run and write nothing
# ---------------------------------------------------------------------------------------------------


def broken_cases(dataset: pd.DataFrame):
    def with_value(column, row, value):
        frame = dataset.copy()
        frame[column] = frame[column].astype(object)
        frame.loc[row, column] = value
        return frame

    return {
        "missing_exam_hour": ("dataset", with_value("exam_hour", 3, None)),
        "exam_hour_outside_0_23": ("dataset", with_value("exam_hour", 3, 24)),
        "missing_charttime": ("dataset", with_value("charttime", 5, pd.NaT)),
        "duplicate_note_id": ("dataset", with_value("note_id", 1, dataset.loc[0, "note_id"])),
        "missing_column": ("dataset", dataset.drop(columns=["charttime"])),
        "only_three_blocks": ("dataset", dataset.assign(exam_hour=dataset["exam_hour"].map(lambda h: 12 if h in (3, 4, 5, 6) else h))),
    }


@pytest.mark.parametrize("case", ["missing_exam_hour", "exam_hour_outside_0_23", "missing_charttime", "duplicate_note_id",
                                  "missing_column", "only_three_blocks"])
def test_a_problem_in_the_dataset_stops_the_run_and_writes_nothing(setup, case):
    _kind, broken = broken_cases(setup.dataset)[case]
    write_inputs(setup.processed, broken, make_split(setup.dataset))
    with pytest.raises(S.CheckFailed):
        run_script(setup.processed, setup.results)
    assert not (setup.processed / "time_features.parquet").exists()
    assert not list(setup.processed.glob("*.partial"))
    assert not setup.results.exists() or not list(setup.results.iterdir())


def checks_stop_the_run(setup, monkeypatch, name, target, fake):
    monkeypatch.setattr(S, target, fake)
    with pytest.raises(S.CheckFailed, match=name):
        run_script(setup.processed, setup.results)
    assert not (setup.processed / "time_features.parquet").exists()
    assert not setup.results.exists() or not list(setup.results.iterdir())


def test_a_negative_count_from_the_rule_is_caught(setup, monkeypatch):
    def fake(subject_id, charttime):
        values = FEATURES.previous_report_count(subject_id, charttime)
        values.iloc[0] = -1
        return values

    checks_stop_the_run(setup, monkeypatch, "n_prior_reports_is_never_negative", "previous_report_count", fake)


def test_a_count_that_is_not_below_the_number_of_reports_of_the_patient_is_caught(setup, monkeypatch):
    def fake(subject_id, charttime):
        values = FEATURES.previous_report_count(subject_id, charttime)
        position = int(values.to_numpy().argmax())
        values.iloc[position] = int((subject_id == subject_id.iloc[position]).sum())     # as large as the number of reports
        return values

    checks_stop_the_run(setup, monkeypatch, "is_smaller_than_the_number_of_reports", "previous_report_count", fake)


def test_a_rule_that_starts_counting_at_one_is_caught(setup, monkeypatch):
    def fake(subject_id, charttime):
        return FEATURES.previous_report_count(subject_id, charttime) + 1

    checks_stop_the_run(setup, monkeypatch, "every_patient_has_a_first_report", "previous_report_count", fake)


def test_an_unknown_block_name_is_caught(setup, monkeypatch):
    def fake(exam_hour):
        blocks = FEATURES.time_block(exam_hour).astype(object)
        blocks.iloc[0] = "midnight"
        return blocks.astype("string")

    checks_stop_the_run(setup, monkeypatch, "time_block_is_one_of_the_four_blocks", "time_block", fake)


def test_a_patient_without_a_split_stops_the_run(setup):
    split = make_split(setup.dataset)
    write_inputs(setup.processed, setup.dataset, split.iloc[1:])
    with pytest.raises(S.CheckFailed, match="no split"):
        run_script(setup.processed, setup.results)
    assert not (setup.processed / "time_features.parquet").exists()


def test_a_patient_twice_in_the_manifest_stops_the_run(setup):
    split = make_split(setup.dataset)
    write_inputs(setup.processed, setup.dataset, pd.concat([split, split.iloc[:1]], ignore_index=True))
    with pytest.raises(S.CheckFailed, match="Duplicate subject_id"):
        run_script(setup.processed, setup.results)
    assert not (setup.processed / "time_features.parquet").exists()


@pytest.mark.parametrize("missing", ["dataset.parquet", "subject_split.parquet"])
def test_a_missing_input_file_stops_the_run(setup, missing):
    (setup.processed / missing).unlink()
    with pytest.raises(S.CheckFailed, match="not found"):
        run_script(setup.processed, setup.results)


def test_a_run_without_train_reports_stops(setup):
    split = make_split(setup.dataset).assign(split="test")
    write_inputs(setup.processed, setup.dataset, split)
    with pytest.raises(S.CheckFailed, match="no train reports"):
        run_script(setup.processed, setup.results)
    assert not (setup.processed / "time_features.parquet").exists()


# ---------------------------------------------------------------------------------------------------
# overwrite, atomic writing, what is read
# ---------------------------------------------------------------------------------------------------


def test_existing_outputs_are_not_replaced_without_overwrite(setup):
    run_script(setup.processed, setup.results)
    before = (sha(setup.processed / "time_features.parquet"), sha(setup.results / "time_features_summary.json"))
    with pytest.raises(FileExistsError):
        run_script(setup.processed, setup.results)
    assert before == (sha(setup.processed / "time_features.parquet"), sha(setup.results / "time_features_summary.json"))
    run_script(setup.processed, setup.results, overwrite=True)
    again = pq.read_table(setup.processed / "time_features.parquet").to_pandas()
    assert len(again) == len(setup.dataset)
    assert not list(setup.processed.glob("*.partial")) and not list(setup.results.glob("*.partial"))


def test_one_existing_output_is_enough_to_refuse_before_reading(setup):
    setup.results.mkdir()
    (setup.results / "time_features_summary.json").write_text("{}", encoding="utf-8")
    (setup.processed / "dataset.parquet").unlink()                         # would fail later with another error
    with pytest.raises(FileExistsError):
        run_script(setup.processed, setup.results)


def test_a_failed_run_leaves_earlier_outputs_untouched(setup):
    run_script(setup.processed, setup.results)
    before = (sha(setup.processed / "time_features.parquet"), sha(setup.results / "time_features_summary.json"))
    _kind, broken = broken_cases(setup.dataset)["exam_hour_outside_0_23"]
    write_inputs(setup.processed, broken, make_split(setup.dataset))
    with pytest.raises(S.CheckFailed):
        run_script(setup.processed, setup.results, overwrite=True)
    assert before == (sha(setup.processed / "time_features.parquet"), sha(setup.results / "time_features_summary.json"))


def test_a_short_write_is_detected_and_leaves_no_file(setup, monkeypatch):
    original = pq.write_table

    def short(table, where, *args, **kwargs):
        original(table.slice(0, table.num_rows - 1), where, *args, **kwargs)

    monkeypatch.setattr(S.pq, "write_table", short)
    with pytest.raises(S.CheckFailed, match="row count"):
        run_script(setup.processed, setup.results)
    assert not (setup.processed / "time_features.parquet").exists()
    assert not list(setup.processed.glob("*.partial"))
    assert not (setup.results / "time_features_summary.json").exists()


def test_only_the_four_dataset_columns_and_the_two_split_columns_are_read(setup, monkeypatch):
    seen = []
    original = pq.read_table

    def spy(path, *args, **kwargs):
        seen.append((Path(path).name, kwargs.get("columns")))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(S.pq, "read_table", spy)
    run_script(setup.processed, setup.results)
    assert seen == [("dataset.parquet", ["note_id", "subject_id", "charttime", "exam_hour"]),
                    ("subject_split.parquet", ["subject_id", "split"])]


def test_main_reports_a_problem_and_returns_1(setup, monkeypatch, capsys):
    import addenda.config as config

    monkeypatch.setattr(config, "load_config", lambda: SimpleNamespace(processed=setup.processed / "nowhere"))
    assert S.main(["--overwrite"]) == 1
    assert "ERROR" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------
# the F7 groups are defined once
# ---------------------------------------------------------------------------------------------------


def test_prior_report_groups_have_the_documented_edges():
    values = pd.Series([0, 1, 3, 4, 10, 11, 25, 26, 4000])
    groups = FEATURES.prior_report_group(values)
    assert groups.astype(str).tolist() == ["0 (first)", "1-3", "1-3", "4-10", "4-10", "11-25", "11-25", ">25", ">25"]
    assert list(groups.cat.categories) == ["0 (first)", "1-3", "4-10", "11-25", ">25"] == list(FEATURES.PRIOR_REPORT_LABELS)
    assert groups.cat.ordered


def test_the_verification_tool_uses_the_shared_groups():
    tool = load(VERIFY, "verify_f6_f7_test")
    assert list(tool.EDA_G16_UNPLANNED_PCT) == list(FEATURES.PRIOR_REPORT_LABELS)
    assert not hasattr(tool, "BINS") and not hasattr(tool, "LABELS")
    assert tool.prior_report_group is FEATURES.prior_report_group
