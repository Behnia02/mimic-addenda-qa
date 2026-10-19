"""The committed summary of the time features F6 and F7 (results/time_features_summary.json).

scripts/09_time_features.py is not part of the build, so a rebuild or a new split does not refresh its summary. These
tests make a stale, hand-edited or incomplete summary fail: they tie the committed file to the rules (addenda.features),
to the build and split summaries, to the small-cell rule and to the leak guard. They look at the committed file only; the
script itself is tested on synthetic data in tests/test_time_features_script.py.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from addenda.features import FEATURES_VERSION, PRIOR_REPORT_LABELS, TIME_BLOCK_NAMES

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
SUMMARY = RESULTS / "time_features_summary.json"
STALE = "the summary is stale or edited: run `python scripts/09_time_features.py --overwrite` and review the result"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def summary() -> dict:
    assert SUMMARY.is_file(), "results/time_features_summary.json is missing (run scripts/09_time_features.py)"
    return load(SUMMARY.name)


def test_the_summary_describes_the_final_rules(summary):
    assert summary["features_version"] == FEATURES_VERSION, STALE
    assert summary["provisional"] is False
    assert summary["output_file"] == "time_features.parquet"
    assert summary["output_columns"] == ["note_id", "features_version", "time_block", "n_prior_reports"]


def test_the_script_read_no_text_and_no_outcome(summary):
    assert summary["columns_read_from_dataset"] == ["note_id", "subject_id", "charttime", "exam_hour"]


def test_every_integrity_check_is_true(summary):
    for group in ("checks", "soft_checks"):
        assert summary[group], f"{group} is empty"
        failed = sorted(name for name, ok in summary[group].items() if ok is not True)
        assert not failed, f"{group} not true: {failed}"


def test_the_summary_is_tied_to_the_build_and_the_split(summary):
    build = load("build_summary.json")
    split = load("split_summary.json")
    assert summary["n_rows"] == build["dataset"]["eligible_rows"], STALE
    assert summary["n_train_reports"] == split["partitions"]["train"]["reports"], STALE


@pytest.mark.parametrize(
    "key, labels",
    [("time_block_train", TIME_BLOCK_NAMES), ("n_prior_reports_train", PRIOR_REPORT_LABELS)],
)
def test_each_breakdown_adds_up_to_the_train_reports(summary, key, labels):
    """Nothing is pooled in the committed file; a summary with a pooled cell needs its own review."""
    part = summary[key]
    n_train = summary["n_train_reports"]
    assert part["order"] == list(labels), STALE
    assert part["pooled_categories"] == [] and part["zero_categories"] == [] and part["marginals_shown"] is True
    assert sorted(part["counts"]) == sorted(labels)
    assert sorted(part["share_pct"]) == sorted(labels)
    assert all(isinstance(count, int) and count >= 10 for count in part["counts"].values())
    assert sum(part["counts"].values()) == n_train
    for label in labels:
        assert part["share_pct"][label] == pytest.approx(round(100 * part["counts"][label] / n_train, 3), abs=1e-9)
    assert sum(part["share_pct"].values()) == pytest.approx(100, abs=0.01)


def test_the_summary_passes_the_repository_leak_guard():
    spec = importlib.util.spec_from_file_location("repo_guard_for_time_features", REPO / "tools" / "guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    text = SUMMARY.read_text(encoding="utf-8")
    assert guard.check_results_table("results/time_features_summary.json", text) == []
    assert guard.scan_text(text, "results/time_features_summary.json") == []
