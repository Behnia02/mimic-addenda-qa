import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "07_c1_evidence_counts.py"
KW = "ADDENDUM"  # guard:allow synthetic test keyword, no real MIMIC text
SEC = ("COMPARISON", "FINDINGS")  # guard:allow synthetic section labels, no real MIMIC text
FILLER = " ".join(f"word{i}" for i in range(25)) + "."


def load():
    spec = importlib.util.spec_from_file_location("c1_evidence_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EV = load()


def flags(case):
    return EV.classify_report(f"{FILLER} {case}")


def test_text_without_keywords_has_no_flags():
    assert not any(flags("Impression normal.").values())


def test_plain_header_cut_under_both_rules():
    f = flags(f"Impression normal.\n{KW}: later text here.")
    assert f["R1_cut"] and f["R2_cut"]
    assert not f["R1_cut_paragraph_header"]
    assert not f["R1_cut_header_form_announcement"]
    assert not f["R1_cut_mid_sentence"]


def test_header_form_announcement_is_cut_and_counted():
    f = flags(f"Impression normal.\n{KW}: will follow once prior images are available.")
    assert f["R1_cut"] and f["R2_cut"]
    assert f["R1_cut_header_form_announcement"]


def test_uppercase_announcement_at_paragraph_start_is_cut_and_counted():
    f = flags(f"Impression normal.\n\n{KW} TO FOLLOW after comparison with prior.")
    assert f["R1_cut_paragraph_header"]
    assert f["R1_cut_header_form_announcement"]


def test_cut_with_conditional_wording_is_counted():
    f = flags(f"Impression normal.\n{KW}: new nodule; follow-up may be considered.")
    assert f["R1_cut"] and f["R1_cut_header_form_announcement"]


def test_mid_sentence_colon_is_counted():
    f = flags(f"Impression normal. An {KW.lower()} will follow regarding the following: liver lesion.")
    assert f["R1_cut_mid_sentence"]


def test_upper_case_prefix_is_not_counted_as_mid_sentence():
    f = flags(f"Impression normal.\nCARDIAC {KW}: later text.")
    assert f["R1_cut"]
    assert not f["R1_cut_mid_sentence"]


def test_recognised_attending_header_differs_between_rules():
    f = flags(f"Impression normal.\n{KW} AT ATTENDING REVIEW: I agree.")
    assert f["attending_colon_header_recognised"]
    assert f["any_attending_review_mention"]
    assert f["R2_cut"] and not f["R1_cut"]


@pytest.mark.parametrize("label", ["(ATTENDING REVIEW)", "- ATTENDING REVIEW"])
def test_punctuated_attending_header_is_counted(label):
    f = flags(f"Impression normal.\n{KW} {label}: I agree.")
    assert f["attending_header_with_punctuation"]
    assert not f["attending_colon_header_recognised"]


def test_paragraph_attending_header_without_colon_is_counted():
    f = flags(f"Impression normal.\n\n{KW} AT ATTENDING REVIEW I agree.")
    assert f["attending_paragraph_header_without_colon"]
    assert f["R1_cut"]


def test_attending_review_without_keyword_is_counted():
    f = flags("Impression normal.\nATTENDING REVIEW: I agree.")
    assert f["attending_review_without_addendum_keyword"]
    assert not f["R1_cut"] and not f["R2_cut"]


def test_long_label_header_is_counted():
    f = flags(f"Impression normal.\n{KW.title()} regarding comparison with the outside study from another hospital: later text.")
    assert f["long_label_header_not_recognised"]
    assert not f["R1_cut"]


def test_reference_removed_and_kept_by_future_word():
    removed = flags(f"Impression normal. See {KW.lower()}. Stable.")
    kept = flags(f"Impression normal. See {KW.lower()} regarding the nodule, which may be benign. Stable.")
    assert removed["reference_removed"] and not removed["reference_kept_by_future_word"]
    assert kept["reference_kept_by_future_word"] and not kept["reference_removed"]


def test_reference_removal_across_section_headers_is_counted():
    f = flags(f"{SEC[0]}: None\n{SEC[1]}: See {KW.lower()}. Stable.")
    assert f["reference_removal_spans_line_break"]


@pytest.mark.parametrize(
    "case",
    [
        f"Nodule measures 4.5 mm, see {KW.lower()} for details. Stable.",
        f"Discussed with Dr. Smith, see {KW.lower()}. Stable.",
    ],
)
def test_reference_removal_splitting_decimal_or_abbreviation_is_counted(case):
    assert flags(case)["reference_removal_splits_decimal_or_abbreviation"]


def test_reference_categories_only_for_reports_without_a_cut():
    f = flags(f"Impression normal. See {KW.lower()}.\n{KW}: later text.")
    assert f["R1_cut"]
    assert not f["reference_removed"]


def test_small_counts_are_suppressed():
    assert EV.suppress(4) == "<10"
    assert EV.suppress(0) == 0
    assert EV.suppress(12) == 12


def test_main_uses_train_only_and_writes_aggregates(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    repo = tmp_path / "repo"
    processed.mkdir()
    (repo / "results").mkdir(parents=True)
    texts = [f"{FILLER} Impression.\n{KW}: later text."] * 12 + [f"{FILLER} Impression normal."] * 12
    pd.DataFrame({
        "subject_id": [str(i) for i in range(24)],
        "text": texts,
    }).to_parquet(processed / "dataset.parquet", index=False)
    pd.DataFrame({
        "subject_id": [str(i) for i in range(24)],
        "split": ["train"] * 12 + ["validation"] * 12,
    }).to_parquet(processed / "subject_split.parquet", index=False)

    config = importlib.import_module("addenda.config")
    monkeypatch.setattr(config, "load_config", lambda: SimpleNamespace(processed=str(processed)))
    monkeypatch.setattr(EV, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["07_c1_evidence_counts.py"])
    EV.main()

    result = json.loads((repo / "results" / "c1_evidence_counts.json").read_text())
    assert result["n_train"] == 12
    assert result["counts"]["R1_cut"] == 12
    assert set(result) == {"script_version", "rules_version", "scope", "n_train", "counts"}
    assert all(not isinstance(v, dict) for v in result["counts"].values())