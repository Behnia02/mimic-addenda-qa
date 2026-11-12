"""Section-aware B3 (B3-sec, protocol 6j) on synthetic data: section split, feature budget, run order and writing rules."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from _models_synthetic import COLON, make_reports, write_processed
from addenda.models import b3_sections as B
from addenda.models.settings import B3_CHAR_MAX, B3_WORD_MAX

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def header(label):
    return f"{label}{COLON}"                 # headers built at run time (the leak guard scans source lines)


def test_split_puts_each_section_in_its_part_and_drops_only_the_two_labels():
    text = (f"exam line\n{header('INDICATION')} pain\n{header('FINDINGS')} lungs clear\n"
            f"{header('IMPRESSION')} no acute process\n{header('RECOMMENDATION')} follow up")
    impression, findings, other = B.split_parts(text)
    assert impression == "no acute process"
    assert findings == "lungs clear"
    assert "exam line" in other and "pain" in other and "follow up" in other
    assert "lungs" not in other and "acute" not in other
    words = set(text.replace(COLON, " ").split()) - {"IMPRESSION", "FINDINGS"}
    assert words <= set(" ".join((impression, findings, other)).replace(COLON, " ").split())   # no text is lost


def test_report_without_headers_goes_entirely_to_other():
    assert B.split_parts("no headers at all") == ("", "", "no headers at all")
    assert B.split_parts(None) == ("", "", "")


def test_repeated_impression_headers_are_joined_in_reading_order():
    text = f"{header('IMPRESSION')} first\n{header('FINDINGS')} middle\n{header('IMPRESSION')} second"
    assert B.split_parts(text)[0] == "first\nsecond"


def test_feature_budget_is_not_larger_than_b3():
    assert B.PER_VECTORISER * 2 * len(B.PARTS) <= B3_WORD_MAX + B3_CHAR_MAX
    assert B.settings()["b3sec_total_feature_cap"] <= B3_WORD_MAX + B3_CHAR_MAX


def test_empty_part_gives_zero_columns_instead_of_an_error():
    texts = np.array([[f"lungs clear {i % 3}", f"no effusion {i % 4}", ""] for i in range(40)], dtype=object)
    vectoriser = B.SectionedVectoriser(per=50)
    fitted = vectoriser.fit_transform(texts)
    sizes = vectoriser.vocabulary_sizes()
    assert sizes["other word"] == 0 and sizes["other char"] == 0
    assert fitted.shape == (40, sum(sizes.values())) and fitted.shape[1] <= 6 * 50
    assert vectoriser.transform(texts[:5]).shape == (5, fitted.shape[1])


def test_adoption_rule_needs_two_of_three_outcomes():
    def rows(diffs):
        return [{"outcome": o, "capacity_%": 3, "metric": "recall_%", "B3-sec - B3 TF-IDF LR": d}
                for o, d in zip(("reference", "c1", "c3"), diffs)]
    assert B.adoption(rows([(1.2, 0.3, 2.0), (1.0, 0.1, 1.9), (0.2, -0.5, 0.9)]), "B3-sec")["adopt"]
    assert not B.adoption(rows([(1.2, 0.3, 2.0), (0.9, 0.1, 1.9), (1.5, -0.1, 3.0)]), "B3-sec")["adopt"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("baselines_b3sec_test", SCRIPTS / "11_baselines.py")
    s11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s11)
    saved_prefix = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""
    root = tmp_path_factory.mktemp("b3sec")
    frame = make_reports(n=3000, n_subjects=900, seed=12)
    frame["text_clean"] = [f"{header('INDICATION')} pain {i % 7}\n" + t for i, t in enumerate(frame["text_clean"])]
    processed = write_processed(root / "processed", frame)
    with pytest.raises(s11.D.CheckFailed):                 # the main B3 run must exist first
        s11.run_b3sec(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s11.run(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    yield s11, root, processed
    s11.S.EXPECTED_FOLD_HASH_PREFIX = saved_prefix


def test_b3sec_writes_its_file_with_the_decision_and_changes_b3(runs):
    s11, root, processed = runs
    out = s11.run_b3sec(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    content = json.loads((root / "results" / "models" / "b3_sections_cv.json").read_text())
    assert content["reference_model"] == "B3 TF-IDF LR" and content["variant"]["b3sec_version"] == B.B3SEC_VERSION
    assert isinstance(content["decision"]["adopt"], bool)
    assert set(out["table"]["model"]) == {"B1 exam-name", "B3 TF-IDF LR", "B3-sec"}
    assert all(v == 100.0 for v in out["shares"].values())       # every synthetic report has all three parts
    assert any(not np.allclose(out["oof"][("B3-sec", o)], out["oof"][("B3 TF-IDF LR", o)]) for o in s11.S.OUTCOMES)
    with pytest.raises(FileExistsError):
        s11.run_b3sec(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    again = s11.run_b3sec(processed, root / "results", root, None, True, n_boot=10, prov=PROV_OK, log=QUIET)
    for o in s11.S.OUTCOMES:                                   # resumes from checkpoints identically
        assert np.array_equal(again["oof"][("B3-sec", o)], out["oof"][("B3-sec", o)])


def test_debug_b3sec_writes_nothing(runs):
    s11, root, processed = runs
    models = root / "results" / "models"
    before = sorted(p.name for p in models.iterdir()) if models.exists() else []
    s11.run(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s11.run_b3sec(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert (sorted(p.name for p in models.iterdir()) if models.exists() else []) == before
