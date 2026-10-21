"""Synthetic tests for tools/c3_weak_struct_check.py. No MIMIC data or text is used.

Header lines are written through ``h(label, body)`` and the placeholder through ``BLANK`` so that this file
never looks like report text to the leak guard.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from addenda.text import RULES_VERSION

TOOL = Path(__file__).resolve().parents[1] / "tools" / "c3_weak_struct_check.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("c3_weak_struct_check_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = load_tool()

BLANK = "_" * 3
FILL = "synthetic filler sentence."
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
SPACE2 = " " * 2


def h(label: str, body: str = FILL) -> str:
    return f"{label}: {body}".rstrip()


def text_of(*labels, joiner="\n") -> str:
    return joiner.join(h(label) for label in labels)


STRONG = text_of("INDICATION", "COMPARISON", "TECHNIQUE", "FINDINGS", "IMPRESSION")
TWO_CORE = text_of("FINDINGS", "IMPRESSION")
ONE_CORE = text_of("IMPRESSION")
NO_HEADER = "synthetic text without any header at all"
# two core sections, but one of them has repeated spaces inside the label: the pipeline finds it, the EDA pattern not
SPACED_HISTORY = text_of("CLINICAL" + SPACE2 + "HISTORY", "FINDINGS")
SPACED_ONLY = text_of("CLINICAL" + SPACE2 + "INFORMATION", "TECHNIQUE")


# ---------------------------------------------------------------------------------------------------
# the two definitions
# ---------------------------------------------------------------------------------------------------

def test_the_eda_patterns_are_the_five_core_sections_in_the_pipeline_order():
    assert tuple(W.EDA_PATTERNS) == W.CORE_SECTIONS == ("impression", "findings", "indication_history", "comparison", "technique")


@pytest.mark.parametrize("label,section", [
    ("IMPRESSION", "impression"), ("IMPRESSIONS", "impression"), ("CONCLUSION", "impression"),
    ("FINDING", "findings"), ("FINDINGS", "findings"),
    ("INDICATION", "indication_history"), ("CLINICAL INDICATION", "indication_history"),
    ("HISTORY", "indication_history"), ("CLINICAL HISTORY", "indication_history"),
    ("CLINICAL INFORMATION", "indication_history"), ("REASON FOR EXAM", "indication_history"),
    ("REASON FOR EXAMINATION", "indication_history"),
    ("COMPARISON", "comparison"), ("COMPARISONS", "comparison"), ("TECHNIQUE", "technique"),
])
def test_both_definitions_find_every_label_with_single_spaces(label, section):
    text = h(label)
    assert W.pipeline_core(text) == W.eda_core(text) == frozenset({section})


@pytest.mark.parametrize("text", [STRONG, TWO_CORE, ONE_CORE, NO_HEADER, "", text_of("EXAMINATION", "NOTIFICATION"),
                                  "  " + h("FINDINGS") + "\n\t" + h("IMPRESSION"), "no header\n" + h("HISTORY")])
def test_both_definitions_agree_when_there_is_no_repeated_space_in_a_label(text):
    assert W.pipeline_core(text) == W.eda_core(text)


def test_header_must_start_the_line_in_both_definitions():
    text = "x " + h("FINDINGS") + "\n" + "and " + h("IMPRESSION")
    assert W.pipeline_core(text) == W.eda_core(text) == frozenset()


def test_a_space_before_the_colon_is_accepted_by_both():
    text = "FINDINGS" + " " + ": text\n" + "IMPRESSION" + "\t" + ": text"
    assert W.pipeline_core(text) == W.eda_core(text) == frozenset({"findings", "impression"})


def test_lower_case_labels_are_not_headers_in_either_definition():
    text = h("findings") + "\n" + h("Impression")
    assert W.pipeline_core(text) == W.eda_core(text) == frozenset()


def test_repeated_spaces_inside_a_label_are_the_deliberate_difference():
    assert W.pipeline_core(SPACED_HISTORY) == frozenset({"findings", "indication_history"})
    assert W.eda_core(SPACED_HISTORY) == frozenset({"findings"})
    assert W.has_repeated_spaces(SPACED_HISTORY, "indication_history")
    assert not W.has_repeated_spaces(SPACED_HISTORY, "findings")


def test_has_repeated_spaces_looks_only_at_headers_of_the_asked_section():
    text = text_of("CLINICAL" + SPACE2 + "HISTORY", "IMPRESSION")
    assert W.has_repeated_spaces(text, "indication_history")
    assert not W.has_repeated_spaces(text, "impression")
    assert not W.has_repeated_spaces(h("HISTORY"), "indication_history")


# ---------------------------------------------------------------------------------------------------
# the tally
# ---------------------------------------------------------------------------------------------------

def tally_of(texts) -> "W.Tally":
    tally = W.Tally()
    for text in texts:
        tally.add(text)
    return tally


def test_the_tally_counts_each_definition_and_where_they_differ():
    # SPACED_HISTORY: two core sections for the pipeline (not weak), one for the EDA (weak)
    # SPACED_ONLY:    two core sections for the pipeline (not weak), one for the EDA (weak)
    tally = tally_of([STRONG, TWO_CORE, ONE_CORE, NO_HEADER, SPACED_HISTORY, SPACED_ONLY, SPACED_ONLY])
    assert tally.reports == 7
    assert tally.weak_pipeline == 2                   # ONE_CORE, NO_HEADER
    assert tally.weak_eda == 5                        # + the three reports with a spaced label
    assert tally.weak_only_eda == 3 and tally.weak_only_pipeline == 0
    assert tally.found_only_by_pipeline == {"repeated_spaces_in_label": 3, "other": 0}
    assert tally.sections_found_only_by_pipeline == {
        "impression": 0, "findings": 0, "indication_history": 3, "comparison": 0, "technique": 0}
    assert tally.found_only_by_eda == 0


def test_the_tally_keeps_no_text():
    tally = tally_of([STRONG, SPACED_HISTORY])
    assert all(isinstance(value, (int, dict)) for value in vars(tally).values())
    assert FILL not in json.dumps(vars(tally))


# ---------------------------------------------------------------------------------------------------
# what may be printed
# ---------------------------------------------------------------------------------------------------

def tally_with(**values) -> "W.Tally":
    tally = W.Tally()
    for key, value in values.items():
        setattr(tally, key, value)
    return tally


def small_integers(node, path=""):
    """Every plain integer from 1 to 9 in a nested result (booleans are not counts)."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from small_integers(value, f"{path}/{key}")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


def test_the_net_difference_is_shown_only_when_it_is_zero_or_large():
    assert W.shown_difference(0) == 0
    assert W.shown_difference(11) == 11 and W.shown_difference(-10) == -10
    hidden = {W.shown_difference(small) for small in (1, 5, 9, -1, -9)}
    assert len(hidden) == 1 and isinstance(hidden.pop(), str)          # the same text for every small size


def test_the_disagreement_is_shown_only_when_no_direction_is_a_small_cell():
    assert W.shown_disagreement(0, 0) == 0
    assert W.shown_disagreement(12, 23) == 35
    for only_pipeline, only_eda in [(0, 11), (3, 20), (20, 3), (0, 5), (9, 9), (10, 9)]:
        assert isinstance(W.shown_disagreement(only_pipeline, only_eda), str)


@pytest.mark.parametrize("weak_pipeline,weak_eda,only_pipeline,only_eda", [
    (65_444, 65_455, 0, 11), (65_444, 65_444, 0, 0), (65_444, 65_447, 2, 5), (65_444, 65_480, 12, 48),
    (65_444, 65_440, 5, 1), (65_444, 65_444, 7, 7),
])
def test_the_shareable_result_has_no_small_cell_and_no_derivable_one(weak_pipeline, weak_eda, only_pipeline, only_eda):
    tally = tally_with(reports=1_000_000, weak_pipeline=weak_pipeline, weak_eda=weak_eda,
                       weak_only_pipeline=only_pipeline, weak_only_eda=only_eda,
                       found_only_by_pipeline={"repeated_spaces_in_label": 4, "other": 25}, found_only_by_eda=9)
    result = W.shareable(tally)
    assert list(small_integers(result)) == []
    assert result["core_section_found_by_the_pipeline_only"] == {"label_has_repeated_spaces": "<10", "other_reason": 25}
    assert result["core_section_found_by_the_EDA_patterns_only"] == "<10"
    # the exact one-direction counts never appear in the shareable part
    assert "weak_only_pipeline" not in json.dumps(result) and "weak_only_eda" not in json.dumps(result)


def test_the_eda_total_on_our_texts_is_hidden_when_it_differs_by_a_small_amount():
    near = W.shareable(tally_with(reports=10, weak_pipeline=65_444, weak_eda=65_447))
    assert "65,447" not in json.dumps(near) and "65447" not in json.dumps(near)
    same = W.shareable(tally_with(reports=10, weak_pipeline=65_444, weak_eda=65_444))
    assert same["weak_struct_EDA_6_4b_patterns_on_the_same_texts"] == 65_444
    full = W.shareable(tally_with(reports=10, weak_pipeline=65_444, weak_eda=65_455))
    assert full["weak_struct_EDA_6_4b_patterns_on_the_same_texts"] == 65_455
    assert full["net_difference_EDA_patterns_minus_pipeline"] == 11


def test_the_check_against_the_run_of_script_08():
    assert W.shareable(tally_with(reports=1, weak_pipeline=W.PIPELINE_WEAK_STRUCT))["weak_struct_pipeline_equals_the_run_of_script_08"]
    assert not W.shareable(tally_with(reports=1, weak_pipeline=W.PIPELINE_WEAK_STRUCT + 1))["weak_struct_pipeline_equals_the_run_of_script_08"]


# ---------------------------------------------------------------------------------------------------
# end to end on a small synthetic dataset
# ---------------------------------------------------------------------------------------------------

# note, subject, split, addendum_only, text
ROWS = [
    ("n0", 1, "train", 0, STRONG),
    ("n1", 1, "train", 0, ONE_CORE),
    ("n2", 2, "train", 0, SPACED_HISTORY),
    ("n3", 2, "train", 1, ""),                  # addendum-only: out of scope
    ("n4", 3, "validation", 0, SPACED_HISTORY),  # not train: out of scope
    ("n5", 4, "test", 0, NO_HEADER),             # not train: out of scope
    ("n6", 5, "train", 0, NO_HEADER),
    ("n7", 5, "train", 0, SPACED_ONLY),
]
IN_SCOPE = ["n0", "n1", "n2", "n6", "n7"]


def write_dataset(processed: Path, rows=ROWS, rule="R1"):
    processed.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["note_id", "subject_id", "split", "addendum_only", "text"])
    dataset = pd.DataFrame({
        "note_id": frame["note_id"], "subject_id": frame["subject_id"],
        "main_exam_name": "EXAM", "modality_group": "mod", "n_regular_exam_lines": pd.Series([1] * len(frame), dtype="int32"),
    })
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), processed / "dataset.parquet")
    pq.write_table(pa.Table.from_pandas(frame[["subject_id", "split"]].drop_duplicates(), preserve_index=False),
                   processed / "subject_split.parquet")
    texts = list(frame["text"])
    table = pa.table({
        "note_id": pa.array(frame["note_id"], pa.large_string()),
        "text_clean": pa.array(texts, pa.large_string()),
        "addendum_only_report": pa.array(frame["addendum_only"], pa.int8()),
        "text_n_words_clean": pa.array([len(t.split()) for t in texts], pa.int32()),
        "rules_version": pa.array([RULES_VERSION] * len(frame), pa.string()),
        "cleaning_rule": pa.array([rule] * len(frame), pa.string()),
    })
    pq.write_table(table, processed / ("text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet"))


def test_only_train_reports_without_addendum_only_ones_are_analysed(tmp_path):
    write_dataset(tmp_path)
    tally = W.scan(tmp_path, "R1", log=QUIET)
    expected = tally_of([text for note, _s, _p, _a, text in ROWS if note in IN_SCOPE])
    assert tally.reports == len(IN_SCOPE)
    assert vars(tally) == vars(expected)
    assert tally.weak_pipeline == 2 and tally.weak_eda == 4       # ONE_CORE, NO_HEADER  vs  + the two spaced labels


def test_the_result_does_not_depend_on_the_batch_size(tmp_path):
    write_dataset(tmp_path)
    results = [vars(W.scan(tmp_path, "R1", batch_size=size, log=QUIET)) for size in (1, 3, 100)]
    assert results[0] == results[1] == results[2]


def test_the_smoke_test_reads_only_the_first_batches(tmp_path):
    write_dataset(tmp_path)
    tally = W.scan(tmp_path, "R1", batch_size=2, max_batches=2, log=QUIET)     # n0 to n3
    assert tally.reports == 3                                                 # n3 is addendum-only


def test_a_missing_sidecar_stops_the_tool(tmp_path):
    write_dataset(tmp_path)
    with pytest.raises(SystemExit, match="not found"):
        W.scan(tmp_path, "R2", log=QUIET)


def test_r2_reads_its_own_file(tmp_path):
    write_dataset(tmp_path, rule="R2")
    assert W.scan(tmp_path, "R2", log=QUIET).reports == len(IN_SCOPE)


def test_main_prints_only_aggregates_and_writes_the_exact_numbers_locally(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    monkeypatch.setattr("addenda.config.load_config", lambda *a, **k: SimpleNamespace(processed=str(tmp_path)))
    assert W.main([]) == 0
    printed = capsys.readouterr().out
    block = printed.split("########## COLA ISTO NO CHAT (so agregados) ##########")[1].split("########## FIM ##########")[0]
    shared = json.loads(block)
    # the two totals of this tiny synthetic dataset are small numbers; real totals are large
    assert [p for p in small_integers(shared) if p not in ("/reports_in_scope", "/weak_struct_pipeline_C3_v1")] == []
    visible = printed.replace(str(tmp_path), "<tmp>")
    for secret in ("n0", "n7", FILL, "CLINICAL", "HISTORY", "subject"):
        assert secret not in visible
    local = json.loads((tmp_path / "c3_weak_struct_check_R1_exact_local_only.json").read_text(encoding="utf-8"))
    assert local["exact_local_only"]["weak_only_eda"] == 2
    assert local["exact_local_only"]["found_only_by_pipeline"] == {"repeated_spaces_in_label": 2, "other": 0}
    assert shared["reports_in_scope"] == len(IN_SCOPE)


def test_the_smoke_test_writes_a_separate_local_file(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    monkeypatch.setattr("addenda.config.load_config", lambda *a, **k: SimpleNamespace(processed=str(tmp_path)))
    assert W.main(["--max-batches", "1", "--batch-size", "4"]) == 0
    capsys.readouterr()
    assert (tmp_path / "c3_weak_struct_check_R1_smoke_exact_local_only.json").is_file()
    assert not (tmp_path / "c3_weak_struct_check_R1_exact_local_only.json").exists()
