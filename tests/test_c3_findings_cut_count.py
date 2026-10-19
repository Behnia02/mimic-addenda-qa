"""Synthetic tests for tools/c3_findings_cut_count.py. No MIMIC data or text is used.

Header lines are written through ``h(label, body)`` so that this file never looks like report text to the leak guard.
"""

import csv
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from addenda import sections as SEC
from addenda.small_cells import POOLED_LABEL
from addenda.text import RULES_VERSION

TOOL = Path(__file__).resolve().parents[1] / "tools" / "c3_findings_cut_count.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("c3_findings_cut_count_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = load_tool()
V = C.V

FILL = "synthetic filler sentence."
QUIET = lambda *_args, **_kwargs: None      # noqa: E731


def h(label: str, body: str = FILL) -> str:
    return f"{label}: {body}".rstrip()


def text_of(*labels, joiner="\n") -> str:
    return joiner.join(h(label) for label in labels)


NOT_CUT = text_of("INDICATION", "FINDINGS", "IMPRESSION")
AT_THE_END = text_of("INDICATION", "FINDINGS")
INSIDE = text_of("FINDINGS", "SUBHEAD", "IMPRESSION")
INSIDE_FALLBACK = text_of("FINDINGS", "SUBHEAD", "TECHNIQUE")            # no impression: the findings are the model input
TRAILING = text_of("FINDINGS", "SIGNED")
NO_FINDINGS = text_of("INDICATION", "IMPRESSION")
EMPTY_FINDINGS = h("FINDINGS", "") + "\n" + h("IMPRESSION")
NO_HEADER = "synthetic text without any header at all"


# ---------------------------------------------------------------------------------------------------
# one report
# ---------------------------------------------------------------------------------------------------


def test_findings_that_end_at_a_canonical_header_or_at_the_end_are_not_cut():
    for text in (NOT_CUT, AT_THE_END, text_of("FINDINGS", "COMPARISON"), text_of("FINDING", "RECOMMENDATION")):
        cut = C.classify_findings(text)
        assert (cut.category, cut.label, cut.lost_share) == ("not_cut", None, None)


def test_texts_without_usable_findings_give_none():
    for text in (NO_FINDINGS, EMPTY_FINDINGS, NO_HEADER, "", text_of("IMPRESSION"), h("findings") + "\n" + h("IMPRESSION")):
        assert C.classify_findings(text) is None


def test_a_header_that_is_not_a_canonical_section_after_the_findings_cuts_them():
    cut = C.classify_findings(INSIDE)
    assert (cut.category, cut.label) == ("cut_inside", "SUBHEAD")
    cut = C.classify_findings(TRAILING)
    assert (cut.category, cut.label, cut.lost_share) == ("cut_trailing", "SIGNED", None)


def test_the_label_is_the_first_header_after_the_findings_even_when_several_follow():
    text = text_of("FINDINGS", "FIRST", "SECOND", "IMPRESSION")
    cut = C.classify_findings(text)
    assert (cut.category, cut.label) == ("cut_inside", "FIRST")


def test_ordinary_lines_with_a_colon_are_not_headers_and_do_not_cut():
    text = h("FINDINGS") + "\nlungs: clear\nChest: normal\n" + h("IMPRESSION")
    assert C.classify_findings(text).category == "not_cut"


def test_lost_share_is_the_part_after_the_cut_of_the_text_up_to_the_next_canonical_header():
    text = "\n".join([h("FINDINGS", "aaaa bbbb"), h("SUBHEAD", "cccc dddd eeee ffff"), h("IMPRESSION", "x")])
    end_of_header = text.index(":") + 1
    cut_at = text.index("SUBHEAD")
    next_at = text.index("IMPRESSION")
    expected = (next_at - cut_at) / (next_at - end_of_header)
    assert C.classify_findings(text).lost_share == pytest.approx(expected)
    assert 0 < expected < 1


def test_lost_share_counts_the_whole_chain_of_unmapped_headers():
    text = "\n".join([h("FINDINGS", "aaaa"), h("ONE", "bb"), h("TWO", "cc"), h("IMPRESSION", "x")])
    cut_at, next_at, end_of_header = text.index("ONE"), text.index("IMPRESSION"), text.index(":") + 1
    assert C.classify_findings(text).lost_share == pytest.approx((next_at - cut_at) / (next_at - end_of_header))


def test_findings_are_the_model_input_only_when_the_impression_has_no_text():
    assert C.classify_findings(INSIDE).findings_are_the_input is False
    assert C.classify_findings(NOT_CUT).findings_are_the_input is False
    for text in (INSIDE_FALLBACK, TRAILING, AT_THE_END, h("FINDINGS") + "\n" + h("IMPRESSION", "")):
        assert C.classify_findings(text).findings_are_the_input is True


def test_with_several_findings_sections_the_first_inside_cut_decides_then_the_first_trailing_one():
    inside_after_trailing = text_of("FINDINGS", "IMPRESSION", "FINDINGS", "SIGNED") + "\n" + h("FINDINGS") + "\n" + h("SUBHEAD") + "\n" + h("TECHNIQUE")
    assert C.classify_findings(inside_after_trailing).category == "cut_inside"
    both = text_of("FINDINGS", "SUBHEAD", "IMPRESSION", "FINDINGS", "SIGNED")            # an inside cut, then a trailing one
    cut = C.classify_findings(both)
    assert (cut.category, cut.label) == ("cut_inside", "SUBHEAD")
    only_trailing = text_of("FINDINGS", "IMPRESSION", "FINDINGS", "SIGNED")
    cut = C.classify_findings(only_trailing)
    assert (cut.category, cut.label) == ("cut_trailing", "SIGNED")
    assert C.classify_findings(text_of("FINDINGS", "IMPRESSION", "FINDINGS", "IMPRESSION")).category == "not_cut"


def reference(text):
    """The definition written a second way (flat list, no indexes into the sections) for the fuzz test."""
    headers = SEC.find_headers(text)
    chunks = []
    for i, header in enumerate(headers):
        stop = headers[i + 1].start if i + 1 < len(headers) else len(text)
        chunks.append((header, text[header.end:stop]))
    kinds = []
    for i, (header, body) in enumerate(chunks):
        if header.section != "findings" or not body.strip():
            continue
        rest = chunks[i + 1:]
        if not rest or rest[0][0].section is not None:
            kinds.append(("not_cut", None))
        elif any(other.section is not None for other, _ in rest):
            kinds.append(("cut_inside", rest[0][0].label))
        else:
            kinds.append(("cut_trailing", rest[0][0].label))
    if not kinds:
        return None
    for wanted in ("cut_inside", "cut_trailing"):
        for kind, label in kinds:
            if kind == wanted:
                return wanted, label
    return "not_cut", None


def test_random_texts_agree_with_a_second_writing_of_the_definition():
    rng = random.Random(20261019)
    labels = ["FINDINGS", "FINDING", "IMPRESSION", "TECHNIQUE", "COMPARISON", "SUBA", "SUBB", "SIGNED", "CHEST"]
    seen = Counter()
    for _ in range(600):
        parts = []
        for _ in range(rng.randint(0, 7)):
            label = rng.choice(labels)
            parts.append(h(label, rng.choice(["", FILL, FILL + " " + FILL])))
        text = rng.choice(["", "preamble text\n"]) + "\n".join(parts)
        expected = reference(text)
        got = C.classify_findings(text)
        assert (got and (got.category, got.label)) == (expected and (expected[0], expected[1])) or (got is None and expected is None)
        seen[expected[0] if expected else "none"] += 1
        fallback = SEC.profile_sections(text).input_source == "findings"
        if got is not None:
            assert got.findings_are_the_input == fallback
            if got.category == "cut_inside":
                assert 0 < got.lost_share < 1
    assert all(seen[name] > 20 for name in ("cut_inside", "cut_trailing", "not_cut", "none")), seen


# ---------------------------------------------------------------------------------------------------
# the tally
# ---------------------------------------------------------------------------------------------------


def tally_of(texts, sample_ids=()):
    tally = C.Tally(sample_ids=frozenset(sample_ids))
    for number, text in enumerate(texts):
        tally.add(f"n{number}", text)
    return tally


def test_the_tally_counts_the_categories_and_the_findings_input_group():
    tally = tally_of([NOT_CUT, INSIDE, INSIDE, INSIDE_FALLBACK, TRAILING, NO_FINDINGS, EMPTY_FINDINGS, NO_HEADER])
    assert tally.scope_reports == 8
    assert tally.with_findings.categories == Counter(not_cut=1, cut_inside=3, cut_trailing=1)
    assert tally.with_findings.labels_inside == Counter(SUBHEAD=3)
    assert tally.with_findings.labels_trailing == Counter(SIGNED=1)
    assert len(tally.with_findings.lost_shares) == 3
    assert tally.findings_input.categories == Counter(cut_inside=1, cut_trailing=1)          # INSIDE_FALLBACK, TRAILING
    assert tally.findings_input.reports == 2


def test_the_tally_keeps_no_text_and_only_the_asked_note_ids():
    tally = tally_of([NOT_CUT, INSIDE, NO_FINDINGS], sample_ids={"n1", "n2"})
    assert tally.sample_category == {"n1": "cut_inside", "n2": "no_findings"}
    assert FILL not in json.dumps(tally.sample_category) and FILL not in repr(vars(tally.with_findings))


# ---------------------------------------------------------------------------------------------------
# what may be printed
# ---------------------------------------------------------------------------------------------------


def small_integers(node, path=""):
    """Every plain integer from 1 to 9 in a nested result (booleans are not counts)."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from small_integers(value, f"{path}/{key}")
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from small_integers(value, f"{path}[{index}]")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


def big_tally(inside=900, trailing=40, not_cut=5000, labels=None, trailing_labels=None) -> "C.Tally":
    tally = C.Tally(scope_reports=1_000_000)
    for group in (tally.with_findings, tally.findings_input):
        group.categories.update({"cut_inside": inside, "cut_trailing": trailing, "not_cut": not_cut})
        group.labels_inside.update(labels or {"CHEST": 600, "ABDOMEN": 250, "RARE ONE": 3, "RARE TWO": 2})
        group.labels_trailing.update(trailing_labels or {"SIGNED": 40})
        group.lost_shares.extend([0.1 * (k % 9 + 1) for k in range(inside)])
    return tally


def test_a_small_category_is_pooled_so_that_it_cannot_be_calculated():
    shared = C.shareable(big_tally(inside=900, trailing=5, not_cut=5000), "R1")
    summary = shared["all_reports_with_findings_text"]
    assert list(small_integers(shared)) == []
    assert "cut_trailing" not in summary["how_the_findings_end"]            # pooled together with other cells
    assert POOLED_LABEL in summary["how_the_findings_end"]
    assert summary["reports"] == 5905


def test_labels_are_shown_only_above_the_threshold_and_the_rest_is_pooled_in_one_row():
    shared = C.shareable(big_tally(), "R1", min_label_reports=100)
    table = shared["all_reports_with_findings_text"]["labels_that_end_the_findings_cut_inside"]
    # the rest (3 + 2 reports) is a small cell: it is hidden together with the smallest listed label
    assert list(table.items()) == [("CHEST", 600), ("ABDOMEN", "hidden"), (C.OTHER_LABELS, "<10")]
    text = json.dumps(shared)
    assert "RARE ONE" not in text and "RARE TWO" not in text
    assert list(small_integers(shared)) == []


def test_a_small_rest_is_hidden_together_with_the_smallest_listed_label_so_it_cannot_be_calculated():
    table = C.label_table(Counter({"CHEST": 600, "ABDOMEN": 250, "LUNGS": 120, "RARE": 4}), 100, 25)
    assert table == [["CHEST", 600], ["ABDOMEN", 250], ["LUNGS", "hidden"], [C.OTHER_LABELS, "<10"]]
    assert "RARE" not in json.dumps(table)
    large_rest = C.label_table(Counter({"CHEST": 600, "RARE": 40, "OTHER RARE": 30}), 100, 25)
    assert large_rest == [["CHEST", 600], [C.OTHER_LABELS, 70]]
    no_rest = C.label_table(Counter({"CHEST": 600, "ABDOMEN": 250}), 100, 25)
    assert no_rest == [["CHEST", 600], ["ABDOMEN", 250]]


def test_the_threshold_cannot_be_lowered_below_the_small_cell_limit():
    table = C.label_table(Counter({"CHEST": 600, "FIVE": 5, "TEN": 10}), 1, 25)
    assert table == [["CHEST", 600], ["TEN", "hidden"], [C.OTHER_LABELS, "<10"]]
    assert "FIVE" not in json.dumps(table)


def test_at_most_top_labels_are_listed():
    counts = Counter({f"LABEL{k}": 1000 - k for k in range(40)})
    table = C.label_table(counts, 100, 5)
    named = [label for label, _ in table if label.startswith("LABEL")]
    assert named == [f"LABEL{k}" for k in range(5)]
    assert dict(table)[C.OTHER_LABELS] == sum(counts.values()) - sum(counts[f"LABEL{k}"] for k in range(5))


def test_quartiles_are_shown_for_ten_or_more_values_only():
    assert C.quartiles(C.array("d", [0.5] * 9)) is None
    values = C.array("d", [k / 100 for k in range(1, 101)])
    result = C.quartiles(values)
    assert result["median"] == round(float(np.percentile(np.arange(1, 101) / 100, 50)), 3)
    assert result["p25"] < result["median"] < result["p75"]


def test_hide_with_complement_hides_a_second_cell_when_exactly_one_is_small():
    assert C.hide_with_complement({"a": 17, "b": 5, "c": 0, "d": 0}) == {"a": "hidden", "b": "<10", "c": 0, "d": 0}
    assert C.hide_with_complement({"a": 17, "b": 5, "c": 4, "d": 0}) == {"a": 17, "b": "<10", "c": "<10", "d": 0}
    assert C.hide_with_complement({"a": 17, "b": 15, "c": 0, "d": 0}) == {"a": 17, "b": 15, "c": 0, "d": 0}
    assert C.hide_with_complement({"a": 30, "b": 12, "c": 3, "d": 11}) == {"a": 30, "b": 12, "c": "<10", "d": "hidden"}


def test_no_exact_count_or_label_below_the_threshold_reaches_the_shareable_part():
    shared = C.shareable(big_tally(), "R1")
    assert set(shared) >= {"reports_in_scope", "all_reports_with_findings_text", "reports_whose_model_input_is_the_findings_detail"}
    assert "review" not in json.dumps(shared) and "note_id" not in json.dumps(shared)


# ---------------------------------------------------------------------------------------------------
# the indicator against the reader
# ---------------------------------------------------------------------------------------------------


def make_key(note_ids, draw_id="drawtest01", rule="R1"):
    items = {f"V{k + 1:03d}": {"note_id": note, "stratum": "random"} for k, note in enumerate(note_ids)}
    items["V900"] = {"note_id": "targeted0", "stratum": "weak_struct"}
    return {"draw_id": draw_id, "text_rule": rule, "items": items}


def make_rows(key, findings):
    rows = []
    for review_id in key["items"]:
        rows.append({"draw_id": key["draw_id"], "reader": "reader1", "review_id": review_id, "headers_ok": "yes",
                     "impression_ok": "yes", "findings_ok": findings.get(review_id, "yes"), "comparison_ok": "yes", "notes": ""})
    return rows


def test_the_cross_table_has_exact_cells_and_review_ids_of_the_disagreements():
    notes = [f"n{k}" for k in range(8)]
    key = make_key(notes)
    category = {"n0": "cut_inside", "n1": "cut_inside", "n2": "cut_inside", "n3": "not_cut", "n4": "not_cut",
                "n5": "no_findings", "n6": "cut_trailing", "n7": "not_cut"}
    answers = {"V001": "no", "V002": "no", "V003": "yes", "V004": "no", "V005": "yes", "V006": "na", "V007": "na", "V008": "yes"}
    ratings = {review_id: {"findings_ok": answers[review_id]} for review_id in key["items"] if review_id in answers}
    result = C.cross_with_reader(key, ratings, category)
    exact = result["exact"]
    assert exact["cut_inside"] == {"yes": 1, "no": 2, "na": 0}
    assert exact["not_cut"] == {"yes": 2, "no": 1, "na": 0}
    assert exact["no_findings"] == {"yes": 0, "no": 0, "na": 1}
    assert exact["cut_trailing"] == {"yes": 0, "no": 0, "na": 1}
    ids = result["review_ids"]
    assert ids["indicator_cut_inside_reader_yes"] == ["V003"]
    assert ids["reader_no_indicator_not_cut_inside"] == ["V004"]
    assert ids["indicator_no_findings_reader_not_na"] == []
    assert ids["reader_na_indicator_has_findings"] == ["V007"]
    assert list(small_integers(result["shareable"])) == []
    assert "V00" not in json.dumps(result["shareable"])


def test_the_cross_table_refuses_a_sample_that_is_not_in_the_data():
    key = make_key(["n0", "n1"])
    ratings = {review_id: {"findings_ok": "yes"} for review_id in key["items"]}
    with pytest.raises(V.ToolError, match="were not found"):
        C.cross_with_reader(key, ratings, {"n0": "not_cut"})
    result = C.cross_with_reader(key, ratings, {"n0": "not_cut"}, require_all=False)         # the smoke test
    assert result["exact"]["not_cut"]["yes"] == 1


def test_only_the_random_sample_enters_the_cross_table():
    key = make_key(["n0"])
    ratings = {review_id: {"findings_ok": "yes"} for review_id in key["items"]}
    result = C.cross_with_reader(key, ratings, {"n0": "not_cut", "targeted0": "cut_inside"})
    assert sum(sum(row.values()) for row in result["exact"].values()) == 1


# ---------------------------------------------------------------------------------------------------
# end to end on a small synthetic dataset
# ---------------------------------------------------------------------------------------------------

# note, subject, split, addendum_only, text
ROWS = [
    ("n0", 1, "train", 0, NOT_CUT),
    ("n1", 1, "train", 0, INSIDE),
    ("n2", 2, "train", 0, TRAILING),
    ("n3", 2, "train", 1, ""),                   # addendum-only: out of scope
    ("n4", 3, "validation", 0, INSIDE),          # not train: out of scope
    ("n5", 4, "test", 0, INSIDE),                # not train: out of scope
    ("n6", 5, "train", 0, NO_FINDINGS),
    ("n7", 5, "train", 0, INSIDE_FALLBACK),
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


def exact_view(tally):
    return (tally.scope_reports, dict(tally.with_findings.categories), dict(tally.with_findings.labels_inside),
            dict(tally.findings_input.categories), list(tally.with_findings.lost_shares), tally.sample_category)


def test_only_train_reports_without_addendum_only_ones_are_analysed(tmp_path):
    write_dataset(tmp_path)
    tally = C.scan(tmp_path, "R1", log=QUIET)
    expected = tally_of([text for note, _s, _p, _a, text in ROWS if note in IN_SCOPE])
    assert tally.scope_reports == len(IN_SCOPE)
    assert tally.with_findings.categories == Counter(not_cut=1, cut_inside=2, cut_trailing=1)
    assert tally.findings_input.categories == Counter(cut_inside=1, cut_trailing=1)
    assert tally.with_findings.categories == expected.with_findings.categories
    assert tally.with_findings.labels_inside == Counter(SUBHEAD=2)


def test_the_result_does_not_depend_on_the_batch_size(tmp_path):
    write_dataset(tmp_path)
    results = [exact_view(C.scan(tmp_path, "R1", batch_size=size, log=QUIET)) for size in (1, 3, 100)]
    assert results[0] == results[1] == results[2]


def test_the_sample_reports_are_found_by_note_id(tmp_path):
    write_dataset(tmp_path)
    tally = C.scan(tmp_path, "R1", sample_ids={"n0", "n1", "n6", "n4"}, log=QUIET)       # n4 is validation: not in scope
    assert tally.sample_category == {"n0": "not_cut", "n1": "cut_inside", "n6": "no_findings"}


def test_the_smoke_test_reads_only_the_first_batches(tmp_path):
    write_dataset(tmp_path)
    tally = C.scan(tmp_path, "R1", batch_size=2, max_batches=2, log=QUIET)               # n0 to n3
    assert tally.scope_reports == 3                                                     # n3 is addendum-only


def test_a_missing_sidecar_stops_the_tool(tmp_path):
    write_dataset(tmp_path)
    with pytest.raises(SystemExit, match="not found"):
        C.scan(tmp_path, "R2", log=QUIET)


def test_r2_reads_its_own_file(tmp_path):
    write_dataset(tmp_path, rule="R2")
    assert C.scan(tmp_path, "R2", log=QUIET).scope_reports == len(IN_SCOPE)


def shared_block(printed: str) -> dict:
    block = printed.split("########## COLA ISTO NO CHAT (so agregados) ##########")[1].split("########## FIM ##########")[0]
    return json.loads(block)


def patch_config(monkeypatch, processed):
    monkeypatch.setattr("addenda.config.load_config", lambda *a, **k: SimpleNamespace(processed=str(processed)))


def test_main_prints_only_aggregates_and_writes_the_exact_numbers_locally(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    assert C.main([]) == 0
    printed = capsys.readouterr().out
    shared = shared_block(printed)
    for secret in ("n0", "n7", FILL, "SUBHEAD", "SIGNED", "subject", "V001"):
        assert secret not in printed
    local = json.loads((tmp_path / "c3_findings_cut_C3-v1_R1_exact_local_only.json").read_text(encoding="utf-8"))
    assert local["all_reports_with_findings_text"]["categories"] == {"cut_inside": 2, "cut_trailing": 1, "not_cut": 1}
    assert local["all_reports_with_findings_text"]["labels_cut_inside"] == {"SUBHEAD": 2}
    assert local["all_reports_with_findings_text"]["labels_cut_trailing"] == {"SIGNED": 1}
    assert shared["reports_in_scope"] == len(IN_SCOPE)
    assert shared["reports_whose_model_input_is_the_findings"] == 2
    # on four reports every cell is a small cell: the breakdown is pooled and no label is above the threshold
    assert shared["all_reports_with_findings_text"]["how_the_findings_end"] == {POOLED_LABEL: "<10"}
    assert shared["all_reports_with_findings_text"]["labels_that_end_the_findings_cut_inside"] == {C.OTHER_LABELS: "<10"}


def test_the_local_file_is_not_replaced_without_overwrite(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    assert C.main([]) == 0
    capsys.readouterr()
    assert C.main([]) == 1
    assert "already exists" in capsys.readouterr().err
    assert C.main(["--overwrite"]) == 0


def test_an_existing_local_file_stops_the_tool_before_the_long_scan(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    (tmp_path / "c3_findings_cut_C3-v1_R1_exact_local_only.json").write_text("{}", encoding="utf-8")

    def not_called(*_args, **_kwargs):
        raise AssertionError("the scan must not start when the local file already exists")

    monkeypatch.setattr(C, "scan", not_called)
    assert C.main([]) == 1
    assert "already exists" in capsys.readouterr().err


def test_the_smoke_test_writes_a_separate_local_file(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    assert C.main(["--max-batches", "1", "--batch-size", "4"]) == 0
    capsys.readouterr()
    assert (tmp_path / "c3_findings_cut_C3-v1_R1_smoke_exact_local_only.json").is_file()
    assert not (tmp_path / "c3_findings_cut_C3-v1_R1_exact_local_only.json").exists()


def write_reader_files(processed: Path, tmp_path: Path, rule="R1", findings=None):
    folder = processed / V.VIEW_DIR
    folder.mkdir(parents=True, exist_ok=True)
    key = make_key(IN_SCOPE, rule=rule)
    del key["items"]["V900"]
    (folder / V.KEY_FILE).write_text(json.dumps(key), encoding="utf-8")
    path = tmp_path / "r1.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=V.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(make_rows(key, findings or {}))
    return path, key


def test_main_with_the_reader_adds_the_comparison_and_keeps_ids_local(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    path, _key = write_reader_files(tmp_path, tmp_path, findings={"V002": "no", "V004": "na"})      # n1 no, n6 na
    assert C.main(["--reader1", str(path)]) == 0
    printed = capsys.readouterr().out
    shared = shared_block(printed)
    assert "random_sample_indicator_against_the_reader" in shared
    assert "V00" not in printed
    local = json.loads((tmp_path / "c3_findings_cut_C3-v1_R1_exact_local_only.json").read_text(encoding="utf-8"))
    cross = local["random_sample_indicator_against_the_reader"]
    assert cross["exact"]["cut_inside"] == {"yes": 1, "no": 1, "na": 0}                       # n1 (no), n7 (yes)
    assert cross["exact"]["no_findings"] == {"yes": 0, "no": 0, "na": 1}                      # n6
    assert cross["review_ids"]["indicator_cut_inside_reader_yes"] == ["V005"]                 # n7


def test_a_sample_drawn_on_another_text_rule_is_refused_and_nothing_is_written(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    path, _key = write_reader_files(tmp_path, tmp_path, rule="R2")
    assert C.main(["--reader1", str(path)]) == 1
    assert "text rule" in capsys.readouterr().err
    assert not list(tmp_path.glob("c3_findings_cut_*"))


def test_an_incomplete_reader_file_is_refused_before_the_scan(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    patch_config(monkeypatch, tmp_path)
    path, key = write_reader_files(tmp_path, tmp_path)
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    rows[2]["findings_ok"] = ""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=V.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert C.main(["--reader1", str(path)]) == 1
    assert "no answer" in capsys.readouterr().err
    assert not list(tmp_path.glob("c3_findings_cut_*"))
