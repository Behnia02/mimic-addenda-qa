"""Synthetic tests for tools/c3_validation_sample.py (draw, review page, analysis). No MIMIC data is used.

Header lines are written through ``h(label, body)`` and the placeholder through ``BLANK`` so that this file
never looks like report text to the leak guard.
"""

import csv
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from addenda.text import RULES_VERSION

TOOL = Path(__file__).resolve().parents[1] / "tools" / "c3_validation_sample.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("c3_validation_sample_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V = load_tool()

BLANK = "_" * 3
FILL = "synthetic filler sentence."
QUIET = lambda *_args, **_kwargs: None      # noqa: E731


def h(label: str, body: str = "") -> str:
    return f"{label}: {body}".rstrip()


def make_text(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.50:
        return "\n".join([h("INDICATION", FILL), h("COMPARISON", f"CT dated {BLANK}."), h("TECHNIQUE", FILL),
                          h("FINDINGS", FILL), h("IMPRESSION", FILL)])
    if kind < 0.60:
        return "\n".join([h("FINDINGS", FILL), h("IMPRESSION", FILL), h("ATTENDING", "Dr. Synthetic")])     # unmapped header after it
    if kind < 0.70:
        return "\n".join([h("FINDINGS", FILL), h("IMPRESSION"), h("NOTIFICATION", FILL)])                   # empty impression
    if kind < 0.80:
        return "\n".join([h("FINDINGS", FILL), h("TECHNIQUE", FILL), h("FINDINGS", "second block")])        # repeated section
    if kind < 0.90:
        return h("FINDINGS", FILL)                                                                         # weak
    return "plain text without any header " + FILL                                                         # no header


def make_corpus(n=3000, seed=1):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        subject = i // 2
        bucket = subject % 10
        rows.append({
            "note_id": f"n{i:06d}", "subject_id": 7000 + subject,
            "split": "train" if bucket < 6 else ("validation" if bucket < 8 else "test"),
            "text": make_text(rng), "addendum_only": 0,
        })
    return pd.DataFrame(rows)


def write_inputs(folder: Path, corpus: pd.DataFrame, order=None):
    folder.mkdir(parents=True, exist_ok=True)
    dataset = corpus[["note_id", "subject_id"]]
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), folder / "dataset.parquet")
    pq.write_table(pa.Table.from_pandas(corpus[["subject_id", "split"]].drop_duplicates(), preserve_index=False),
                   folder / "subject_split.parquet")
    frame = corpus if order is None else corpus.iloc[order]
    table = pa.table({
        "note_id": pa.array(frame["note_id"], pa.large_string()),
        "text_clean": pa.array(frame["text"], pa.large_string()),
        "addendum_only_report": pa.array(frame["addendum_only"], pa.int8()),
        "rules_version": pa.array([RULES_VERSION] * len(frame), pa.string()),
        "cleaning_rule": pa.array(["R1"] * len(frame), pa.string()),
    })
    pq.write_table(table, folder / "text_clean.parquet")


@pytest.fixture(scope="module")
def corpus():
    data = make_corpus()
    data.loc[data.index[:40], ["addendum_only"]] = 1            # some addendum-only reports (never sampled)
    data.loc[data.index[:40], "text"] = ""
    return data


@pytest.fixture()
def processed(tmp_path, corpus):
    write_inputs(tmp_path / "processed", corpus)
    return tmp_path / "processed"


def draw(processed, **kwargs):
    kwargs.setdefault("n_random", 40)
    kwargs.setdefault("n_per_stratum", 10)
    kwargs.setdefault("log", QUIET)
    return V.run_draw(processed, **kwargs)


def key_of(processed):
    return json.loads((processed / "c3_validation" / "c3_validation_key.json").read_text(encoding="utf-8"))


def small_integers(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from small_integers(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from small_integers(v, f"{path}[{i}]")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


# --- the draw -----------------------------------------------------------------------------------------


def test_sample_has_the_requested_size_and_only_eligible_reports(processed, corpus):
    draw(processed)
    key = key_of(processed)
    by_id = corpus.set_index("note_id")
    strata = [info["stratum"] for info in key["items"].values()]
    assert strata.count("random") == 40
    assert all(strata.count(name) == 10 for name in V.TARGETED_STRATA)
    for info in key["items"].values():
        row = by_id.loc[info["note_id"]]
        assert row["split"] == "train" and row["addendum_only"] == 0
    note_ids = [info["note_id"] for info in key["items"].values()]
    assert len(set(note_ids)) == len(note_ids) == 40 + 10 * len(V.TARGETED_STRATA)


def test_targeted_reports_really_belong_to_their_stratum(processed, corpus):
    draw(processed)
    key = key_of(processed)
    by_id = corpus.set_index("note_id")
    for info in key["items"].values():
        if info["stratum"] != "random":
            assert info["stratum"] in V.stratum_flags(by_id.loc[info["note_id"], "text"])


def test_each_stratum_flag_is_detected_on_a_known_text():
    assert V.stratum_flags("\n".join([h("FINDINGS", FILL), h("IMPRESSION", FILL), h("ATTENDING", "x")])) == \
        ["impression_stops_at_other_header", "weak_struct"] or "impression_stops_at_other_header" in V.stratum_flags(
            "\n".join([h("FINDINGS", FILL), h("IMPRESSION", FILL), h("ATTENDING", "x")]))
    assert "impression_empty" in V.stratum_flags("\n".join([h("IMPRESSION"), h("NOTIFICATION", FILL)]))
    assert "several_headers_same_section" in V.stratum_flags("\n".join([h("FINDINGS", FILL), h("FINDINGS", FILL)]))
    assert "no_header" in V.stratum_flags("only plain text") and "weak_struct" in V.stratum_flags("only plain text")
    assert V.stratum_flags("\n".join([h("INDICATION", FILL), h("FINDINGS", FILL), h("IMPRESSION", FILL)])) == []


def test_the_draw_is_reproducible_and_depends_on_the_seed(tmp_path, corpus):
    picks = []
    for name, seed in (("a", 5), ("b", 5), ("c", 6)):
        folder = tmp_path / name
        write_inputs(folder, corpus)
        draw(folder, seed=seed)
        picks.append(key_of(folder))
    assert picks[0]["items"] == picks[1]["items"] and picks[0]["draw_id"] == picks[1]["draw_id"]
    assert picks[0]["items"] != picks[2]["items"]


def test_file_order_and_batch_size_do_not_change_the_sample(tmp_path, corpus):
    base = tmp_path / "base"
    write_inputs(base, corpus)
    draw(base)
    shuffled = tmp_path / "shuffled"
    write_inputs(shuffled, corpus, order=np.random.default_rng(2).permutation(len(corpus)))
    draw(shuffled, batch_size=137)
    assert key_of(base)["items"] == key_of(shuffled)["items"]


def test_random_sample_is_uniform_enough_not_a_prefix_of_the_file(processed, corpus):
    draw(processed)
    key = key_of(processed)
    positions = sorted(int(info["note_id"][1:]) for info in key["items"].values() if info["stratum"] == "random")
    assert positions[-1] > 2000 and positions[0] < 1000              # spread over the whole file


def test_a_small_stratum_is_taken_completely_and_reported_without_numbers(tmp_path, corpus):
    data = corpus.copy()
    train = data[(data["split"] == "train") & (data["addendum_only"] == 0)].index
    data.loc[train, "text"] = [h("INDICATION", FILL) + "\n" + h("FINDINGS", FILL) + "\n" + h("IMPRESSION", FILL)] * len(train)
    data.loc[train[:4], "text"] = "plain text without headers"
    folder = tmp_path / "processed"
    write_inputs(folder, data)
    messages = []
    draw(folder, log=messages.append)
    key = key_of(folder)
    strata = [info["stratum"] for info in key["items"].values()]
    # the four plain texts are also weakly structured; weak_struct comes first in the fixed order and takes them
    assert strata.count("weak_struct") == 4 and strata.count("no_header") == 0 and strata.count("random") == 40
    assert "weak_struct" in key["design"]["strata_with_fewer_reports_than_requested"]
    assert "weak_struct <10" in " ".join(messages)            # a group of four reports is printed as "<10"
    assert not any(any(ch.isdigit() for ch in m) and "weak_struct 4" in m for m in messages)


def test_an_existing_draw_is_not_replaced_without_overwrite(processed):
    draw(processed)
    before = (processed / "c3_validation" / "c3_validation_key.json").read_bytes()
    with pytest.raises(V.ToolError, match="new draw"):
        draw(processed)
    assert (processed / "c3_validation" / "c3_validation_key.json").read_bytes() == before
    draw(processed, overwrite=True)


def test_missing_sidecar_and_wrong_version_are_refused(tmp_path, corpus):
    with pytest.raises(V.ToolError, match="03_clean_text.py"):
        draw(tmp_path / "nothing")
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    table = pq.read_table(folder / "text_clean.parquet").to_pandas()
    table["rules_version"] = "C1-v0.0"
    pq.write_table(pa.Table.from_pandas(table, preserve_index=False), folder / "text_clean.parquet")
    with pytest.raises(V.ToolError, match="rules version"):
        draw(folder)


def test_invalid_draw_arguments_are_refused(processed):
    for kwargs in ({"n_random": 5}, {"n_per_stratum": 0}, {"readers": 3}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            draw(processed, **kwargs)


# --- the review page --------------------------------------------------------------------------------------


def test_pages_hold_every_report_once_without_stratum_or_note_id(processed, corpus):
    draw(processed, readers=2)
    key = key_of(processed)
    for reader in ("reader1", "reader2"):
        page = (processed / "c3_validation" / f"c3_review_{reader}.html").read_text(encoding="utf-8")
        for review_id in key["items"]:
            assert page.count(f'<div class="card" data-id="{review_id}">') == 1
        for info in key["items"].values():
            assert info["note_id"] not in page
        for name in V.TARGETED_STRATA:
            assert name not in page
        assert key["draw_id"] in page and "stratum" not in page


def test_the_two_readers_see_the_same_reports_in_a_different_order(processed):
    draw(processed, readers=2)
    first = (processed / "c3_validation" / "c3_review_reader1.html").read_text(encoding="utf-8")
    second = (processed / "c3_validation" / "c3_review_reader2.html").read_text(encoding="utf-8")
    import re
    order1 = re.findall(r'<div class="card" data-id="(V\d+)">', first)
    order2 = re.findall(r'<div class="card" data-id="(V\d+)">', second)
    assert sorted(order1) == sorted(order2) and order1 != order2


def test_report_text_is_escaped_in_the_page():
    nasty = "<script>alert(1)</script> & <b>bold</b>\n" + h("IMPRESSION", "a < b and c > d")
    item = {"review_id": "V001", "text": nasty, "note_id": "x", "stratum": "random"}
    page = V.render_page([item], "reader1", "abc")
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "a &lt; b and c &gt; d" in page
    assert page.count("<script>") == 1                       # only the page's own script


def test_headers_are_marked_with_their_section_and_unmapped_ones_differently():
    text = "\n".join([h("FINDINGS", FILL), h("ATTENDING", "Dr. Synthetic")])
    marked = V.annotated_html(text)
    assert '<mark>' + "FINDINGS" + ':</mark><span class="tag">findings</span>' in marked
    assert '<mark class="unmapped">ATTENDING:</mark><span class="tag">not in the list</span>' in marked
    assert V.annotated_html("no header at all") == "no header at all"


def test_the_marked_text_is_the_original_text_after_removing_the_markup():
    import html
    import re
    text = "pre\n  " + h("IMPRESSION", "a < b") + "\n" + h("ODDLABEL", "x & y") + "\ntail"
    plain = re.sub(r'<span class="tag">.*?</span>', "", V.annotated_html(text))
    plain = re.sub(r"</?mark[^>]*>", "", plain)
    assert html.unescape(plain) == text


def test_the_parser_view_matches_the_parser():
    text = "\n".join([h("COMPARISON", "not available"), h("FINDINGS", FILL), h("IMPRESSION", "one finding")])
    view = V.parser_view(text)
    assert view["impression"] == "one finding" and view["input_source"] == "impression"
    assert view["comparison_category"] == "pending" and view["n_core_sections"] == 3
    empty = V.parser_view("plain text")
    assert empty["impression"] is None and empty["comparison_category"] == "no_section"


def test_every_question_has_radio_buttons_for_its_allowed_answers():
    item = {"review_id": "V001", "text": h("FINDINGS", FILL), "note_id": "x", "stratum": "random"}
    card = V.render_card(item)
    for question, answers in V.QUESTIONS.items():
        for answer in answers:
            assert f'name="V001_{question}" value="{answer}"' in card
    assert 'value="na"' in card and card.count('value="na"') == 2        # impression and findings only


# --- the analysis ------------------------------------------------------------------------------------------


def make_ratings(key, reader, answers=None, notes="", draw_id=None):
    """Rows for a CSV file; ``answers`` maps review_id -> {question: value} (defaults: all yes)."""
    rows = []
    for review_id in key["items"]:
        given = {q: "yes" for q in V.QUESTIONS}
        given.update((answers or {}).get(review_id, {}))
        rows.append({"draw_id": draw_id or key["draw_id"], "reader": reader, "review_id": review_id, **given, "notes": notes})
    return rows


def write_csv(path, rows, columns=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or V.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def random_ids(key):
    return [r for r, info in key["items"].items() if info["stratum"] == "random"]


@pytest.fixture()
def drawn(processed):
    draw(processed, n_random=40, n_per_stratum=10)
    return processed, key_of(processed)


def analyse(drawn, tmp_path, first_rows, second_rows=None, **kwargs):
    processed, _ = drawn
    first = write_csv(tmp_path / "r1.csv", first_rows)
    second = write_csv(tmp_path / "r2.csv", second_rows) if second_rows is not None else None
    return V.run_analyse(processed, tmp_path / "results", first, second, log=QUIET, **kwargs)


def test_all_yes_gives_shown_counts_and_meets_the_acceptance_rule(drawn, tmp_path):
    _, key = drawn
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1"))
    random_group = safe["groups"]["random"]
    for question in V.QUESTIONS:
        entry = random_group[question]
        assert entry["counts_shown"] is True and entry["yes"] == 40 and entry["no"] == 0
        assert entry["ci95_pct"][1] == 100.0
    assert random_group["headers_ok"]["lower_bound_at_least_0.90"] is True
    assert random_group["comparison_ok"].get("lower_bound_at_least_0.90") is None        # not a threshold question
    assert safe["provisional"] is True and safe["acceptance_rule"]["status"].startswith("fixed on 2026-10-18")
    assert "proposed_acceptance_rule" not in safe
    assert safe["acceptance_rule"]["lower_end_of_95pct_wilson_interval_at_least"] == 0.90
    assert safe["acceptance_rule"]["questions"] == ["headers_ok", "impression_ok"]
    assert safe["acceptance_rule"]["group"] == "random" and safe["acceptance_rule"]["reader"] == "reader1"


def test_a_small_number_of_no_answers_hides_all_counts_but_keeps_the_rule_statement(processed, tmp_path):
    draw(processed, n_random=150, n_per_stratum=10)
    drawn_large = (processed, key_of(processed))
    key = drawn_large[1]
    ids = random_ids(key)
    answers = {ids[i]: {"headers_ok": "no"} for i in range(3)}
    safe = analyse(drawn_large, tmp_path, make_ratings(key, "reader1", answers))
    entry = safe["groups"]["random"]["headers_ok"]
    assert entry["counts_shown"] is False and "yes" not in entry and "no" not in entry and "yes_pct_of_rated" not in entry
    assert entry["lower_bound_at_least_0.90"] is True                 # 147 of 150: lower end of the interval is about 94 %
    assert list(small_integers(safe)) == []
    exact = json.loads((processed / "c3_validation" / "c3_validation_exact_local.json").read_text(encoding="utf-8"))
    assert exact["groups"]["random"]["headers_ok"]["no"] == 3 and exact["groups"]["random"]["headers_ok"]["yes"] == 147


def test_the_rule_statement_is_false_when_the_lower_end_is_below_the_threshold(drawn, tmp_path):
    _, key = drawn
    ids = random_ids(key)
    answers = {ids[i]: {"headers_ok": "no"} for i in range(3)}         # 37 of 40: lower end is about 80 %
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", answers))
    assert safe["groups"]["random"]["headers_ok"]["lower_bound_at_least_0.90"] is False


def test_twelve_no_answers_are_shown_and_fail_the_rule(drawn, tmp_path):
    _, key = drawn
    ids = random_ids(key)
    answers = {ids[i]: {"headers_ok": "no"} for i in range(12)}
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", answers))
    entry = safe["groups"]["random"]["headers_ok"]
    assert entry["counts_shown"] is True and entry["no"] == 12 and entry["yes"] == 28
    assert entry["lower_bound_at_least_0.90"] is False


def test_a_small_not_applicable_cell_hides_the_other_cells_too(drawn, tmp_path):
    _, key = drawn
    ids = random_ids(key)
    answers = {ids[i]: {"impression_ok": "na"} for i in range(4)}
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", answers))
    assert safe["groups"]["random"]["impression_ok"]["counts_shown"] is False
    answers = {ids[i]: {"impression_ok": "na"} for i in range(11)}
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", answers), overwrite=True)
    entry = safe["groups"]["random"]["impression_ok"]
    assert entry["counts_shown"] is True and entry["not_applicable"] == 11 and entry["yes"] == 29


def test_no_count_between_1_and_9_is_shown_for_any_pattern_of_answers(drawn, tmp_path):
    _, key = drawn
    rng = random.Random(8)
    ids = list(key["items"])
    for round_ in range(25):
        answers = {}
        for review_id in ids:
            if rng.random() < 0.15:
                answers[review_id] = {rng.choice(list(V.QUESTIONS)): rng.choice(["no", "na"])}
        for review_id, given in answers.items():
            for q, value in list(given.items()):
                if value == "na" and "na" not in V.QUESTIONS[q]:
                    given[q] = "no"
        safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", answers), overwrite=True)
        assert list(small_integers(safe)) == [], round_


def test_groups_are_random_targeted_all_and_each_stratum(drawn, tmp_path):
    _, key = drawn
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1"))
    assert set(safe["groups"]) == {"random", "targeted_all", *[f"targeted:{n}" for n in V.TARGETED_STRATA]}
    assert safe["groups"]["random"]["n_reports"] == 40 and safe["groups"]["targeted_all"]["n_reports"] == 50
    assert "targeted_all" not in safe["interpretation"] and "enriched" in safe["interpretation"]


def test_results_file_and_local_file_are_written_in_the_right_places(drawn, tmp_path):
    processed, key = drawn
    analyse(drawn, tmp_path, make_ratings(key, "reader1"))
    assert (tmp_path / "results" / "c3_validation.json").is_file()
    assert (processed / "c3_validation" / "c3_validation_exact_local.json").is_file()
    text = (tmp_path / "results" / "c3_validation.json").read_text(encoding="utf-8")
    assert "n0000" not in text and "note_id" not in text and "notes" not in text


def test_notes_never_reach_the_results(drawn, tmp_path):
    _, key = drawn
    analyse(drawn, tmp_path, make_ratings(key, "reader1", notes="secret clinical remark"))
    assert "secret" not in (tmp_path / "results" / "c3_validation.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("mutation", ["wrong_draw", "unknown_id", "duplicate", "bad_value", "missing_answer",
                                      "na_not_allowed", "wrong_reader", "missing_row", "no_rows", "missing_column"])
def test_unclear_files_are_refused(drawn, tmp_path, mutation):
    _, key = drawn
    rows = make_ratings(key, "reader1")
    columns = None
    if mutation == "wrong_draw":
        rows = make_ratings(key, "reader1", draw_id="0000000000")
    elif mutation == "unknown_id":
        rows[0]["review_id"] = "V999"
    elif mutation == "duplicate":
        rows[1]["review_id"] = rows[0]["review_id"]
    elif mutation == "bad_value":
        rows[0]["headers_ok"] = "maybe"
    elif mutation == "missing_answer":
        rows[0]["impression_ok"] = ""
    elif mutation == "na_not_allowed":
        rows[0]["headers_ok"] = "na"
    elif mutation == "wrong_reader":
        rows = make_ratings(key, "reader2")
    elif mutation == "missing_row":
        rows = rows[:-1]
    elif mutation == "no_rows":
        rows = []
    elif mutation == "missing_column":
        columns = [c for c in V.CSV_COLUMNS if c != "comparison_ok"]
        rows = [{k: v for k, v in r.items() if k != "comparison_ok"} for r in rows]
    path = write_csv(tmp_path / "bad.csv", rows, columns)
    with pytest.raises(V.ToolError):
        V.run_analyse(drawn[0], tmp_path / "results", path, None, log=QUIET)
    assert not (tmp_path / "results").exists()


def test_incomplete_files_are_accepted_only_on_request(drawn, tmp_path):
    _, key = drawn
    rows = make_ratings(key, "reader1")[:-5]
    path = write_csv(tmp_path / "part.csv", rows)
    with pytest.raises(V.ToolError):
        V.run_analyse(drawn[0], tmp_path / "results", path, None, log=QUIET)
    safe = V.run_analyse(drawn[0], tmp_path / "results", path, None, allow_incomplete=True, log=QUIET)
    assert safe["groups"]["random"]["n_reports"] == 40


def test_the_csv_written_by_the_page_with_a_byte_order_mark_and_quotes_is_read(drawn, tmp_path):
    _, key = drawn
    rows = make_ratings(key, "reader1", notes='she said "ok", then left\nand came back')
    safe = analyse(drawn, tmp_path, rows)
    assert safe["groups"]["random"]["headers_ok"]["yes"] == 40


def test_existing_results_are_not_replaced_without_overwrite(drawn, tmp_path):
    _, key = drawn
    analyse(drawn, tmp_path, make_ratings(key, "reader1"))
    with pytest.raises(V.ToolError, match="already exists"):
        analyse(drawn, tmp_path, make_ratings(key, "reader1"))
    analyse(drawn, tmp_path, make_ratings(key, "reader1"), overwrite=True)


def test_analysis_needs_the_draw_first(tmp_path):
    path = write_csv(tmp_path / "r1.csv", [])
    with pytest.raises(V.ToolError, match="draw step"):
        V.run_analyse(tmp_path / "nothing", tmp_path / "results", path, None, log=QUIET)


# --- two readers ------------------------------------------------------------------------------------------


def disagreeing(key, n_disagree, question="headers_ok"):
    """Reader 2 says 'no' for n_disagree reports where reader 1 says 'yes'."""
    ids = list(key["items"])[:n_disagree]
    return {i: {question: "no"} for i in ids}


def test_identical_readers_agree_completely(drawn, tmp_path):
    _, key = drawn
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1"), make_ratings(key, "reader2"))
    entry = safe["reader_agreement"]["headers_ok"]
    assert entry["n_both_rated"] == 90 and entry["agreement_count"] == 90 and entry["agreement_pct"] == 100.0
    assert entry["cohen_kappa"] is None or isinstance(entry["cohen_kappa"], float)       # undefined when everyone says yes


def test_a_few_disagreements_hide_agreement_and_kappa(drawn, tmp_path):
    _, key = drawn
    second = make_ratings(key, "reader2", disagreeing(key, 3))
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1"), second)
    entry = safe["reader_agreement"]["headers_ok"]
    assert entry["agreement_count"] == "<10" and entry["agreement_pct"] == "<10"
    assert entry["cohen_kappa"] == "not_published_small_cells"
    assert list(small_integers(safe)) == []
    exact = json.loads((drawn[0] / "c3_validation" / "c3_validation_exact_local.json").read_text(encoding="utf-8"))
    assert exact["reader_agreement"]["headers_ok"]["agreement_count"] == 87


def test_kappa_is_published_when_all_four_cells_are_safe(drawn, tmp_path):
    _, key = drawn
    ids = list(key["items"])
    first = {i: {"headers_ok": "no"} for i in ids[:20]}                  # reader 1: 20 no, 70 yes
    second = {i: {"headers_ok": "no"} for i in ids[10:30]}               # reader 2: 20 no -> a=60 b=10 c=10 d=10
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", first), make_ratings(key, "reader2", second))
    entry = safe["reader_agreement"]["headers_ok"]
    assert entry["agreement_count"] == 70 and entry["agreement_pct"] == pytest.approx(77.8, abs=0.05)
    expected = (70 / 90 - ((70 * 70 + 20 * 20) / 90 ** 2)) / (1 - ((70 * 70 + 20 * 20) / 90 ** 2))
    # table: a = both yes = 60, b = 10 (r1 yes, r2 no), c = 10, d = 10
    p_o = (60 + 10) / 90
    p_e = ((60 + 10) * (60 + 10) + (10 + 10) * (10 + 10)) / 90 ** 2
    assert entry["cohen_kappa"] == pytest.approx((p_o - p_e) / (1 - p_e), abs=1e-3)
    assert expected != 0


def test_cohen_kappa_known_values():
    assert V.cohen_kappa(10, 0, 0, 10) == 1.0
    assert V.cohen_kappa(5, 5, 5, 5) == 0.0
    assert V.cohen_kappa(20, 5, 10, 15) == pytest.approx(0.4, abs=1e-3)
    assert V.cohen_kappa(0, 0, 0, 0) is None
    assert V.cohen_kappa(10, 0, 0, 0) is None                              # expected agreement is 1


def test_one_reader_only_applicable_answers_are_counted_apart(drawn, tmp_path):
    _, key = drawn
    ids = list(key["items"])
    first = {i: {"impression_ok": "na"} for i in ids[:12]}
    safe = analyse(drawn, tmp_path, make_ratings(key, "reader1", first), make_ratings(key, "reader2"))
    entry = safe["reader_agreement"]["impression_ok"]
    assert entry["rated_applicable_by_one_reader_only"] == 12 and entry["n_both_rated"] == 78


# --- the command line ---------------------------------------------------------------------------------------


def test_command_line_draw_and_analyse(processed, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(V, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr("addenda.config.load_config", lambda: SimpleNamespace(processed=processed))
    assert V.main(["draw", "--n-random", "40", "--n-per-stratum", "10", "--readers", "2"]) == 0
    key = key_of(processed)
    csv_path = write_csv(tmp_path / "r1.csv", make_ratings(key, "reader1"))
    assert V.main(["analyse", "--reader1", str(csv_path)]) == 0
    assert (tmp_path / "repo" / "results" / "c3_validation.json").is_file()
    assert V.main(["analyse", "--reader1", str(csv_path)]) == 1                       # no silent overwrite
    assert "already exists" in capsys.readouterr().err
    assert V.main(["draw"]) == 1                                                       # no silent new draw
