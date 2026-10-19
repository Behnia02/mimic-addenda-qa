"""Synthetic tests for tools/c3_validation_notes.py (words of the reader's notes, stricter reading). No MIMIC data is used."""

import csv
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
RECORD = Path(__file__).resolve().parents[1] / "docs" / "decision_records" / "decision_record_C3_section_extraction.md"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_notes_test", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


N = load("c3_validation_notes")
V = N.V
QUIET = lambda *_args, **_kwargs: None      # noqa: E731


def make_key(n_random=150, per_stratum=5, draw_id="testdraw01"):
    items = {}
    for i in range(n_random):
        items[f"V{i + 1:03d}"] = {"note_id": f"n{i:05d}", "stratum": "random"}
    position = n_random
    for stratum in V.TARGETED_STRATA:
        for _ in range(per_stratum):
            position += 1
            items[f"V{position:03d}"] = {"note_id": f"n{position:05d}", "stratum": stratum}
    return {"draw_id": draw_id, "items": items}


def ids(key, group="random"):
    return [r for r, info in key["items"].items() if (info["stratum"] == "random") == (group == "random")]


def make_rows(key, answers=None, notes=None, draw_id=None):
    rows = []
    for review_id in key["items"]:
        given = {q: "yes" for q in V.QUESTIONS}
        given.update((answers or {}).get(review_id, {}))
        rows.append({"draw_id": draw_id or key["draw_id"], "reader": "reader1", "review_id": review_id, **given,
                     "notes": (notes or {}).get(review_id, "")})
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=V.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture()
def setup(tmp_path):
    key = make_key()
    processed = tmp_path / "processed"
    (processed / V.VIEW_DIR).mkdir(parents=True)
    (processed / V.VIEW_DIR / V.KEY_FILE).write_text(json.dumps(key), encoding="utf-8")
    return processed, key, tmp_path


def run(setup, answers=None, notes=None, **kwargs):
    processed, key, tmp_path = setup
    path = write_csv(tmp_path / "r1.csv", make_rows(key, answers, notes))
    messages = []
    safe = N.run_notes(processed, path, log=messages.append, **kwargs)
    local = json.loads((processed / V.VIEW_DIR / N.LOCAL_FILE).read_text(encoding="utf-8"))
    return safe, local, "\n".join(messages)


# --- the vocabulary ------------------------------------------------------------------------------------


def test_words_in_reads_the_fixed_vocabulary_and_its_spellings():
    assert N.words_in("Sub-header, long label") == {"sub header", "long label"}
    assert N.words_in("SUBHEADER") == {"sub header"}
    assert N.words_in("lowercase header") == {"lower case"}
    assert N.words_in("title_as_findings") == {"title as findings"}
    assert N.words_in("") == set() and N.words_in(None) == set()
    assert N.words_in("something else entirely") == set()
    assert N.words_in("variant name and assumed") == {"variant name", "assumed"}


def test_the_vocabulary_is_the_one_written_in_the_decision_record():
    text = RECORD.read_text(encoding="utf-8")
    match = re.search(r"Notes use a fixed vocabulary so that cases can be counted: ([^.]+)\.", text)
    assert match, "the vocabulary sentence of section 10.1 was not found"
    assert [w.strip() for w in match.group(1).split(",")] == list(N.VOCABULARY)


# --- counts and hidden cells -------------------------------------------------------------------------------


def test_counts_are_exact_locally_and_small_counts_are_hidden_in_the_summary(setup):
    key = setup[1]
    random_ids = ids(key)
    answers, notes = {}, {}
    for r in random_ids[:12]:
        notes[r] = "sub header"
        answers[r] = {"findings_ok": "no"}
    for r in random_ids[:11]:
        answers[r] = {"findings_ok": "no"}
    answers[random_ids[11]] = {"findings_ok": "yes"}
    for r in random_ids[20:24]:
        notes[r] = "long label"
        answers[r] = {"headers_ok": "no"}
    safe, local, _ = run(setup, answers, notes)
    assert local["per_word"]["sub header"] == {"reports": 12, "headers_ok_no": 0, "impression_ok_no": 0,
                                                "findings_ok_no": 11, "comparison_ok_no": 0}
    assert local["per_word"]["long label"]["reports"] == 4 and local["per_word"]["long label"]["headers_ok_no"] == 4
    assert safe["per_word"]["sub header"]["reports"] == 12 and safe["per_word"]["sub header"]["findings_ok_no"] == 11
    assert safe["per_word"]["long label"]["reports"] == "<10" and safe["per_word"]["long label"]["headers_ok_no"] == "<10"
    assert safe["per_word"]["assumed"]["reports"] == 0
    assert safe["reports_with_a_note"] == 16 and local["reports_with_a_note"] == 16


def test_no_count_between_1_and_9_is_shown_in_the_summary(setup):
    key = setup[1]
    random_ids = ids(key)
    notes = {r: "sub header" for r in random_ids[:7]} | {r: "assumed" for r in random_ids[7:20]}
    answers = {r: {"findings_ok": "no", "headers_ok": "no"} for r in random_ids[:15]}
    safe, _, _ = run(setup, answers, notes)

    def small(node):
        if isinstance(node, dict):
            return any(small(v) for v in node.values())
        if isinstance(node, int) and not isinstance(node, bool):
            return 1 <= node <= 9
        return False
    assert not small(safe)


def test_findings_no_without_a_word_have_their_review_ids_only_in_the_local_file(setup):
    key = setup[1]
    random_ids = ids(key)
    answers = {r: {"findings_ok": "no"} for r in random_ids[:12]}
    notes = {r: "sub header" for r in random_ids[:5]}
    safe, local, log = run(setup, answers, notes)
    assert local["findings_no"]["reports"] == 12 and local["findings_no"]["without_a_vocabulary_word"] == 7
    assert local["findings_no"]["review_ids_without_a_vocabulary_word"] == random_ids[5:12]
    assert safe["findings_no"] == {"reports": 12, "without_a_vocabulary_word": "<10"}
    assert not any(r in log for r in random_ids[5:12]) and "review_ids" not in json.dumps(safe)


def test_note_text_never_reaches_the_output_or_the_files(setup):
    key = setup[1]
    r = ids(key)[0]
    safe, local, log = run(setup, {r: {"findings_ok": "no"}}, {r: "secret clinical remark, sub header"})
    for text in (json.dumps(safe), json.dumps(local), log):
        assert "secret" not in text and "clinical remark" not in text
    assert local["per_word"]["sub header"]["reports"] == 1


def test_only_the_random_sample_is_counted(setup):
    key = setup[1]
    notes = {r: "sub header" for r in ids(key, "targeted")}
    answers = {r: {"findings_ok": "no"} for r in ids(key, "targeted")}
    safe, local, _ = run(setup, answers, notes)
    assert local["per_word"]["sub header"]["reports"] == 0 and local["findings_no"]["reports"] == 0
    assert safe["n_random_reports"] == 150


# --- the stricter reading ---------------------------------------------------------------------------------


def test_the_stricter_reading_can_turn_the_headers_statement_false(setup):
    key = setup[1]
    random_ids = ids(key)
    answers = {r: {"headers_ok": "no"} for r in random_ids[:5]}            # 145 of 150 yes: the rule is true as rated
    notes = {r: "title as findings" for r in random_ids[5:8]}               # three more would become no: 142 of 150
    safe, local, _ = run(setup, answers, notes)
    strict = safe["strict_reading_exploratory"]
    assert strict["headers_rule_true_as_rated"] is True
    assert strict["headers_rule_true_under_the_stricter_reading"] is False
    assert local["strict_reading"]["headers_yes_as_rated"] == 145 and local["strict_reading"]["headers_yes_strict"] == 142
    assert strict["reports_with_the_word"] == "<10"


def test_the_stricter_reading_can_leave_the_statement_true(setup):
    key = setup[1]
    random_ids = ids(key)
    answers = {r: {"headers_ok": "no"} for r in random_ids[:5]}
    notes = {r: "title as findings" for r in random_ids[5:7]}               # 143 of 150: still true
    safe, local, _ = run(setup, answers, notes)
    assert safe["strict_reading_exploratory"]["headers_rule_true_under_the_stricter_reading"] is True
    assert local["strict_reading"]["headers_yes_strict"] == 143


def test_a_report_already_rated_no_is_not_counted_twice(setup):
    key = setup[1]
    random_ids = ids(key)
    answers = {r: {"headers_ok": "no"} for r in random_ids[:6]}
    notes = {r: "title as findings" for r in random_ids[:6]}                # already no: nothing changes
    _, local, _ = run(setup, answers, notes)
    assert local["strict_reading"]["headers_yes_as_rated"] == local["strict_reading"]["headers_yes_strict"] == 144
    assert local["strict_reading"]["headers_yes_changed_to_no"] == 0


def test_targeted_reports_do_not_enter_the_stricter_reading(setup):
    key = setup[1]
    notes = {r: "title as findings" for r in ids(key, "targeted")}
    _, local, _ = run(setup, None, notes)
    assert local["strict_reading"]["reports_with_the_word"] == 0


# --- refusals and files ---------------------------------------------------------------------------------


def test_incomplete_foreign_or_missing_files_are_refused_and_nothing_is_written(setup):
    processed, key, tmp_path = setup
    local = processed / V.VIEW_DIR / N.LOCAL_FILE
    rows = make_rows(key)
    rows[3]["headers_ok"] = ""
    with pytest.raises(V.ToolError):
        N.run_notes(processed, write_csv(tmp_path / "a.csv", rows), log=QUIET)
    with pytest.raises(V.ToolError):
        N.run_notes(processed, write_csv(tmp_path / "b.csv", make_rows(key, draw_id="other")), log=QUIET)
    with pytest.raises(V.ToolError):
        N.run_notes(processed, tmp_path / "missing.csv", log=QUIET)
    assert not local.exists()


def test_analysis_needs_the_draw_first(tmp_path):
    with pytest.raises(V.ToolError):
        N.run_notes(tmp_path / "empty", tmp_path / "r1.csv", log=QUIET)


def test_the_local_file_is_not_replaced_without_overwrite(setup):
    run(setup)
    with pytest.raises(V.ToolError):
        run(setup)
    run(setup, overwrite=True)


def test_command_line(setup, monkeypatch, capsys):
    processed, key, tmp_path = setup
    monkeypatch.setattr("addenda.config.load_config", lambda: SimpleNamespace(processed=processed))
    path = write_csv(tmp_path / "r1.csv", make_rows(key, notes={ids(key)[0]: "secret remark, sub header"}))
    assert N.main(["--reader1", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Stricter reading" in out and "secret" not in out
    assert N.main(["--reader1", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err
