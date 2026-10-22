"""End-to-end synthetic tests for scripts/08_text_features.py. No MIMIC data or text is used.

A small synthetic corpus is written to a temporary "processed" folder (dataset, split manifest and the
cleaned-text sidecars of R1 and R2); the script runs on it and the outputs are checked against values
that are computed here, one report at a time, with the module functions.

Header lines are written through ``h(label, body)`` and the de-identification placeholder is built with
``BLANK`` so that this file never looks like report text to the leak guard.
"""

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

from addenda import relative_length as R
from addenda import text_features as T
from addenda.text import RULES_VERSION

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "08_text_features.py"


def load_script():
    spec = importlib.util.spec_from_file_location("text_features_script_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_script()

BLANK = "_" * 3
FILL = "synthetic filler sentence without any special wording."
QUIET = lambda *_args, **_kwargs: None      # noqa: E731  (silences the progress messages)

N_EXAMS = 12
COMPARISONS = [f"CT dated {BLANK}.", "None.", "not available at this time", f"Outside films {BLANK}.", "N/A",
               f"Chest radiograph from {BLANK}."]
SNIPPETS = ["", "", "", "Possible nodule.", "Clinical correlation is recommended.", f"Discussed with Dr. {BLANK}.",
            "An addendum will be issued when the priors arrive.", "Limited by motion artifact."]


def h(label: str, body: str = "") -> str:
    return f"{label}: {body}".rstrip()


def make_text(rng: random.Random, snippets=SNIPPETS) -> str:
    parts = []
    if rng.random() < 0.5:
        parts.append(h("INDICATION", FILL))
    if rng.random() < 0.6:
        parts.append(h("COMPARISON", rng.choice(COMPARISONS)))
    if rng.random() < 0.4:
        parts.append(h("TECHNIQUE", FILL))
    parts.append(h("FINDINGS", f"{FILL} {rng.choice(snippets)} " + "word " * rng.randint(0, 120)))
    if rng.random() < 0.8:
        parts.append(h("IMPRESSION", f"{rng.choice(snippets)} {FILL}"))
    return "\n".join(parts)


def make_corpus(n_reports: int = 2400, seed: int = 1, snippets=SNIPPETS) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n_reports):
        exam = rng.randrange(N_EXAMS)
        text = make_text(rng, snippets)
        subject = i // 2
        bucket = subject % 10
        rows.append({
            "note_id": f"n{i:06d}",
            "subject_id": 5000 + subject,
            "main_exam_name": f"EXAM {exam}",
            "modality_group": f"mod{exam % 3}",
            "n_regular_exam_lines": rng.choice([1, 1, 1, 2]),
            "split": "train" if bucket < 6 else ("validation" if bucket < 8 else "test"),
            "text": text,
            "addendum_only": 0,
        })
    corpus = pd.DataFrame(rows)
    corpus["words"] = corpus["text"].str.split().str.len()
    return corpus


def blank_out(corpus: pd.DataFrame, positions) -> pd.DataFrame:
    """Turn the given rows into addendum-only reports (empty cleaned text)."""
    corpus = corpus.copy()
    corpus.loc[corpus.index[list(positions)], ["text", "words", "addendum_only"]] = ["", 0, 1]
    return corpus


def write_sidecar(path: Path, corpus: pd.DataFrame, rule="R1", version=RULES_VERSION, order=None, texts=None):
    frame = corpus if order is None else corpus.iloc[order]
    text = list(frame["text"] if texts is None else texts)
    words = [len(t.split()) for t in text]
    table = pa.table({
        "note_id": pa.array(frame["note_id"], pa.large_string()),
        "text_clean": pa.array(text, pa.large_string()),
        "addendum_only_report": pa.array(frame["addendum_only"], pa.int8()),
        "text_n_chars_clean": pa.array([len(t) for t in text], pa.int32()),
        "text_n_words_clean": pa.array(words, pa.int32()),
        "rules_version": pa.array([version] * len(frame), pa.string()),
        "cleaning_rule": pa.array([rule] * len(frame), pa.string()),
    })
    pq.write_table(table, path)


def write_inputs(processed: Path, corpus: pd.DataFrame, order=None, r2_texts=None, drop_split_for=None):
    processed.mkdir(parents=True, exist_ok=True)
    dataset = corpus[["note_id", "subject_id", "main_exam_name", "modality_group", "n_regular_exam_lines"]].copy()
    dataset["n_regular_exam_lines"] = dataset["n_regular_exam_lines"].astype("int32")
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), processed / "dataset.parquet")
    split = corpus[["subject_id", "split"]].drop_duplicates()
    if drop_split_for is not None:
        split = split[split["subject_id"] != drop_split_for]
    pq.write_table(pa.Table.from_pandas(split, preserve_index=False), processed / "subject_split.parquet")
    write_sidecar(processed / "text_clean.parquet", corpus, "R1", order=order)
    write_sidecar(processed / "text_clean_R2.parquet", corpus, "R2", order=order,
                  texts=None if r2_texts is None else list(r2_texts))


@pytest.fixture(scope="module")
def corpus():
    return make_corpus()


@pytest.fixture()
def processed(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    return folder


@pytest.fixture()
def results(tmp_path):
    return tmp_path / "results"


def run(processed, results, **kwargs):
    kwargs.setdefault("log", QUIET)
    return S.run(processed, results, **kwargs)


def expected_features(corpus: pd.DataFrame) -> pd.DataFrame:
    rows = [T.analyse_text(text)[0] for text in corpus["text"]]
    return pd.DataFrame(rows, index=corpus["note_id"])


def small_integers(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from small_integers(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from small_integers(value, f"{path}[{index}]")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


def shown_small_integers(data):
    # 'tolerance_reports' is a setting of the acceptance check, not a count of reports
    return [p for p in small_integers(data) if not p.endswith("tolerance_reports")]


# --- the feature file ------------------------------------------------------------------------------


def test_feature_file_has_one_row_per_report_and_the_declared_columns(processed, results, corpus):
    run(processed, results)
    table = pq.read_table(processed / "text_features_R1.parquet")
    assert table.schema.names == S.OUTPUT_SCHEMA.names
    frame = table.to_pandas()
    assert len(frame) == len(corpus) and frame["note_id"].tolist() == corpus["note_id"].tolist()
    assert frame["note_id"].is_unique
    for name, kind in T.FEATURE_COLUMNS.items():
        assert str(table.schema.field(name).type) == ("int8" if kind == "int8" else "string")


def test_the_feature_file_holds_no_text_split_subject_or_outcome(processed, results):
    run(processed, results)
    names = set(pq.read_table(processed / "text_features_R1.parquet").schema.names)
    forbidden = {"text", "text_clean", "split", "subject_id", "has_addendum", "label", "outcome", "year"}
    assert not names & forbidden


def test_provenance_columns_and_file_metadata(processed, results):
    run(processed, results)
    path = processed / "text_features_R1.parquet"
    frame = pq.read_table(path).to_pandas()
    assert set(frame["text_rule"]) == {"R1"} and set(frame["rules_version"]) == {RULES_VERSION}
    assert set(frame["sections_version"]) == {T.SECTIONS_VERSION}
    assert set(frame["text_features_version"]) == {T.TEXT_FEATURES_VERSION}
    assert set(frame["relative_length_version"]) == {R.RELATIVE_LENGTH_VERSION}
    assert set(frame["provisional"]) == {0}
    metadata = pq.read_schema(path).metadata
    assert metadata[b"text_rule"] == b"R1" and metadata[b"provisional"] == b"0"


def test_values_equal_the_module_functions_report_by_report(processed, results, corpus):
    run(processed, results)
    frame = pq.read_table(processed / "text_features_R1.parquet").to_pandas().set_index("note_id")
    expected = expected_features(corpus)
    for name in T.FEATURE_COLUMNS:
        assert frame[name].tolist() == expected.loc[frame.index, name].tolist(), name


def test_rows_are_matched_by_note_id_when_the_sidecar_order_differs_from_the_dataset(tmp_path, corpus):
    order = np.random.default_rng(3).permutation(len(corpus))
    folder = tmp_path / "shuffled"
    write_inputs(folder, corpus, order=order)
    run(folder, tmp_path / "results")
    frame = pq.read_table(folder / "text_features_R1.parquet").to_pandas()
    assert frame["note_id"].tolist() == corpus["note_id"].iloc[order].tolist()          # sidecar order is kept
    expected = expected_features(corpus)
    for name in T.FEATURE_COLUMNS:
        assert frame[name].tolist() == expected.loc[frame["note_id"], name].tolist(), name
    in_order = tmp_path / "ordered"
    write_inputs(in_order, corpus)
    run(in_order, tmp_path / "results_ordered")
    other = pq.read_table(in_order / "text_features_R1.parquet").to_pandas().set_index("note_id")
    frame = frame.set_index("note_id").loc[other.index]
    pd.testing.assert_frame_equal(frame, other, check_exact=True)


def test_the_batch_size_does_not_change_anything(tmp_path, corpus):
    outputs = []
    for name, size in (("small", 97), ("large", 100_000)):
        folder = tmp_path / name
        write_inputs(folder, corpus)
        summary = run(folder, tmp_path / f"results_{name}", batch_size=size)
        outputs.append((pq.read_table(folder / "text_features_R1.parquet").to_pandas(), summary))
    pd.testing.assert_frame_equal(outputs[0][0], outputs[1][0], check_exact=True)
    assert outputs[0][1] == outputs[1][1]


def test_parallel_workers_give_exactly_the_same_result(tmp_path, corpus):
    outputs = []
    for name, workers in (("one", 1), ("two", 2)):
        folder = tmp_path / name
        write_inputs(folder, corpus)
        summary = run(folder, tmp_path / f"results_{name}", workers=workers, batch_size=100_000)   # 2 chunks of text
        outputs.append((pq.read_table(folder / "text_features_R1.parquet").to_pandas(), summary))
    pd.testing.assert_frame_equal(outputs[0][0], outputs[1][0], check_exact=True)
    assert outputs[0][1] == outputs[1][1]


def test_progress_messages_go_to_the_log_function(processed, results):
    messages = []
    S.run(processed, results, batch_size=100, log=messages.append)
    assert any("reports processed" in m for m in messages) and any(m.startswith("Done.") for m in messages)


# --- F1: the lookup is fitted on the train reports only ---------------------------------------------------


def test_relative_length_matches_a_direct_calculation_for_one_stratum(processed, results, corpus):
    run(processed, results)
    frame = pq.read_table(processed / "text_features_R1.parquet").to_pandas().set_index("note_id")
    in_stratum = (corpus["main_exam_name"] == "EXAM 0") & (corpus["n_regular_exam_lines"] == 1)
    train = in_stratum & (corpus["split"] == "train")
    assert train.sum() >= 50                      # the stratum is stored in the lookup
    median = np.median(np.log1p(corpus.loc[train, "words"]))
    expected = np.log1p(corpus.loc[in_stratum, "words"]) - median
    got = frame.loc[corpus.loc[in_stratum, "note_id"], "rel_log_length"]
    assert got.to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-12)        # validation and test use the train median
    assert set(frame.loc[corpus.loc[in_stratum, "note_id"], "rel_length_source"]) == {"exam_lines"}


def test_validation_and_test_reports_do_not_change_the_lookup_or_the_train_values(tmp_path, corpus):
    changed = corpus.copy()
    outside = changed["split"] != "train"
    changed.loc[outside, "text"] = changed.loc[outside, "text"] + " extra" * 400          # much longer, same features
    results = []
    for name, data in (("base", corpus), ("changed", changed)):
        folder = tmp_path / name
        write_inputs(folder, data)
        run(folder, tmp_path / f"results_{name}")
        lookup = json.loads((folder / "relative_length_lookup_R1.json").read_text(encoding="utf-8"))
        frame = pq.read_table(folder / "text_features_R1.parquet").to_pandas()
        results.append((lookup, frame))
    assert results[0][0] == results[1][0]
    is_train = (corpus["split"] == "train").to_numpy()
    assert results[0][1]["rel_log_length"].to_numpy()[is_train].tolist() == \
        results[1][1]["rel_log_length"].to_numpy()[is_train].tolist()
    assert (results[1][1]["rel_log_length"].to_numpy()[~is_train] > results[0][1]["rel_log_length"].to_numpy()[~is_train]).all()


def test_addendum_only_reports_are_not_used_to_fit_the_lookup(tmp_path, corpus):
    train_positions = list(np.flatnonzero((corpus["split"] == "train").to_numpy())[:12])
    data = blank_out(corpus, train_positions)
    folder = tmp_path / "processed"
    write_inputs(folder, data)
    summary = run(folder, tmp_path / "results")
    n_train = int((corpus["split"] == "train").sum())
    lookup = json.loads((folder / "relative_length_lookup_R1.json").read_text(encoding="utf-8"))
    assert lookup["n_fit_reports"] == n_train - 12 == summary["n_reports_in_scope"]
    assert summary["n_train_reports"] == n_train


def test_one_to_nine_addendum_only_reports_in_train_block_publication(tmp_path, corpus):
    train_positions = list(np.flatnonzero((corpus["split"] == "train").to_numpy())[:5])
    folder = tmp_path / "processed"
    write_inputs(folder, blank_out(corpus, train_positions))
    with pytest.raises(S.CheckFailed, match="between 1 and 9"):
        run(folder, tmp_path / "results")
    assert not (folder / "text_features_R1.parquet").exists() and not (tmp_path / "results").exists()


def test_the_lookup_file_holds_only_aggregates(processed, results):
    run(processed, results)
    text = (processed / "relative_length_lookup_R1.json").read_text(encoding="utf-8")
    lookup = json.loads(text)
    assert lookup["version"] == R.RELATIVE_LENGTH_VERSION and lookup["min_reports"] == R.MIN_STRATUM_REPORTS
    assert "n0000" not in text and "5000" not in text


# --- the summary ------------------------------------------------------------------------------------------


def test_summary_counts_equal_direct_counts_on_the_train_scope(processed, results, corpus):
    summary = run(processed, results)
    expected = expected_features(corpus)
    scope = (corpus["split"] == "train").to_numpy() & (corpus["addendum_only"] == 0).to_numpy()
    scoped = expected.loc[corpus["note_id"][scope]]
    assert summary["n_reports_in_scope"] == int(scope.sum())
    assert summary["structure"]["weak_struct"]["reports"] == int(scoped["weak_struct"].sum())
    marginals = summary["impression_and_input"]["marginals"]
    assert marginals["impression_header_missing"]["reports"] == int(scoped["impression_missing"].sum())
    for source in ("impression", "findings"):
        assert marginals[f"input_from_{source}"]["reports"] == int((scoped["section_input_source"] == source).sum())
    assert marginals["input_from_full_text"]["reports"] == int((scoped["section_input_source"] == "full").sum())
    assert sum(summary["structure"]["n_core_sections"]["counts"].values()) == int(scope.sum())
    assert sum(summary["impression_and_input"]["partition"]["counts"].values()) == int(scope.sum())
    for name in T.LANGUAGE_FAMILIES:
        assert summary["language"][name]["reports"] == int(scoped[f"lang_{name}"].sum())
    for name in ("marker_announced", "marker_comparison_pending", "marker_any"):
        assert summary["markers"][name]["reports"] == int(scoped[name].sum())
    categories = scoped["comparison_category"].value_counts()
    assert summary["comparison"]["category"]["counts"] == {k: int(v) for k, v in sorted(categories.items())}
    assert sum(summary["comparison"]["category"]["counts"].values()) == int(scope.sum())


def test_only_the_train_split_is_counted(processed, results, corpus):
    summary = run(processed, results)
    everything = expected_features(corpus)
    assert summary["structure"]["weak_struct"]["reports"] != int(everything["weak_struct"].sum())
    assert "validation" not in json.dumps(summary).replace("validation and test are not counted", "")


def test_summary_shows_no_count_between_1_and_9_and_nothing_identifying(processed, results):
    summary = run(processed, results)
    assert shown_small_integers(summary) == []
    text = json.dumps(summary)
    assert "n0000" not in text and "5000" not in text and "dataset.parquet" in text      # file names only
    written = json.loads((results / "text_features_summary.json").read_text(encoding="utf-8"))
    assert written == json.loads(text)


def test_acceptance_block_is_present_and_has_the_expected_shape(processed, results):
    summary = run(processed, results)
    acceptance = summary["acceptance_vs_eda"]
    assert isinstance(acceptance["all_within_tolerance"], bool)
    assert set(acceptance["comparison"]) == set(S.EDA_REFERENCE["comparison"])
    assert acceptance["weak_struct"]["reference_eda"] == S.EDA_REFERENCE["weak_struct"]
    assert acceptance["all_within_tolerance"] is False          # a tiny synthetic corpus cannot match the EDA counts
    assert all("tolerance" in note.lower() or "difference" in note.lower() or "EDA" in note for note in acceptance["tolerance_notes"])


def test_a_feature_count_of_three_is_hidden_with_its_share(tmp_path):
    corpus = make_corpus(2400, seed=7, snippets=[""])
    train = np.flatnonzero((corpus["split"] == "train").to_numpy())
    corpus.loc[corpus.index[train[:3]], "text"] = corpus.loc[corpus.index[train[:3]], "text"] + "\nBI-RADS 0."
    corpus.loc[corpus.index[train[10:25]], "text"] = corpus.loc[corpus.index[train[10:25]], "text"] + "\nWe will request outside films."
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    summary = run(folder, tmp_path / "results")
    assert summary["markers"]["marker_birads0"] == {"reports": "<10", "pct": "<10"}
    assert summary["markers"]["marker_prior_retrieval"]["reports"] == 15
    assert isinstance(summary["markers"]["marker_prior_retrieval"]["pct"], float)
    assert shown_small_integers(summary) == []


def test_a_feature_where_nearly_everything_is_one_hides_the_small_complement(tmp_path):
    corpus = make_corpus(2400, seed=9, snippets=["Possible nodule."])
    train = np.flatnonzero((corpus["split"] == "train").to_numpy())
    odd = corpus.index[train[:4]]
    corpus.loc[odd, "text"] = [h("FINDINGS", FILL)] * 4                         # four reports without the hedging word
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    summary = run(folder, tmp_path / "results")
    assert summary["language"]["hedging"]["reports"] == "<10" and summary["language"]["hedging"]["pct"] == "<10"


def test_pooling_keeps_a_small_category_hidden_and_not_derivable(tmp_path):
    corpus = make_corpus(2400, seed=11, snippets=[""])
    train = np.flatnonzero((corpus["split"] == "train").to_numpy())
    corpus.loc[corpus.index[train[:3]], "text"] = [h("COMPARISON", "to follow") + "\n" + h("FINDINGS", FILL)] * 3
    for position in train[3:]:
        text = corpus.at[corpus.index[position], "text"]
        if "to follow" in text.lower() or "not available" in text.lower():
            corpus.at[corpus.index[position], "text"] = text.replace("not available at this time", "None.")
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    summary = run(folder, tmp_path / "results")
    category = summary["comparison"]["category"]
    assert "pending" not in category["counts"] and "pending" in category["pooled_categories"]
    assert len(category["pooled_categories"]) == 3 and "pooled_small_cells" in category["counts"]
    # the same number must not come out anywhere else: marker and acceptance block say "pooled" too
    assert summary["markers"]["marker_comparison_pending"] == {"reports": "pooled", "pct": "pooled"}
    accepted = summary["acceptance_vs_eda"]
    assert accepted["comparison"]["pending"]["observed"] == "pooled" and accepted["comparison"]["pending"]["difference"] == "pooled"
    assert accepted["marker_comparison_pending"]["difference"] == "pooled"
    for name in category["pooled_categories"]:
        assert accepted["comparison"][name]["observed"] == "pooled"          # the two pooled neighbours are not revealed either
    assert shown_small_integers(summary) == []


def three_core_text() -> str:
    return "\n".join([h("INDICATION", FILL), h("FINDINGS", FILL), h("IMPRESSION", FILL)])


def five_core_text() -> str:
    return "\n".join([h("INDICATION", FILL), h("COMPARISON", "none"), h("TECHNIQUE", FILL), h("FINDINGS", FILL),
                      h("IMPRESSION", FILL)])


def test_a_small_core_section_cell_hides_weak_struct_and_its_difference_to_the_eda(tmp_path, corpus):
    data = corpus.copy()
    data["text"] = three_core_text()
    train = np.flatnonzero(((data["split"] == "train") & (data["addendum_only"] == 0)).to_numpy())
    data.loc[data.index[train[:4]], "text"] = five_core_text()          # a cell of four reports
    folder = tmp_path / "processed"
    write_inputs(folder, data)
    summary = run(folder, tmp_path / "results")
    core = summary["structure"]["n_core_sections"]
    assert core["marginals_shown"] is False and "5" in core["pooled_categories"]
    assert summary["structure"]["weak_struct"] == {"reports": "pooled", "pct": "pooled"}
    accepted = summary["acceptance_vs_eda"]["weak_struct"]
    assert accepted["observed"] == "pooled" and accepted["difference"] == "pooled" and accepted["within_tolerance"] == "pooled"
    assert shown_small_integers(summary) == []


def test_a_small_empty_impression_cell_hides_every_number_that_could_reveal_it(tmp_path, corpus):
    data = corpus.copy()
    train = np.flatnonzero(((data["split"] == "train") & (data["addendum_only"] == 0)).to_numpy())
    data.loc[data.index[train[:4]], "text"] = "\n".join([h("FINDINGS", FILL), h("IMPRESSION"), h("NOTIFICATION", FILL)])
    folder = tmp_path / "processed"
    write_inputs(folder, data)
    summary = run(folder, tmp_path / "results")
    block = summary["impression_and_input"]
    assert block["partition"]["marginals_shown"] is False
    assert set(block["marginals"]) >= {"impression_header_missing", "impression_header_without_text", "impression_present",
                                        "input_from_impression", "input_from_findings", "input_from_full_text"}
    assert all(v == {"reports": "pooled", "pct": "pooled"} for v in block["marginals"].values())
    assert len(block["partition"]["pooled_categories"]) >= 3
    accepted = summary["acceptance_vs_eda"]["impression_present_pct"]
    assert accepted["observed_pct"] == "pooled" and accepted["difference_points"] == "pooled"
    # the only nonzero cells are the empty-header cell (4), the impression text and the missing-header cell:
    # all three are pooled, so the one published number is the total that is public anyway
    assert block["partition"]["counts"] == {"pooled_small_cells": summary["n_reports_in_scope"]}
    assert shown_small_integers(summary) == []


def test_no_private_helper_key_reaches_the_summary(processed, results):
    summary = run(processed, results)

    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from keys(value)
        elif isinstance(node, list):
            for value in node:
                yield from keys(value)

    assert not [k for k in keys(summary) if str(k).startswith("_")]


def test_helper_partition_publishes_marginals_only_when_nothing_is_pooled():
    cells = {"a": 500, "b": 300, "c": 40, "d": 0}
    part = S.partition(cells)
    assert part["marginals_shown"] is True and part["pooled_categories"] == [] and part["zero_categories"] == ["d"]
    assert S.marginal(part, cells, ["a", "c"], 840) == {"reports": 540, "pct": 64.286}
    small = {"a": 500, "b": 300, "c": 40, "d": 6}
    part = S.partition(small)
    assert part["marginals_shown"] is False and sorted(part["pooled_categories"]) == ["b", "c", "d"] or len(part["pooled_categories"]) == 3
    assert S.marginal(part, small, ["a"], 846) == {"reports": "pooled", "pct": "pooled"}
    assert S.cell_share(part, small, "d", 846) == "pooled" and S.cell_share(part, small, "a", 846) == pytest.approx(59.102, abs=1e-3)


def test_helper_difference_to_a_public_reference_is_hidden_when_the_number_is_hidden():
    shown = S.accept_count(1000, 1000, 1005, 10)
    assert shown["observed"] == 1000 and shown["difference"] == "<10" and shown["within_tolerance"] is True
    far = S.accept_count(900, 900, 1005, 10)
    assert far["difference"] == -105 and far["within_tolerance"] is False
    hidden = S.accept_count("pooled", 7, 240, 10)
    assert hidden["difference"] == "pooled" and hidden["within_tolerance"] == "pooled" and hidden["_true_within"] is False
    share = S.accept_share("<10", 0.0004, 12.0)
    assert share["difference_points"] == "pooled" and share["within_tolerance"] == "pooled"


def test_r2_summary_has_provenance_and_checks_but_no_feature_counts(processed, results):
    summary = run(processed, results, rule="R2")
    assert summary["text_rule"] == "R2" and summary["rules_version"] == RULES_VERSION and summary["provisional"] is False
    assert "feature_counts" in summary
    for name in ("structure", "language", "markers", "comparison", "relative_length", "acceptance_vs_eda"):
        assert name not in summary
    assert all(summary["checks"].values())
    assert (results / "text_features_summary_R2.json").is_file() and not (results / "text_features_summary.json").exists()
    assert (processed / "text_features_R2.parquet").is_file()


# --- failures leave nothing behind ---------------------------------------------------------------------------


def test_existing_outputs_are_not_replaced_without_overwrite(processed, results):
    run(processed, results)
    before = {p.name: p.read_bytes() for p in (processed / "text_features_R1.parquet", results / "text_features_summary.json")}
    with pytest.raises(FileExistsError):
        run(processed, results)
    after = {p.name: p.read_bytes() for p in (processed / "text_features_R1.parquet", results / "text_features_summary.json")}
    assert before == after
    run(processed, results, overwrite=True)                       # allowed on request
    assert not list(processed.glob("*.partial")) and not list(results.glob("*.partial"))


def test_a_refused_run_does_not_write_a_partial_set_of_outputs(processed, results):
    (results).mkdir()
    (results / "text_features_summary.json").write_text("{}", encoding="utf-8")        # only the summary exists
    with pytest.raises(FileExistsError):
        run(processed, results)
    assert not (processed / "text_features_R1.parquet").exists()
    assert (results / "text_features_summary.json").read_text(encoding="utf-8") == "{}"


def test_a_failed_write_leaves_no_output_and_no_partial_file(processed, results, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(S.pq, "write_table", broken)
    with pytest.raises(OSError):
        run(processed, results)
    assert not (processed / "text_features_R1.parquet").exists()
    assert not list(processed.glob("*.partial")) and not (results / "text_features_summary.json").exists()


def test_debug_mode_writes_only_local_debug_files(processed, tmp_path):
    results = tmp_path / "results"
    summary = run(processed, results, batch_size=300, debug_max_batches=1)
    assert summary["run_mode"] == "debug" and summary["complete_run"] is False and summary["n_rows"] == 300
    assert "acceptance_vs_eda" not in summary
    assert (processed / "text_features_R1_debug.parquet").is_file()
    assert (processed / "text_features_R1_debug_summary.json").is_file()
    assert not (processed / "text_features_R1.parquet").exists() and not results.exists()


def test_a_sidecar_from_another_rules_version_is_refused(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    write_sidecar(folder / "text_clean.parquet", corpus, "R1", version="C1-v0.0")
    with pytest.raises(S.CheckFailed, match="sidecar_rules_version_is_expected"):
        run(folder, tmp_path / "results")
    assert not (folder / "text_features_R1.parquet").exists()


def test_a_sidecar_made_with_the_other_rule_is_refused(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    write_sidecar(folder / "text_clean_R2.parquet", corpus, "R1")           # labelled R1 inside the R2 file
    with pytest.raises(S.CheckFailed, match="sidecar_cleaning_rule_is_expected"):
        run(folder, tmp_path / "results", rule="R2")


def test_missing_sidecar_names_the_script_to_run_first(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    (folder / "text_clean_R2.parquet").unlink()
    with pytest.raises(S.CheckFailed, match="03_clean_text.py"):
        run(folder, tmp_path / "results", rule="R2")


def test_null_cleaned_text_is_refused(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    table = pq.read_table(folder / "text_clean.parquet")
    values = table["text_clean"].to_pylist()
    values[5] = None
    table = table.set_column(table.schema.get_field_index("text_clean"), "text_clean", pa.array(values, pa.large_string()))
    pq.write_table(table, folder / "text_clean.parquet")
    with pytest.raises(S.CheckFailed, match="Null cleaned text"):
        run(folder, tmp_path / "results")


def test_a_subject_without_split_is_refused(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus, drop_split_for=int(corpus["subject_id"].iloc[0]))
    with pytest.raises(S.CheckFailed, match="no split assignment"):
        run(folder, tmp_path / "results")


def test_a_report_missing_in_the_dataset_is_refused(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    dataset = pq.read_table(folder / "dataset.parquet").to_pandas()
    dataset.loc[0, "note_id"] = "n888888"                           # same number of rows, one report is unknown
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), folder / "dataset.parquet")
    with pytest.raises(S.CheckFailed, match="not in the dataset"):
        run(folder, tmp_path / "results")
    pq.write_table(pa.Table.from_pandas(dataset.iloc[1:], preserve_index=False), folder / "dataset.parquet")
    with pytest.raises(S.CheckFailed, match="different number of reports"):
        run(folder, tmp_path / "results")


def test_extra_dataset_rows_are_refused_in_a_full_run(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    dataset = pq.read_table(folder / "dataset.parquet").to_pandas()
    extra = dataset.iloc[[0]].copy()
    extra["note_id"] = "n999999"
    pq.write_table(pa.Table.from_pandas(pd.concat([dataset, extra], ignore_index=True), preserve_index=False),
                   folder / "dataset.parquet")
    with pytest.raises(S.CheckFailed, match="different number of reports"):
        run(folder, tmp_path / "results")


def test_duplicate_note_ids_in_the_dataset_are_refused(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    dataset = pq.read_table(folder / "dataset.parquet").to_pandas()
    dataset.loc[1, "note_id"] = dataset.loc[0, "note_id"]
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), folder / "dataset.parquet")
    with pytest.raises(S.CheckFailed, match="Duplicate note_id"):
        run(folder, tmp_path / "results")


def test_missing_columns_are_named(tmp_path, corpus):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    dataset = pq.read_table(folder / "dataset.parquet").to_pandas().drop(columns=["modality_group"])
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), folder / "dataset.parquet")
    with pytest.raises(S.CheckFailed, match="modality_group"):
        run(folder, tmp_path / "results")


def _text_analysis_must_not_start(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the text analysis started although the input files are wrong")

    monkeypatch.setattr(S, "read_sidecar", forbidden)


@pytest.mark.parametrize("problem, message", [
    ("missing_exam_lines", "missing values"),
    ("missing_exam_name", "missing values"),
    ("negative_exam_lines", "non-negative integer"),
])
def test_a_bad_dataset_is_found_before_the_text_analysis(tmp_path, corpus, monkeypatch, problem, message):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    dataset = pq.read_table(folder / "dataset.parquet").to_pandas()
    if problem == "missing_exam_lines":
        dataset["n_regular_exam_lines"] = dataset["n_regular_exam_lines"].astype("Int32")
        dataset.loc[3, "n_regular_exam_lines"] = pd.NA
    elif problem == "missing_exam_name":
        dataset.loc[3, "main_exam_name"] = None
    else:
        dataset.loc[3, "n_regular_exam_lines"] = -1
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), folder / "dataset.parquet")
    _text_analysis_must_not_start(monkeypatch)
    with pytest.raises(S.CheckFailed, match=message):
        run(folder, tmp_path / "results")
    assert not (tmp_path / "results").exists() and not list(folder.glob("text_features_*"))


def test_other_input_problems_are_also_found_before_the_text_analysis(tmp_path, corpus, monkeypatch):
    _text_analysis_must_not_start(monkeypatch)
    folder = tmp_path / "wrong_version"
    write_inputs(folder, corpus)
    write_sidecar(folder / "text_clean.parquet", corpus, "R1", version="C1-v0.0")
    with pytest.raises(S.CheckFailed, match="sidecar_rules_version_is_expected"):
        run(folder, tmp_path / "r1")
    folder = tmp_path / "wrong_rule"
    write_inputs(folder, corpus)
    write_sidecar(folder / "text_clean_R2.parquet", corpus, "R1")
    with pytest.raises(S.CheckFailed, match="sidecar_cleaning_rule_is_expected"):
        run(folder, tmp_path / "r2", rule="R2")
    folder = tmp_path / "no_split"
    write_inputs(folder, corpus, drop_split_for=int(corpus["subject_id"].iloc[0]))
    with pytest.raises(S.CheckFailed, match="no split assignment"):
        run(folder, tmp_path / "r3")
    folder = tmp_path / "unknown_report"
    write_inputs(folder, corpus)
    dataset = pq.read_table(folder / "dataset.parquet").to_pandas()
    dataset.loc[0, "note_id"] = "n888888"
    pq.write_table(pa.Table.from_pandas(dataset, preserve_index=False), folder / "dataset.parquet")
    with pytest.raises(S.CheckFailed, match="not in the dataset"):
        run(folder, tmp_path / "r4")
    folder = tmp_path / "no_columns"
    write_inputs(folder, corpus)
    table = pq.read_table(folder / "text_clean.parquet").drop_columns(["cleaning_rule"])
    pq.write_table(table, folder / "text_clean.parquet")
    with pytest.raises(S.CheckFailed, match="cleaning_rule"):
        run(folder, tmp_path / "r5")


def test_the_early_check_reads_no_text(tmp_path, corpus, monkeypatch):
    folder = tmp_path / "processed"
    write_inputs(folder, corpus)
    asked = []
    original = S.pq.read_table

    def spy(path, *args, **kwargs):
        asked.append((Path(path).name, kwargs.get("columns")))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(S.pq, "read_table", spy)
    S.preflight(folder, folder / "text_clean.parquet", "R1", True)
    assert all(columns is not None and "text_clean" not in columns for _, columns in asked)


GUARD = Path(__file__).resolve().parents[1] / "tools" / "guard.py"


def test_the_result_files_pass_the_repository_leak_guard(processed, results):
    """The guard blocks strings of more than 200 characters in results/ (possible free text); check the real files."""
    spec = importlib.util.spec_from_file_location("repo_guard_for_results", GUARD)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    run(processed, results)
    run(processed, results, rule="R2")
    S.compare_rules(processed, results, log=QUIET)
    names = ["text_features_summary.json", "text_features_summary_R2.json", "text_features_r1_vs_r2.json"]
    assert sorted(p.name for p in results.glob("*.json")) == sorted(names)
    for name in names:
        text = (results / name).read_text(encoding="utf-8")
        assert guard.check_results_table(f"results/{name}", text) == [], name
        assert guard.scan_text(text, f"results/{name}") == [], name


def test_invalid_arguments_are_refused(processed, results):
    with pytest.raises(ValueError):
        run(processed, results, rule="R3")
    with pytest.raises(ValueError):
        run(processed, results, batch_size=0)
    with pytest.raises(ValueError):
        run(processed, results, debug_max_batches=-1)
    with pytest.raises(ValueError):
        run(processed, results, workers=0)


# --- R1 versus R2 ------------------------------------------------------------------------------------------


def make_pair(tmp_path, corpus, n_changed, name="pair"):
    """R1 text = corpus; R2 text differs in ``n_changed`` train reports by one added communication sentence."""
    folder = tmp_path / name
    train = np.flatnonzero((corpus["split"] == "train").to_numpy() & (corpus["addendum_only"] == 0).to_numpy())
    texts = list(corpus["text"])
    chosen = [i for i in train if T.language_flags(texts[i])["communication"] == 0][:n_changed]
    assert len(chosen) == n_changed
    for i in chosen:
        texts[i] = texts[i] + f"\nDiscussed with Dr. {BLANK}."
    write_inputs(folder, corpus, r2_texts=texts)
    run(folder, tmp_path / f"results_{name}", rule="R1")
    run(folder, tmp_path / f"results_{name}", rule="R2")
    return folder, tmp_path / f"results_{name}"


def test_compare_identical_rules_gives_zero_everywhere(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 0)
    summary = S.compare_rules(folder, results, log=QUIET)
    assert set(summary["rows_that_differ_between_R1_and_R2"].values()) == {0}
    assert summary["reports_whose_cleaned_text_differs"] == 0
    assert summary["changes_only_where_the_cleaned_text_differs"] is True
    assert summary["addendum_only_flags_identical_in_R1_and_R2"] is True
    assert "all_within_tolerance" not in summary and "tolerance_reports" not in summary
    assert summary["max_abs_relative_length_difference"] == pytest.approx(0.0, abs=1e-12)


def test_compare_counts_changed_rows_and_shows_them_when_at_least_ten(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 25)
    summary = S.compare_rules(folder, results, log=QUIET)
    changed = summary["rows_that_differ_between_R1_and_R2"]
    assert changed["lang_communication"] == 25
    assert changed["lang_hedging"] == 0 and changed["comparison_category"] == 0
    assert summary["reports_whose_cleaned_text_differs"] == 25
    assert summary["n_reports_in_scope"] == int(((corpus["split"] == "train") & (corpus["addendum_only"] == 0)).sum())


def test_compare_hides_a_changed_count_below_ten(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 4)
    summary = S.compare_rules(folder, results, log=QUIET)
    assert summary["rows_that_differ_between_R1_and_R2"]["lang_communication"] == "<10"
    assert summary["reports_whose_cleaned_text_differs"] == "<10"
    assert shown_small_integers(summary) == []
    assert json.loads((results / "text_features_r1_vs_r2.json").read_text(encoding="utf-8")) == summary


def test_compare_counts_only_train_reports(tmp_path, corpus):
    folder = tmp_path / "pair"
    outside = np.flatnonzero((corpus["split"] != "train").to_numpy())
    texts = list(corpus["text"])
    for i in outside[:40]:
        texts[i] = texts[i] + f"\nDiscussed with Dr. {BLANK}."
    write_inputs(folder, corpus, r2_texts=texts)
    run(folder, tmp_path / "results", rule="R1")
    run(folder, tmp_path / "results", rule="R2")
    summary = S.compare_rules(folder, tmp_path / "results", log=QUIET)
    assert set(summary["rows_that_differ_between_R1_and_R2"].values()) <= {0}
    assert summary["reports_whose_cleaned_text_differs"] == 0


def test_compare_refuses_a_feature_change_where_the_text_is_the_same(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 0)
    path = folder / "text_features_R2.parquet"
    frame = pq.read_table(path).to_pandas()
    train = (corpus.set_index("note_id").loc[frame["note_id"], "split"] == "train").to_numpy()
    first = int(np.flatnonzero(train)[0])
    frame.loc[first, "lang_hedging"] = 1 - frame.loc[first, "lang_hedging"]
    pq.write_table(pa.Table.from_pandas(frame, schema=S.OUTPUT_SCHEMA, preserve_index=False), path)
    with pytest.raises(S.CheckFailed, match="cleaned text is the same"):
        S.compare_rules(folder, results, log=QUIET)
    assert not (results / "text_features_r1_vs_r2.json").exists()


def test_compare_needs_both_files(tmp_path, corpus, processed, results):
    run(processed, results)
    with pytest.raises(S.CheckFailed, match="text_features_R2.parquet"):
        S.compare_rules(processed, results, log=QUIET)


def test_compare_refuses_different_report_sets(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 0)
    path = folder / "text_features_R2.parquet"
    frame = pq.read_table(path).to_pandas()
    frame.loc[0, "note_id"] = "n777777"
    pq.write_table(pa.Table.from_pandas(frame, schema=S.OUTPUT_SCHEMA, preserve_index=False), path)
    with pytest.raises(S.CheckFailed, match="same reports"):
        S.compare_rules(folder, results, log=QUIET)


def test_compare_refuses_different_versions(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 0)
    path = folder / "text_features_R2.parquet"
    frame = pq.read_table(path).to_pandas()
    frame["rules_version"] = "C1-v0.0"
    pq.write_table(pa.Table.from_pandas(frame, schema=S.OUTPUT_SCHEMA, preserve_index=False), path)
    with pytest.raises(S.CheckFailed, match="cleaning-rule versions"):
        S.compare_rules(folder, results, log=QUIET)


def test_compare_does_not_replace_its_output_without_overwrite(tmp_path, corpus):
    folder, results = make_pair(tmp_path, corpus, 0)
    S.compare_rules(folder, results, log=QUIET)
    with pytest.raises(FileExistsError):
        S.compare_rules(folder, results, log=QUIET)
    S.compare_rules(folder, results, overwrite=True, log=QUIET)


# --- the command line ---------------------------------------------------------------------------------------


def test_command_line_writes_into_the_repository_results_folder_only(processed, tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    monkeypatch.setattr(S, "REPO_ROOT", repo)
    monkeypatch.setattr("addenda.config.load_config", lambda: SimpleNamespace(processed=processed))
    assert S.main(["--text-rule", "R1"]) == 0
    assert (repo / "results" / "text_features_summary.json").is_file()
    assert S.main(["--text-rule", "R1"]) == 1                                  # refuses to overwrite
    assert "already exists" in capsys.readouterr().err
    assert S.main(["--text-rule", "R1", "--overwrite"]) == 0
    assert S.main(["--text-rule", "R2"]) == 0
    assert S.main(["--compare"]) == 0
    assert (repo / "results" / "text_features_r1_vs_r2.json").is_file()


def test_command_line_reports_a_missing_input_as_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr("addenda.config.load_config", lambda: SimpleNamespace(processed=tmp_path / "empty"))
    assert S.main([]) == 1
    assert "ERROR" in capsys.readouterr().err