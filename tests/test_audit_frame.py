"""Synthetic tests for the audit frame, strata and sample draw (C7 section 8.1). No MIMIC data is used."""

import numpy as np
import pandas as pd
import pytest

from addenda.audit_frame import (
    AUDIT_SEED,
    CENSUS,
    PERIODS,
    SECOND_READER_SIZE,
    STRATA,
    TARGETS,
    assign_reading_order,
    assign_strata,
    audit_period,
    biopsy_exam,
    draw_sample,
    frame_counts,
    plan_allocation,
    reading_sheet,
    seal,
    second_reader_subset,
)


def make_frame(n_flagged=600, n_biopsy=300, n_other=2000, n_census=25, seed=7):
    """A synthetic frame: one row per addendum; some patients have more than one."""
    rng = np.random.default_rng(seed)
    rows = []
    def add(kind, count, name, type_a):
        for _ in range(count):
            rows.append({
                "note_id": f"n{len(rows)}",
                "subject_id": f"s{rng.integers(0, 3 * (n_flagged + n_biopsy + n_other) // 4)}",
                "type_a": type_a,
                "main_exam_name": name,
                "approx_exam_year": int(rng.integers(2008, 2021)),
                "kind": kind,
            })
    add("flagged", n_flagged, "US BREAST BIOPSY", 1)
    add("biopsy", n_biopsy, "CT GUIDED LUNG BX", 0)
    add("other", n_other, "CHEST (PA AND LAT)", 0)
    frame = pd.DataFrame(rows)
    census_ids = list(frame.loc[frame["kind"].eq("other"), "note_id"].iloc[:n_census])
    return frame.drop(columns="kind"), census_ids


def drawn(frame=None, census=None, seed=AUDIT_SEED):
    if frame is None:
        frame, census = make_frame()
    staged = assign_strata(frame, census)
    counts = frame_counts(staged)["patients"]
    available = {(s, p): int(counts.loc[s, p]) for s in STRATA for p in PERIODS}
    plan = plan_allocation(available)["plan"]
    sample, report = draw_sample(staged, plan, seed)
    ordered = assign_reading_order(sample, seed)
    return staged, plan, report, second_reader_subset(ordered, seed=seed)


def test_biopsy_exam_uses_the_eda_name_patterns():
    names = pd.Series(["US BREAST BIOPSY", "MAMMO CORE BIOPSY LEFT", "STEREOTACTIC MAMMO CORE BIOPSY RIGHT",
                       "POST PROCEDURE MAMMO", "SPECIMEN RADIOGRAPH", "CT GUIDED LUNG BX", "THYROID BIOPSY BY RADIOLOGIST",
                       "TYPO BIOSPY", "CHEST (PA AND LAT)", "BXY MARKER", None, "unknown"])
    got = biopsy_exam(names).tolist()
    assert got == [True, True, True, True, True, True, True, True, False, False, False, False]


def test_audit_period_splits_at_2013_and_2014():
    years = pd.Series([2008, 2010, 2011, 2013, 2014, 2016, 2019, 2021, np.nan])
    assert audit_period(years).tolist() == ["early", "early", "early", "early", "late", "late", "late", "late", "unknown"]


def test_strata_are_exclusive_and_census_comes_first():
    frame, census = make_frame(60, 40, 200, 12)
    staged = assign_strata(frame, census)
    assert staged["stratum"].isin([*STRATA, CENSUS]).all()
    assert (staged.loc[staged["note_id"].isin(census), "stratum"] == CENSUS).all()
    assert (staged.loc[staged["type_a"].eq(1), "stratum"] == "flagged").all()
    assert staged["stratum"].eq(CENSUS).sum() == 12
    assert len(staged) == len(frame)


def test_a_census_addendum_matched_by_the_rule_is_refused():
    frame, census = make_frame(20, 10, 50, 5)
    flagged_id = frame.loc[frame["type_a"].eq(1), "note_id"].iloc[0]
    with pytest.raises(ValueError, match="census"):
        assign_strata(frame, [*census, flagged_id])


def test_unknown_census_ids_and_duplicate_note_ids_are_refused():
    frame, census = make_frame(20, 10, 50, 5)
    with pytest.raises(ValueError):
        assign_strata(frame, [*census, "not-in-frame"])
    with pytest.raises(ValueError):
        assign_strata(pd.concat([frame, frame.iloc[:1]]), census)


def test_plan_gives_half_per_period_and_moves_the_shortfall():
    full = {(s, p): 500 for s in STRATA for p in PERIODS}
    plan = plan_allocation(full)
    assert plan["short"] == []
    assert {k: v for k, v in plan["plan"].items()} == {
        ("flagged", "early"): 75, ("flagged", "late"): 75,
        ("unflagged_biopsy", "early"): 50, ("unflagged_biopsy", "late"): 50,
        ("unflagged_other", "early"): 100, ("unflagged_other", "late"): 100}
    scarce = dict(full)
    scarce[("unflagged_biopsy", "early")] = 20
    plan = plan_allocation(scarce)["plan"]
    assert plan[("unflagged_biopsy", "early")] == 20 and plan[("unflagged_biopsy", "late")] == 80
    both = dict(full)
    both[("unflagged_biopsy", "early")] = 20
    both[("unflagged_biopsy", "late")] = 30
    result = plan_allocation(both)
    assert result["short"] == ["unflagged_biopsy"]
    assert result["plan"][("unflagged_biopsy", "early")] == 20 and result["plan"][("unflagged_biopsy", "late")] == 30


def test_draw_has_the_planned_sizes_and_one_item_per_patient_and_cell():
    staged, plan, report, sample = drawn()
    main = sample.loc[~sample["stratum"].eq(CENSUS)]
    assert not main.duplicated(["stratum", "period", "subject_id"]).any()
    for cell, wanted in plan.items():
        got = ((main["stratum"] == cell[0]) & (main["period"] == cell[1])).sum()
        assert got == wanted == report[cell]["drawn"]
    assert (sample["stratum"] == CENSUS).sum() == 25
    assert main["note_id"].is_unique and sample["note_id"].is_unique


def test_weights_are_the_inverse_inclusion_probabilities():
    staged, plan, report, sample = drawn()
    for stratum in STRATA:
        for period in PERIODS:
            in_cell = staged.loc[staged["stratum"].eq(stratum) & staged["period"].eq(period)]
            cell = sample.loc[sample["stratum"].eq(stratum) & sample["period"].eq(period)]
            items = in_cell.groupby("subject_id").size()
            expected = in_cell["subject_id"].nunique() / len(cell) * items.loc[cell["subject_id"]].to_numpy()
            assert cell["weight"].to_numpy() == pytest.approx(expected)
    assert (sample.loc[sample["stratum"].eq(CENSUS), "weight"] == 1).all()


def test_weighted_estimates_are_unbiased_for_patients_with_several_items():
    frame, census = make_frame(400, 200, 1200, 10, seed=11)
    staged = assign_strata(frame, census)
    multi = staged.groupby("subject_id")["note_id"].transform("size").gt(1)
    truth = {s: multi[staged["stratum"].eq(s)].mean() for s in STRATA}
    counts = frame_counts(staged)["patients"]
    plan = plan_allocation({(s, p): int(counts.loc[s, p]) for s in STRATA for p in PERIODS})["plan"]
    lookup = pd.Series(multi.to_numpy(), index=staged["note_id"])
    estimates = {s: [] for s in STRATA}
    for run in range(300):
        sample, _ = draw_sample(staged, plan, seed=run)
        for s in STRATA:
            cell = sample.loc[sample["stratum"].eq(s)]
            estimates[s].append(np.sum(cell["weight"] * lookup.loc[cell["note_id"]].to_numpy()) / cell["weight"].sum())
    for s in STRATA:
        assert abs(np.mean(estimates[s]) - truth[s]) < 0.01, s


def test_the_draw_does_not_depend_on_the_row_order_of_the_frame():
    frame, census = make_frame()
    a = drawn(frame, census)[3]
    b = drawn(frame.sample(frac=1, random_state=5).reset_index(drop=True), census)[3]
    pd.testing.assert_frame_equal(a, b)


def test_the_draw_is_reproducible_and_depends_on_the_seed():
    a = drawn()[3]
    b = drawn()[3]
    pd.testing.assert_frame_equal(a, b)
    c = drawn(seed=AUDIT_SEED + 1)[3]
    assert set(a["note_id"]) != set(c["note_id"])


def test_reading_order_is_a_permutation_and_every_initial_part_is_stratified():
    staged, plan, report, sample = drawn()
    assert sorted(sample["read_order"]) == list(range(1, len(sample) + 1))
    main = sample.loc[~sample["stratum"].eq(CENSUS)].sort_values("read_order")
    cells = main.groupby(["stratum", "period"]).size()
    for prefix in (60, 150, 300):
        head = main.head(prefix).groupby(["stratum", "period"]).size()
        for cell, total in cells.items():
            expected = prefix * total / len(main)
            assert abs(head.get(cell, 0) - expected) <= 3, (prefix, cell)


def test_second_reader_is_a_random_subset_of_the_main_sample():
    staged, plan, report, sample = drawn()
    subset = sample.loc[sample["second_reader"].eq(1)]
    assert len(subset) == SECOND_READER_SIZE
    assert not subset["stratum"].eq(CENSUS).any()
    assert sorted(subset["reader2_order"]) == list(range(1, SECOND_READER_SIZE + 1))
    assert (sample.loc[sample["second_reader"].eq(0), "reader2_order"] == 0).all()


def test_second_reader_needs_a_large_enough_main_sample():
    frame, census = make_frame(5, 5, 20, 3)
    staged = assign_strata(frame, census)
    sample, _ = draw_sample(staged, {("unflagged_other", "early"): 10})
    with pytest.raises(ValueError, match="second reader"):
        second_reader_subset(assign_reading_order(sample))


def test_seal_ignores_row_order_and_notices_any_change():
    sample = drawn()[3]
    base = seal(sample)
    assert seal(sample.sample(frac=1, random_state=3)) == base
    changed = sample.copy()
    changed.loc[changed.index[0], "read_order"] = 10_000
    assert seal(changed) != base
    swapped = sample.copy()
    swapped.loc[swapped.index[1], "note_id"] = "other-id"
    assert seal(swapped) != base
    assert seal(sample, extra="guideline-hash") != base
    assert seal(sample, seed=AUDIT_SEED + 1) != base


def test_reading_sheet_shows_no_identifier_stratum_or_flag():
    staged, plan, report, sample = drawn()
    ids = sample["note_id"]
    name = pd.Series("exam", index=ids)
    report_text = pd.Series("report", index=ids)
    addendum = pd.Series("addendum", index=ids)
    first = reading_sheet(sample, name, report_text, addendum, reader=1)
    second = reading_sheet(sample, name, report_text, addendum, reader=2)
    assert list(first.columns) == ["item_no", "exam_name", "report_text", "addendum_text", "label", "also_A", "comment"]
    assert first["item_no"].tolist() == list(range(1, len(sample) + 1))
    assert second["item_no"].tolist() == list(range(1, SECOND_READER_SIZE + 1))
    assert len(second) == SECOND_READER_SIZE
    with pytest.raises(ValueError):
        reading_sheet(sample, name, report_text, addendum, reader=3)


def test_frame_counts_cover_every_addendum_once():
    frame, census = make_frame()
    staged = assign_strata(frame, census)
    counts = frame_counts(staged)
    assert int(counts["items"].to_numpy().sum()) == len(frame)
    assert (counts["patients"].to_numpy() <= counts["items"].to_numpy()).all()


def test_census_items_are_spread_over_the_whole_order_and_the_order_depends_on_the_seed():
    staged, plan, report, sample = drawn()
    positions = sample.loc[sample["stratum"].eq(CENSUS), "read_order"] / len(sample)
    assert positions.min() < 0.3 and positions.max() > 0.7
    again = drawn(staged.drop(columns=["stratum", "period"]), list(staged.loc[staged["stratum"].eq(CENSUS), "note_id"]), seed=AUDIT_SEED + 5)[3]
    assert sample.sort_values("read_order")["note_id"].tolist() != again.sort_values("read_order")["note_id"].tolist()