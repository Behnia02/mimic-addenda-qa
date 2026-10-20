import math

import numpy as np
import pandas as pd
import pytest

from addenda.audit_analysis import (
    KAPPA_CLEARLY_POOR,
    analyse,
    cohen_kappa,
    design_table,
    final_labels,
    normalise_sheet,
    stratum_proportion,
    type_a_value,
    wilson,
)
from addenda.audit_frame import (
    CENSUS,
    PERIODS,
    STRATA,
    assign_reading_order,
    assign_strata,
    draw_sample,
    frame_counts,
    plan_allocation,
    second_reader_subset,
)


def make_frame(n_flagged=600, n_biopsy=300, n_other=2000, n_census=25, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    patients = 3 * (n_flagged + n_biopsy + n_other) // 4
    for kind, count, name, type_a in (("flagged", n_flagged, "US BREAST BIOPSY", 1),
                                       ("biopsy", n_biopsy, "CT GUIDED LUNG BX", 0),
                                       ("other", n_other, "CHEST (PA AND LAT)", 0)):
        for _ in range(count):
            rows.append({"note_id": f"n{len(rows)}", "subject_id": f"s{rng.integers(0, patients)}", "type_a": type_a,
                         "main_exam_name": name, "approx_exam_year": int(rng.integers(2008, 2021)), "kind": kind})
    frame = pd.DataFrame(rows)
    census = list(frame.loc[frame["kind"].eq("other"), "note_id"].iloc[:n_census])
    return frame.drop(columns="kind"), census


def make_truth(staged, seed=1, miss_rate=0.03, false_rate=0.04):
    rng = np.random.default_rng(seed)
    label = np.where(rng.random(len(staged)) < 0.15, "B", "C").astype(object)
    flagged = staged["stratum"].eq("flagged").to_numpy()
    label[flagged & (rng.random(len(staged)) >= false_rate)] = "A"
    label[~flagged & (rng.random(len(staged)) < miss_rate)] = "A"
    return pd.Series(label, index=staged["note_id"].to_numpy())


def drawn(frame, census, seed=20261019):
    staged = assign_strata(frame, census)
    patients = frame_counts(staged)["patients"]
    plan = plan_allocation({(s, p): int(patients.loc[s, p]) for s in STRATA for p in PERIODS})["plan"]
    sample, _ = draw_sample(staged, plan, seed)
    key = second_reader_subset(assign_reading_order(sample, seed), seed=seed)
    return staged, design_table(staged, key)


def sheet(items, truth, order="read_order"):
    rows = items.loc[items[order].gt(0)] if order == "reader2_order" else items
    return normalise_sheet(pd.DataFrame({"item_no": rows[order], "label": rows["note_id"].map(truth).to_numpy(),
                                         "also_A": ""}))


def labelled_setup(truth_seed=1, draw_seed=20261019, **truth_args):
    frame, census = make_frame()
    staged, items = drawn(frame, census, draw_seed)
    truth = make_truth(staged, truth_seed, **truth_args)
    labelled, extra = final_labels(items, sheet(items, truth), sheet(items, truth, "reader2_order"), None)
    return staged, truth, items, labelled, extra


def test_sheet_labels_are_normalised_and_checked():
    raw = pd.DataFrame({"item_no": ["1", "2", "3", "4"], "label": ["a", " B", "Unclear", ""], "also_A": ["", "X", "", ""]})
    out = normalise_sheet(raw)
    assert out["label"].tolist() == ["A", "B", "unclear", ""]
    assert out["also_a"].tolist() == [False, True, False, False]
    with pytest.raises(ValueError, match="unknown labels"):
        normalise_sheet(raw.assign(label=["A", "D", "C", "B"]))
    with pytest.raises(ValueError, match="also_A"):
        normalise_sheet(raw.assign(also_A=["yes", "", "", ""]))
    with pytest.raises(ValueError, match="unique"):
        normalise_sheet(raw.assign(item_no=["1", "1", "2", "3"]))


def test_type_a_counts_the_tick_and_leaves_unclear_out():
    label = pd.Series(["A", "B", "C", "unclear", "unclear", "C"])
    tick = pd.Series([False, False, False, False, True, True])
    value = type_a_value(label, tick)
    assert value.iloc[[0, 1, 2, 4, 5]].tolist() == [1.0, 0.0, 0.0, 1.0, 1.0]
    assert math.isnan(value.iloc[3])


def test_wilson_reproduces_the_numbers_of_the_c7_record():
    assert wilson(1.0, 150)[0] == pytest.approx(0.975, abs=0.001)
    assert wilson(1.0, 75)[0] == pytest.approx(0.951, abs=0.001)
    assert wilson(143 / 150, 150)[0] >= 0.90 > wilson(142 / 150, 150)[0]


def test_a_perfect_rule_meets_the_targets():
    frame, census = make_frame()
    staged, items = drawn(frame, census)
    truth = pd.Series(np.where(staged["type_a"].eq(1), "A", "C"), index=staged["note_id"].to_numpy())
    labelled, extra = final_labels(items, sheet(items, truth), sheet(items, truth, "reader2_order"), None)
    result = analyse(labelled, extra["double"], reps=50)
    assert result["precision"]["estimate"] == 1.0
    assert result["precision"]["ci95"][0] == pytest.approx(wilson(1.0, 150)[0])
    assert result["recall_overall"]["estimate"] == 1.0
    assert result["targets_met"] is True
    assert result["agreement"]["kappa_a_vs_not_a"] == 1.0
    assert result["agreement"]["percent_agreement_a_vs_not_a"] == 1.0


def test_the_key_must_match_the_frame():
    frame, census = make_frame()
    staged, items = drawn(frame, census)
    key = items[["note_id", "subject_id", "stratum", "period", "weight", "cell_rank", "read_order",
                 "second_reader", "reader2_order"]].copy()
    changed = key.copy()
    changed.loc[changed["stratum"].eq("flagged").idxmax(), "weight"] *= 2
    with pytest.raises(RuntimeError, match="weights"):
        design_table(staged, changed)
    with pytest.raises(RuntimeError, match="not in the frame"):
        design_table(staged.loc[~staged["note_id"].eq(key["note_id"].iloc[0])], key)


def test_estimates_are_unbiased_over_repeated_draws():
    frame, census = make_frame()
    staged = assign_strata(frame, census)
    truth = make_truth(staged, seed=4, miss_rate=0.05, false_rate=0.06)
    is_a = staged["note_id"].map(truth).eq("A")
    true_precision = is_a[staged["stratum"].eq("flagged")].mean()
    true_recall = (is_a & staged["stratum"].eq("flagged")).sum() / is_a.sum()
    precision, recall = [], []
    for run in range(60):
        _, items = drawn(frame, census, seed=run)
        labelled, extra = final_labels(items, sheet(items, truth), sheet(items, truth, "reader2_order"), None)
        result = analyse(labelled, extra["double"], reps=0)
        precision.append(result["precision"]["estimate"])
        recall.append(result["recall_overall"]["estimate"])
    assert np.mean(precision) == pytest.approx(true_precision, abs=0.01)
    assert np.mean(recall) == pytest.approx(true_recall, abs=0.02)


def test_unclear_items_are_left_out_and_the_sensitivity_brackets_the_estimate():
    staged, truth, items, _, _ = labelled_setup()
    flagged = items.loc[items["stratum"].eq("flagged"), "note_id"].iloc[:6]
    unclear = truth.copy()
    unclear[flagged] = "unclear"
    labelled, extra = final_labels(items, sheet(items, unclear), sheet(items, unclear, "reader2_order"), None)
    result = analyse(labelled, extra["double"], reps=0)
    assert result["unclear_items"] == 6
    low = result["sensitivity_unclear"]["unclear_as_not_a"]["precision"]
    high = result["sensitivity_unclear"]["unclear_as_a"]["precision"]
    assert low <= result["precision"]["estimate"] <= high and low < high


def test_disagreements_need_a_consensus_and_the_consensus_is_used():
    staged, truth, items, _, _ = labelled_setup()
    double = items.loc[items["second_reader"].eq(1)].sort_values("reader2_order")
    target = double.iloc[0]
    other = truth.copy()
    other[target["note_id"]] = "B" if truth[target["note_id"]] != "B" else "C"
    with pytest.raises(RuntimeError, match=str(int(target["read_order"]))):
        final_labels(items, sheet(items, truth), sheet(items, other, "reader2_order"), None)
    consensus = normalise_sheet(pd.DataFrame({"item_no": [target["read_order"]], "label": ["unclear"], "also_A": [""]}))
    labelled, extra = final_labels(items, sheet(items, truth), sheet(items, other, "reader2_order"), consensus)
    assert extra["info"]["disagreements"] == 1
    assert labelled.set_index("note_id").loc[target["note_id"], "label"] == "unclear"
    empty = consensus.assign(label=[""])
    with pytest.raises(RuntimeError, match="lacks"):
        final_labels(items, sheet(items, truth), sheet(items, other, "reader2_order"), empty)


def test_a_partial_reading_uses_only_the_labelled_prefix():
    staged, truth, items, _, _ = labelled_setup()
    first = sheet(items, truth)
    first.loc[first["item_no"] > 200, "label"] = ""
    with pytest.raises(RuntimeError, match="no label"):
        final_labels(items, first, sheet(items, truth, "reader2_order"), None)
    labelled, extra = final_labels(items, first, sheet(items, truth, "reader2_order"), None, allow_partial=True)
    assert extra["info"]["items_read"] == 200 and extra["info"]["complete"] is False
    assert labelled["read_order"].max() == 200
    result = analyse(labelled, extra["double"], reps=0)
    assert 0 < result["precision"]["estimate"] <= 1


def test_cohen_kappa_on_known_tables():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert math.isnan(cohen_kappa([1, 1], [1, 1]))
    assert math.isnan(cohen_kappa([], []))


def test_poor_agreement_is_flagged():
    staged, truth, items, _, _ = labelled_setup()
    double = items.loc[items["second_reader"].eq(1)]
    flipped = truth.copy()
    for note in double["note_id"].iloc[::2]:
        flipped[note] = "C" if truth[note] == "A" else "A"
    consensus = normalise_sheet(pd.DataFrame({"item_no": double["read_order"], "label": double["note_id"].map(truth).to_numpy(),
                                              "also_A": ""}))
    labelled, extra = final_labels(items, sheet(items, truth), sheet(items, flipped, "reader2_order"), consensus)
    agreement = analyse(labelled, extra["double"], reps=50)["agreement"]
    assert agreement["kappa_a_vs_not_a"] < KAPPA_CLEARLY_POOR and agreement["clearly_poor"] is True
    lo, hi = agreement["kappa_a_vs_not_a_ci95"]
    assert lo <= agreement["kappa_a_vs_not_a"] <= hi
    assert 0.0 <= agreement["percent_agreement_a_vs_not_a"] < 1.0


def test_a_large_gap_between_the_periods_is_flagged():
    staged, truth, items, _, _ = labelled_setup()
    late_flagged = items.loc[items["stratum"].eq("flagged") & items["period"].eq("late"), "note_id"]
    worse = truth.copy()
    worse[late_flagged.iloc[: len(late_flagged) // 4]] = "C"
    labelled, extra = final_labels(items, sheet(items, worse), sheet(items, worse, "reader2_order"), None)
    precision = analyse(labelled, extra["double"], reps=0)["precision"]
    assert precision["period_gap_over_limit"] is True
    assert precision["by_period"]["early"]["estimate"] > precision["by_period"]["late"]["estimate"]
    assert precision["met"] is False


def test_census_type_a_lowers_the_recall_as_a_known_count():
    staged, truth, items, labelled, extra = labelled_setup(miss_rate=0.0)
    base = analyse(labelled, extra["double"], reps=0)
    census_ids = items.loc[items["stratum"].eq(CENSUS), "note_id"]
    more = truth.copy()
    more[census_ids.iloc[:10]] = "A"
    relabelled, extra2 = final_labels(items, sheet(items, more), sheet(items, more, "reader2_order"), None)
    result = analyse(relabelled, extra2["double"], reps=0)
    assert result["census"]["type_a"] == base["census"]["type_a"] + 10
    assert result["recall_overall"]["estimate"] < base["recall_overall"]["estimate"]


def test_intervals_contain_the_estimates():
    staged, truth, items, labelled, extra = labelled_setup()
    result = analyse(labelled, extra["double"], reps=200)
    for name in ("recall_overall", "recall_biopsy"):
        lo, hi = result[name]["ci95"]
        assert lo <= result[name]["estimate"] <= hi
    for name in ("among_unflagged", "among_all"):
        lo, hi = result["type_b_share"][name]["ci95"]
        assert lo <= result["type_b_share"][name]["estimate"] <= hi


def synthetic_cells(missed_biopsy=0, missed_other=0, flagged_errors=2, read_all=False):
    """Six cells with the frame sizes of the real audit; type A is 1 for the flagged items except some errors."""
    spec = [("flagged", "early", 75, 1036), ("flagged", "late", 75, 2659),
            ("unflagged_biopsy", "early", 50, 266), ("unflagged_biopsy", "late", 50, 103),
            ("unflagged_other", "early", 100, 6431), ("unflagged_other", "late", 100, 7367)]
    rows = []
    for stratum, period, n, size in spec:
        if read_all:
            n = size = min(size, 60)
        for _ in range(n):
            rows.append({"stratum": stratum, "period": period, "cell": f"{stratum}|{period}", "cell_items": size,
                         "cell_patients": size, "items_in_cell": 1, "weight": size / n,
                         "biopsy": stratum != "unflagged_other", "type_a": 1.0 if stratum == "flagged" else 0.0,
                         "type_b": 0.0})
    items = pd.DataFrame(rows)
    for stratum, k in (("unflagged_biopsy", missed_biopsy), ("unflagged_other", missed_other)):
        items.loc[items.index[items["stratum"].eq(stratum)][:k], "type_a"] = 1.0
    items.loc[items.index[items["stratum"].eq("flagged")][:flagged_errors], "type_a"] = 0.0
    census = pd.DataFrame([{"stratum": CENSUS, "period": "early", "cell": "census|early", "cell_items": 25,
                            "cell_patients": 25, "items_in_cell": 1, "weight": 1.0, "biopsy": False, "type_a": 0.0,
                            "type_b": 0.0}] * 25)
    return pd.concat([items, census], ignore_index=True)


def test_no_missed_type_a_does_not_give_an_interval_of_width_zero():
    from addenda.audit_analysis import jeffreys_ratios, ratios
    items = synthetic_cells(missed_biopsy=0, missed_other=0)
    assert ratios(items)["recall_overall"] == 1.0
    lo, hi = jeffreys_ratios(items, reps=2000)["recall_overall"]
    assert hi == 1.0 and lo < 0.99, (lo, hi)


def test_more_missed_type_a_lowers_the_lower_limit_and_the_draws_are_reproducible():
    from addenda.audit_analysis import jeffreys_ratios
    lows = [jeffreys_ratios(synthetic_cells(missed_other=k), reps=1000)["recall_overall"][0] for k in (0, 1, 3, 6)]
    assert lows == sorted(lows, reverse=True) and lows[0] > lows[-1]
    first = jeffreys_ratios(synthetic_cells(missed_other=2), reps=500)
    again = jeffreys_ratios(synthetic_cells(missed_other=2), reps=500)
    assert first == again


def test_a_cell_read_in_full_adds_no_uncertainty():
    from addenda.audit_analysis import jeffreys_ratios, ratios
    items = synthetic_cells(missed_biopsy=1, missed_other=2, read_all=True)
    point = ratios(items)["recall_overall"]
    lo, hi = jeffreys_ratios(items, reps=500)["recall_overall"]
    assert lo == pytest.approx(point) and hi == pytest.approx(point)


def test_the_interval_is_wide_enough_for_the_c7_example():
    """C7 section 8.1: 300 unflagged items without a miss still allow a recall of about 96 % in the frame of 14,000."""
    from addenda.audit_analysis import jeffreys_ratios
    lo, _ = jeffreys_ratios(synthetic_cells(), reps=4000)["recall_overall"]
    assert 0.90 < lo < 0.97


def test_stratum_proportion_weights_the_periods_by_their_frame_size():
    items = pd.DataFrame({
        "stratum": ["flagged"] * 4, "period": ["early", "early", "late", "late"], "cell": ["e", "e", "l", "l"],
        "cell_items": [100, 100, 300, 300], "cell_patients": [100, 100, 300, 300], "items_in_cell": [1, 1, 1, 1],
        "type_a": [1.0, 1.0, 0.0, 1.0]})
    assert stratum_proportion(items, "flagged", "type_a")["estimate"] == pytest.approx(0.25 * 1.0 + 0.75 * 0.5)


def test_a_comment_equal_to_pending_marks_the_item_and_nothing_else_does():
    raw = pd.DataFrame({"item_no": ["1", "2", "3", "4"], "label": ["C", "C", "C", "C"], "also_A": ["", "", "", ""],
                        "comment": ["pending", " Pending ", "pending results", ""], "pending": ["", "", "", "x"]})
    assert list(normalise_sheet(raw)["pending"]) == [True, True, False, True]
    assert not normalise_sheet(raw.drop(columns=["comment", "pending"]))["pending"].any()


def test_pending_items_labelled_c_are_counted_as_a_in_the_sensitivity_only():
    staged, truth, items, _, _ = labelled_setup(miss_rate=0.0, false_rate=0.0)
    flagged = items.loc[items["stratum"].eq("flagged")].sort_values("read_order").iloc[:8]
    marked = truth.copy()
    marked[flagged["note_id"]] = "C"
    first = sheet(items, marked).assign(pending=lambda d: d["item_no"].isin(flagged["read_order"]))
    second = sheet(items, marked, "reader2_order")
    second["pending"] = False
    in_second = items.loc[items["second_reader"].eq(1)].set_index("reader2_order")["read_order"]
    second["pending"] = second["item_no"].map(in_second).isin(flagged["read_order"]).to_numpy()
    labelled, extra = final_labels(items, first, second, None)
    result = analyse(labelled, extra["double"], reps=0)
    assert result["pending_items"] == 8
    assert result["precision"]["estimate"] < 1.0
    assert result["sensitivity_unclear"]["pending_as_a"]["precision"] == pytest.approx(1.0)
    assert result["sensitivity_unclear"]["pending_as_a"]["recall_overall"] == pytest.approx(result["recall_overall"]["estimate"])
