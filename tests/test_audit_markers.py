import math

import numpy as np
import pandas as pd
import pytest

from addenda.audit_markers import (
    KAPPA_CLEARLY_POOR2,
    NO_ADDENDUM,
    SECOND_SIZE2,
    STAGE2_SEED,
    STRATA2,
    TARGETS2,
    addendum_mentioned,
    analyse2,
    assign_strata2,
    check_answers,
    design2,
    draw_stage2,
    final_answers,
    normalise_answers,
    order_stage2,
    check_q1_complete,
    check_q1_locked,
    normalise_q1,
    q1_sheet,
    reading_sheet2,
    unblind_sheet,
    role_rows,
    seal2,
    second_readings,
    stage2_counts,
)


def make_frame(n=20_000, seed=5):
    rng = np.random.default_rng(seed)
    has_addendum = (rng.random(n) < 0.3).astype(int)
    c1 = has_addendum * (rng.random(n) < 0.8)
    announced = (rng.random(n) < 0.02).astype(int)
    mention = np.maximum(announced, (rng.random(n) < 0.02).astype(int))
    return pd.DataFrame({
        "note_id": [f"n{i}" for i in range(n)],
        "subject_id": [f"s{rng.integers(0, n // 3)}" for _ in range(n)],
        "has_addendum": has_addendum,
        "has_unplanned_addendum": c1.astype(int),
        "marker_announced": announced,
        "marker_comparison_pending": (rng.random(n) < 0.03).astype(int),
        "marker_birads0": (rng.random(n) < 0.02).astype(int),
        "marker_prior_retrieval": (rng.random(n) < 0.01).astype(int),
        "mention": mention,
    })


def drawn(frame=None, seed=STAGE2_SEED):
    staged = assign_strata2(make_frame() if frame is None else frame)
    sample, report = draw_stage2(staged, seed=seed)
    key = second_readings(order_stage2(sample, seed), seed=seed)
    return staged, report, key


def truth_for(staged, seed=2, precision=0.92, missed=0.15, planned=0.7):
    rng = np.random.default_rng(seed)
    rate = staged["stratum"].map({"announced": precision, "mention_not_announced": missed,
                                  "pending_unplanned": 0.05, "birads_retrieval_unplanned": 0.05})
    q1 = np.where(rng.random(len(staged)) < rate, "yes", "no")
    q2 = np.where(rng.random(len(staged)) < planned, "yes", "no")
    q2 = np.where(staged["has_addendum"].eq(1), q2, "")
    return pd.DataFrame({"q1": q1, "q2": q2}, index=staged["note_id"])


def answers_for(key, truth, role="P"):
    rows = role_rows(key, role)
    t = truth.loc[rows["note_id"]]
    return normalise_answers(pd.DataFrame({"item_no": rows["read_order"].to_numpy(),
                                           "q1_announced": t["q1"].to_numpy(), "q2_planned": t["q2"].to_numpy()}))


def labelled(staged, key, truth, **kwargs):
    items = design2(staged, key)
    return final_answers(items, answers_for(key, truth), answers_for(key, truth, "A"), answers_for(key, truth, "B"),
                         None, **kwargs)


def test_mention_ignores_the_attending_review_header():
    assert addendum_mentioned("An addendum will follow when the outside films arrive.")
    assert addendum_mentioned("See addendum below for details")
    assert not addendum_mentioned("ADDENDUM AT ATTENDING REVIEW: I agree with the findings.")
    assert addendum_mentioned("ADDENDUM AT ATTENDING REVIEW: agree. A separate addendum will be issued.")
    assert not addendum_mentioned("No mention of anything planned.")
    assert not addendum_mentioned(None)


def test_strata_follow_the_priority_and_are_exclusive():
    staged = assign_strata2(make_frame())
    assert set(staged["stratum"]) <= set(STRATA2)
    assert staged["note_id"].is_unique
    s = staged.set_index("stratum")
    assert (staged.loc[staged["stratum"].eq("announced"), "marker_announced"] == 1).all()
    mention = staged.loc[staged["stratum"].eq("mention_not_announced")]
    assert (mention["mention"] == 1).all() and (mention["marker_announced"] == 0).all()
    for stratum in ("pending_unplanned", "birads_retrieval_unplanned"):
        part = staged.loc[staged["stratum"].eq(stratum)]
        assert (part["has_unplanned_addendum"] == 1).all() and (part["mention"] == 0).all()
    assert (staged.loc[staged["stratum"].eq("birads_retrieval_unplanned"), "marker_comparison_pending"] == 0).all()
    assert len(s) == len(staged)


def test_a_c1_report_without_addendum_is_refused():
    frame = make_frame(500)
    frame.loc[frame["has_addendum"].eq(0).idxmax(), "has_unplanned_addendum"] = 1
    with pytest.raises(ValueError, match="without an addendum"):
        assign_strata2(frame)


def test_draw_has_the_target_sizes_and_one_report_per_patient_and_stratum():
    staged, report, key = drawn()
    for stratum, target in TARGETS2.items():
        assert int(key["stratum"].eq(stratum).sum()) == target == report[stratum]["drawn"]
    assert not key.duplicated(["stratum", "subject_id"]).any()
    assert sorted(key["read_order"]) == list(range(1, len(key) + 1))
    assert int(key["second_reader"].sum()) == SECOND_SIZE2
    roles = key.loc[key["second_reader"].eq(1), "second_role"].value_counts()
    assert roles["A"] == roles["B"] == SECOND_SIZE2 // 2
    counts = stage2_counts(staged)
    assert (counts["patients"] <= counts["reports"]).all()


def test_weights_are_the_inverse_inclusion_probabilities():
    staged, report, key = drawn()
    items = design2(staged, key)
    for stratum in STRATA2:
        part = items.loc[items["stratum"].eq(stratum)]
        expected = part["stratum_patients"] / len(part) * part["items_in_stratum"]
        assert part["weight"].to_numpy() == pytest.approx(expected.to_numpy())
    changed = key.copy()
    changed.loc[0, "weight"] *= 2
    with pytest.raises(RuntimeError, match="weights"):
        design2(staged, changed)


def test_the_draw_is_reproducible_independent_of_row_order_and_depends_on_the_seed():
    frame = make_frame()
    a = drawn(frame)[2]
    b = drawn(frame.sample(frac=1, random_state=3).reset_index(drop=True))[2]
    pd.testing.assert_frame_equal(a, b)
    assert seal2(a) == seal2(a.sample(frac=1, random_state=1))
    c = drawn(frame, seed=STAGE2_SEED + 7)[2]
    assert set(a["note_id"]) != set(c["note_id"])
    assert seal2(a, extra="g1") != seal2(a, extra="g2")


def test_reading_order_is_stratified_in_every_initial_part():
    staged, report, key = drawn()
    ordered = key.sort_values("read_order")
    for prefix in (40, 90, 135):
        head = ordered.head(prefix)["stratum"].value_counts()
        for stratum, total in TARGETS2.items():
            assert abs(head.get(stratum, 0) - prefix * total / len(key)) <= 2


def test_sheets_show_no_stratum_and_mark_reports_without_addendum():
    staged, report, key = drawn()
    ids = key["note_id"]
    text = pd.Series("REPORT", index=ids)
    sheet = reading_sheet2(key, "P", pd.Series("EXAM", index=ids), text, pd.Series("ADDENDUM", index=ids))
    assert list(sheet.columns) == ["task", "item_no", "exam_name", "report_text", "addendum_text", "q1_announced",
                                   "q2_planned", "comment"]
    assert sheet["item_no"].tolist() == list(range(1, len(key) + 1))
    no_addendum = key.sort_values("read_order")["has_addendum"].eq(0).to_numpy()
    assert (sheet.loc[no_addendum, "addendum_text"] == NO_ADDENDUM).all()
    second = reading_sheet2(key, "A", pd.Series("EXAM", index=ids), text, pd.Series("ADDENDUM", index=ids))
    assert len(second) == SECOND_SIZE2 // 2 and (second["task"] == "second").all()
    with pytest.raises(ValueError):
        reading_sheet2(key, "X", text, text, text)


def test_answers_are_normalised_and_checked():
    raw = pd.DataFrame({"item_no": ["1", "2"], "q1_announced": ["Yes ", "UNCLEAR"], "q2_planned": ["", "no"]})
    out = normalise_answers(raw)
    assert out["q1_announced"].tolist() == ["yes", "unclear"] and out["q2_planned"].tolist() == ["", "no"]
    with pytest.raises(ValueError, match="unknown answers"):
        normalise_answers(raw.assign(q1_announced=["maybe", "yes"]))
    staged, report, key = drawn()
    truth = truth_for(staged)
    good = answers_for(key, truth)
    check_answers(good, key, "P", complete=True)
    stray = good.copy()
    first_without = key.loc[key["has_addendum"].eq(0), "read_order"].iloc[0]
    stray.loc[stray["item_no"].eq(first_without), "q2_planned"] = "yes"
    with pytest.raises(ValueError, match="without an addendum"):
        check_answers(stray, key, "P")
    with pytest.raises(ValueError, match="exactly the items"):
        check_answers(good.iloc[1:], key, "P")


def test_a_perfect_rule_meets_the_precision_target():
    staged, report, key = drawn()
    truth = truth_for(staged, precision=1.0, missed=0.0)
    items, extra = labelled(staged, key, truth)
    result = analyse2(items, extra["double"], reps=200)
    assert result["announcement_precision"]["estimate"] == 1.0
    assert result["announcement_precision"]["ci95"][0] >= 0.95
    assert result["announcement_target_met"] is True
    assert result["announcement_recall"]["estimate"] == 1.0
    assert result["announcement_recall"]["ci95"][0] < 1.0
    assert result["agreement"]["q1"]["kappa"] == 1.0


def test_estimates_are_unbiased_over_repeated_draws():
    frame = make_frame()
    staged = assign_strata2(frame)
    truth = truth_for(staged, precision=0.9, missed=0.2)
    yes = truth["q1"].eq("yes")
    true_precision = yes[staged.set_index("note_id")["stratum"].eq("announced")].mean()
    size = staged["stratum"].value_counts()
    missed = yes[staged.set_index("note_id")["stratum"].eq("mention_not_announced")].mean()
    true_recall = size["announced"] * true_precision / (size["announced"] * true_precision + size["mention_not_announced"] * missed)
    precision, recall = [], []
    for run in range(60):
        _, _, key = drawn(frame, seed=run)
        items, extra = labelled(staged, key, truth)
        result = analyse2(items, extra["double"], reps=0)
        precision.append(result["announcement_precision"]["estimate"])
        recall.append(result["announcement_recall"]["estimate"])
    assert np.mean(precision) == pytest.approx(true_precision, abs=0.015)
    assert np.mean(recall) == pytest.approx(true_recall, abs=0.03)


def test_disagreements_need_a_consensus():
    staged, report, key = drawn()
    truth = truth_for(staged)
    items = design2(staged, key)
    double = key.loc[key["second_role"].eq("A")].iloc[0]
    other = truth.copy()
    other.loc[double["note_id"], "q1"] = "no" if truth.loc[double["note_id"], "q1"] == "yes" else "yes"
    with pytest.raises(RuntimeError, match=str(int(double["read_order"]))):
        final_answers(items, answers_for(key, truth), answers_for(key, other, "A"), answers_for(key, truth, "B"), None)
    consensus = normalise_answers(pd.DataFrame({"item_no": [double["read_order"]], "q1_announced": ["unclear"],
                                                "q2_planned": [truth.loc[double["note_id"], "q2"]]}))
    done, extra = final_answers(items, answers_for(key, truth), answers_for(key, other, "A"), answers_for(key, truth, "B"),
                                consensus)
    assert extra["info"]["disagreements"] == 1
    assert done.set_index("note_id").loc[double["note_id"], "q1"] == "unclear"


def test_second_readings_may_be_partial():
    staged, report, key = drawn()
    truth = truth_for(staged)
    items = design2(staged, key)
    part = answers_for(key, truth, "A")
    part.loc[part.index[10:], ["q1_announced", "q2_planned"]] = ""
    done, extra = final_answers(items, answers_for(key, truth), part, None, None)
    assert extra["info"]["double_read"] == 10


def test_a_partial_primary_reading_uses_only_the_prefix():
    staged, report, key = drawn()
    truth = truth_for(staged)
    items = design2(staged, key)
    primary = answers_for(key, truth)
    primary.loc[primary["item_no"] > 100, ["q1_announced", "q2_planned"]] = ""
    with pytest.raises(RuntimeError, match="not answered"):
        final_answers(items, primary, None, None, None)
    done, extra = final_answers(items, primary, None, None, None, allow_partial=True)
    assert extra["info"]["items_read"] == 100 and done["read_order"].max() == 100
    result = analyse2(done, extra["double"], reps=0)
    assert 0 < result["announcement_precision"]["estimate"] <= 1


def test_unclear_answers_are_left_out_and_bracketed():
    staged, report, key = drawn()
    truth = truth_for(staged)
    announced = key.loc[key["stratum"].eq("announced"), "note_id"].iloc[:5]
    truth.loc[announced, "q1"] = "unclear"
    items, extra = labelled(staged, key, truth)
    result = analyse2(items, extra["double"], reps=0)
    low = result["sensitivity_unclear"]["unclear_as_no"]["precision"]
    high = result["sensitivity_unclear"]["unclear_as_yes"]["precision"]
    assert result["unclear_q1"] == 5
    assert low <= result["announcement_precision"]["estimate"] <= high


def test_poor_agreement_is_flagged():
    staged, report, key = drawn()
    truth = truth_for(staged, precision=0.5, missed=0.5)
    double = key.loc[key["second_reader"].eq(1), "note_id"]
    flipped = truth.copy()
    flipped.loc[double.iloc[::2], "q1"] = np.where(truth.loc[double.iloc[::2], "q1"] == "yes", "no", "yes")
    items = design2(staged, key)
    consensus = normalise_answers(pd.DataFrame({"item_no": key.set_index("note_id").loc[double, "read_order"].to_numpy(),
                                                "q1_announced": truth.loc[double, "q1"].to_numpy(),
                                                "q2_planned": truth.loc[double, "q2"].to_numpy()}))
    done, extra = final_answers(items, answers_for(key, truth), answers_for(key, flipped, "A"), answers_for(key, flipped, "B"),
                                consensus)
    agreement = analyse2(done, extra["double"], reps=100)["agreement"]
    assert agreement["q1"]["kappa"] < KAPPA_CLEARLY_POOR2 and agreement["clearly_poor"] is True


def test_planned_shares_use_only_reports_with_an_addendum():
    staged, report, key = drawn()
    truth = truth_for(staged, planned=1.0)
    items, extra = labelled(staged, key, truth)
    shares = analyse2(items, extra["double"], reps=0)["planned_share"]
    for stratum in ("pending_unplanned", "birads_retrieval_unplanned"):
        assert shares[stratum]["estimate"] == 1.0 and shares[stratum]["n"] == TARGETS2[stratum]
    assert not math.isnan(shares["announced"]["estimate"])


def test_part_1_hides_the_addendum_and_part_2_writes_the_q1_answers_in():
    staged, report, key = drawn()
    ids = key["note_id"]
    text = pd.Series("REPORT", index=ids)
    full = reading_sheet2(key, "P", pd.Series("EXAM", index=ids), text, pd.Series("ADDENDUM", index=ids))
    part1 = q1_sheet(full)
    assert list(part1.columns) == ["task", "item_no", "exam_name", "report_text", "q1_announced", "comment"]
    assert "ADDENDUM" not in part1.to_csv() and "addendum_text" not in part1.columns
    part1["q1_announced"] = ["Yes", "NO", "unclear"] * (len(part1) // 3) + ["yes"] * (len(part1) % 3)
    part1["comment"] = "generic"
    q1 = normalise_q1(part1)
    assert set(q1["q1_announced"]) == {"yes", "no", "unclear"}
    check_q1_complete(q1, full["item_no"])
    final = unblind_sheet(full, q1)
    assert list(final.columns) == list(full.columns)
    assert final["q1_announced"].tolist() == q1["q1_announced"].tolist() and (final["comment"] == "generic").all()
    assert (final["q2_planned"] == "").all()


def test_an_incomplete_or_wrong_part_1_is_refused():
    q1 = pd.DataFrame({"item_no": [1, 2, 3], "q1_announced": ["yes", "", "no"], "comment": ""})
    with pytest.raises(ValueError, match="no q1 answer yet"):
        check_q1_complete(q1, [1, 2, 3])
    with pytest.raises(ValueError, match="exactly the items"):
        check_q1_complete(q1.iloc[:2], [1, 2, 3])
    with pytest.raises(ValueError, match="unknown answers"):
        normalise_q1(pd.DataFrame({"item_no": ["1"], "q1_announced": ["maybe"]}))
    with pytest.raises(ValueError, match="no valid item number"):
        normalise_q1(pd.DataFrame({"item_no": [""], "q1_announced": ["yes"]}))


def test_the_q1_lock_names_the_changed_items():
    saved = pd.DataFrame({"item_no": [1, 2, 3], "q1_announced": ["yes", "no", "no"], "comment": ""})
    answers = pd.DataFrame({"item_no": [1, 2, 3], "q1_announced": ["yes", "yes", "unclear"], "q2_planned": ""})
    with pytest.raises(ValueError, match=r"items \[2, 3\]"):
        check_q1_locked(answers, saved)
    check_q1_locked(answers.assign(q1_announced=["yes", "no", "no"]), saved)
