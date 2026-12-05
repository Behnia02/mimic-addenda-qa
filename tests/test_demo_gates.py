"""Checklist gates: each item fires on its trigger and not without it. Made-up report texts."""
import pytest

from _models_synthetic import COLON
from addenda import text_features as tf
from addenda.demo import gates as G


def report(**sections):
    """Sections in the given order, headers built at run time (leak guard)."""
    return "\n\n".join(f"{name.upper()}{COLON} {body}" for name, body in sections.items())


def fires(text, exam="CT ABDOMEN"):
    return {k: g.fires for k, g in G.all_gates(text, exam).items()}


CLEAN = report(indication="Cough.", findings="The lungs are clear. Heart size is normal.",
               impression="No acute cardiopulmonary process.")


def test_clean_report_fires_only_impression_findings():
    f = fires(CLEAN, "CHEST (PA AND LAT)")
    assert f == {"left_right": False, "dictation": False, "impression_findings": True, "hedging": False,
                 "comparison": False, "recommendation": False, "communication": False}


def test_all_items_listed_once():
    assert set(G.ITEMS) == set(G.RULE_ITEMS) | set(G.LLM_ITEMS)
    assert not set(G.RULE_ITEMS) & set(G.LLM_ITEMS)
    assert set(G.all_gates(CLEAN, "")) == set(G.ITEMS)


def test_every_passage_is_an_exact_substring():
    text = report(comparison="Prior study requested.",
                  findings="A 1 cm nodule in the left lower lobe. There is one\nsmall effusion.",
                  impression="Possible nodule in the right lower lobe. Follow-up CT is recommended.")
    for gate in G.all_gates(text, "CT CHEST").values():
        for p in gate.passages:
            assert text[p.start:p.end] == p.text and p.text.strip() == p.text


# --- left/right -----------------------------------------------------------------------------------------------

def test_left_right_s1_with_both_passages_and_sides():
    text = report(findings="Simple cyst in the left kidney.", impression="Simple cyst in the right kidney.")
    g = G.all_gates(text, "CT ABDOMEN")["left_right"]
    assert g.fires and g.triggers == ("S1",)
    assert g.meta["S1"] == {"findings_side": "left", "impression_side": "right"}
    assert [p.section for p in g.passages] == ["findings", "impression"]


def test_left_right_x1_exam_side():
    text = report(findings="Effusion.", impression="Fracture of the right fifth metatarsal.")
    g = G.all_gates(text, "FOOT AP,LAT & OBL LEFT")["left_right"]
    assert g.fires and "X1" in g.triggers and g.meta["X1"]["exam_side"] == "left"


@pytest.mark.parametrize("findings, impression, exam", [
    ("Left and right effusions.", "Bilateral effusions.", "CHEST"),          # bilateral, no conflict
    ("Left effusion.", "Left effusion.", "CHEST"),                           # same side
    ("Left effusion.", "Left effusion, right atelectasis.", "CHEST"),        # impression two sides
])
def test_left_right_not_firing(findings, impression, exam):
    assert not G.all_gates(report(findings=findings, impression=impression), exam)["left_right"].fires


def test_x2_alone_is_not_used():
    # unilateral exam, impression mentions both sides: X2 but not X1, and not S1
    text = report(findings="No fracture.", impression="Left knee effusion, compared with the right.")
    g = G.all_gates(text, "KNEE (2 VIEWS) LEFT")["left_right"]
    assert not g.fires


# --- comparison -----------------------------------------------------------------------------------------------

def test_comparison_pending_marker_matches_the_feature():
    text = report(comparison="Outside films requested.", findings="Normal.", impression="Normal.")
    g = G.all_gates(text, "CHEST")["comparison"]
    assert g.fires and "comparison_pending" in g.triggers
    assert tf.comparison_category(G.comparison_section_text(text)) == "pending"
    assert g.passages[0].section == "comparison"


def test_prior_retrieval_and_birads0():
    text = report(findings="Mass in the upper outer quadrant.",
                  impression="BI-RADS 0. We will attempt to obtain prior outside mammograms.")
    g = G.all_gates(text, "MAMMOGRAM")["comparison"]
    assert set(g.triggers) == {"prior_retrieval", "birads_0"}
    assert all(p.section == "impression" for p in g.passages)


def test_no_prior_is_not_pending():
    text = report(comparison="None.", findings="Normal.", impression="Normal.")
    assert not G.all_gates(text, "CHEST")["comparison"].fires


# --- judgment items -------------------------------------------------------------------------------------------

def test_dictation_needs_whole_word_one_or_none():
    assert G.all_gates(report(findings="There is one small nodule.", impression="Nodule."), "CT")["dictation"].fires
    assert G.all_gates(report(findings="None.", impression="Normal."), "CT")["dictation"].fires
    assert not G.all_gates(report(findings="Done. Bone is normal.", impression="Normal."), "CT")["dictation"].fires


def test_impression_findings_not_applicable_without_both_sections():
    assert not G.all_gates(report(impression="Normal study."), "CT")["impression_findings"].fires
    assert not G.all_gates("Normal chest radiograph without headers.", "CHEST")["impression_findings"].fires


def test_hedging_only_in_the_impression():
    only_findings = report(findings="Possible small effusion.", impression="No acute process.")
    in_impression = report(findings="Opacity.", impression="Cannot exclude early pneumonia.")
    assert not G.all_gates(only_findings, "CHEST")["hedging"].fires
    g = G.all_gates(in_impression, "CHEST")["hedging"]
    assert g.fires and g.passages[0].section == "impression"


def test_recommendation_family_or_section():
    a = report(findings="Nodule.", impression="Follow-up CT in 3 months is recommended.")
    b = report(findings="Nodule.", impression="Nodule.", recommendation="Clinical follow-up.")
    assert G.all_gates(a, "CT")["recommendation"].triggers == ("recommendation",)
    assert "recommendation_section" in G.all_gates(b, "CT")["recommendation"].triggers


def test_communication_n5_and_family():
    critical = report(findings="Large right pneumothorax.", impression="Large right pneumothorax.")
    negated = report(findings="No pneumothorax.", impression="No pneumothorax.")
    noted = report(findings="Large pneumothorax.", impression="Pneumothorax, discussed with the team.")
    assert G.all_gates(critical, "CHEST")["communication"].triggers == ("N5",)
    assert not G.all_gates(negated, "CHEST")["communication"].fires
    g = G.all_gates(noted, "CHEST")["communication"]
    assert g.triggers == ("communication",)            # N5 is off when a communication phrase is present


def test_empty_text_refused():
    with pytest.raises(ValueError):
        G.all_gates("   ", "CT")


def test_sentence_spans_keep_hard_wrapped_lines_together():
    text = "First sentence goes\non here. Second one.\n\nThird"
    spans = G.sentence_spans(text)
    assert [text[s:e] for s, e in spans] == ["First sentence goes\non here.", "Second one.", "Third"]


def test_header_labels_never_inside_a_passage():
    text = report(findings="Mass.", impression="BI-RADS 0. We will attempt to obtain prior outside mammograms.")
    for gate in G.all_gates(text, "MAMMOGRAM").values():
        for p in gate.passages:
            assert COLON not in p.text or p.text.count(COLON) == text[p.start:p.end].count(COLON)
            assert not p.text.upper().startswith(("FINDINGS", "IMPRESSION"))


def test_preamble_without_headers_is_used():
    text = "Large left pneumothorax. Follow-up imaging is recommended."
    g = G.all_gates(text, "CHEST")
    assert g["communication"].fires and g["recommendation"].fires
    assert all(p.section is None for p in g["recommendation"].passages)
