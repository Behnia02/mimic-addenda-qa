"""WP8 candidate inputs (protocol 6l) on invented reports; rate ratios and the Mantel-Haenszel estimator."""

import numpy as np
import pandas as pd

from addenda import wp8_candidates as W

def header(name):
    return name.upper() + chr(58)


REPORT = "\n".join([
    header("examination") + " CT ABDOMEN",
    header("indication") + " pain",
    header("findings"),
    "There is a 12 mm nodule in the right lobe of the liver. The the spleen is normal.",
    header("impression"),
    "Left renal cyst measuring 2.5 cm.",
    "",
])


def test_report_row_finds_sections_conflicts_and_artefacts():
    row = W.report_row(REPORT)
    assert row["has_findings"] == row["has_impression"] == 1
    assert row["n2_measurement_conflict"] == 1
    assert row["n3_side_conflict"] == 1
    assert row["n4_repeated_word"] == 1
    assert row["section_mask"] & W.SECTION_BIT["findings"]
    assert W.report_row(None)["n_tokens"] == 0


def test_measurements_are_compared_in_mm():
    assert W.measurement_conflict("Nodule 1.2 cm.", "Nodule measuring 12 mm.") == 0
    assert W.measurement_conflict("Mass 3 x 4 cm.", "Mass 30 by 40 mm.") == 0
    assert W.measurement_conflict("Mass 3 x 5 cm.", "Mass 30 x 40 mm.") == 1


def test_critical_terms_respect_negation_and_communication():
    assert W.critical_unreported("Large left pneumothorax.", {}) == 1
    assert W.critical_unreported("No pneumothorax is seen.", {}) == 0
    assert W.critical_unreported("Large pneumothorax. Discussed with Dr. by phone.", {}) == 0
    assert W.critical_unreported("Large pneumothorax.", {"notification": ""}) == 0


def test_flags_from_frames():
    rows = pd.DataFrame({"has_findings": [1, 1, 1, 0], "has_impression": [0, 1, 1, 0],
                         "impression_findings_ratio": [np.nan, 0.05, 0.8, np.nan],
                         "n_rare_tokens": [0, 5, 0, 0], "n_tokens": [10, 10, 10, 0], "n4_repeated_word": [0, 0, 1, 0]})
    assert W.n1_flag(rows, 0.1).tolist() == [1, 1, 0, 0]
    assert W.n4_flag(rows, 0.4).tolist() == [0, 1, 1, 0]


def test_expected_sections_and_n7():
    exam = pd.Series(["CT"] * 600 + ["XR"] * 600)
    full = W.SECTION_BIT["findings"] | W.SECTION_BIT["impression"]
    mask = pd.Series([full] * 590 + [W.SECTION_BIT["findings"]] * 10 + [W.SECTION_BIT["impression"]] * 600)
    norms = W.expected_sections(exam, mask)
    assert norms["CT"] == full and norms["XR"] == W.SECTION_BIT["impression"]
    assert W.n7_flag(exam, mask, norms).sum() == 10


def test_n6_uses_only_addenda_at_least_30_days_earlier():
    subject = pd.Series(["a", "a", "a", "b"])
    t = pd.Series(pd.to_datetime(["2150-01-01", "2150-01-20", "2150-03-01", "2150-03-01"]))
    positive = pd.Series([1, 0, 0, 1])
    assert W.n6_flag(subject, t, positive).tolist() == [0, 0, 1, 0]


def test_rate_ratios():
    rr = W.rate_ratio(20, 100, 10, 100)
    assert np.isclose(rr[0], 2.0) and rr[1] < 2.0 < rr[2]
    rng = np.random.default_rng(1)
    strata = rng.integers(0, 10, 20000)
    x = rng.integers(0, 2, 20000)
    y = (rng.random(20000) < 0.01 * (1 + strata) * (1 + x)).astype(int)
    mh = W.mantel_haenszel_rr(y, x, strata)
    assert 1.7 < mh[0] < 2.3 and mh[1] > 1
