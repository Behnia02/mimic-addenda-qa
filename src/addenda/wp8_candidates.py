"""WP8 candidate inputs N1-N7 (protocol section 6l): pure functions on the original report at signing.

Only what was in the report when it was signed is used; the addendum text is never read here. Decile thresholds,
the vocabulary and the section norms are computed by the caller on training reports without labels.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from addenda.addendum_types import COMMUNICATION
from addenda.sections import CANONICAL_SECTIONS, extract_sections

CANDIDATES_VERSION = "WP8-candidates-v1"
SECTIONS = tuple(CANONICAL_SECTIONS)
SECTION_BIT = {name: 1 << i for i, name in enumerate(SECTIONS)}

TOKEN = re.compile(r"[a-z]{2,}")
REPEATED_WORD = re.compile(r"\b([a-z]{2,})\s+\1\b", re.IGNORECASE)
MEASUREMENT = re.compile(r"(\d+(?:\.\d+)?(?:\s*(?:x|by)\s*\d+(?:\.\d+)?)*)\s*(mm|cm)\b", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
LEFT = re.compile(r"\bleft\b", re.IGNORECASE)
RIGHT = re.compile(r"\bright\b", re.IGNORECASE)
CRITICAL = re.compile(
    r"\b(?:pneumothora(?:x|ces)|pneumoperitoneum|free\s+(?:intraperitoneal\s+)?air|"
    r"(?:intracranial|subdural|epidural|extradural|subarachnoid|intraparenchymal)\s+(?:hemorrhage|haemorrhage|hematoma|bleed)|"
    r"aortic\s+dissection|pulmonary\s+(?:embolism|embolus|emboli)|"
    r"(?:malpositioned|misplaced)\s+(?:\w+\s+){0,2}?(?:tube|line|catheter)|(?:tube|line|catheter)\s+(?:is\s+)?(?:malpositioned|misplaced)|"
    r"esophageal\s+intubation|(?:right|left)\s+(?:main\s*stem|mainstem)\s+(?:bronchus|intubation)|volvulus|"
    r"(?:testicular|ovarian)\s+torsion|ectopic\s+pregnancy|acute\s+(?:\w+\s+){0,2}?infarct(?:ion)?|cord\s+compression)\b",
    re.IGNORECASE)
NEGATION = re.compile(r"\b(?:no|not|without|negative\s+for|resolved|ruled\s+out|rule\s+out|free\s+of)\b", re.IGNORECASE)
NEGATION_WINDOW_WORDS = 5


def sections_of(text) -> dict:
    return extract_sections(text) if isinstance(text, str) and text.strip() else {}


def section_mask(sections: dict) -> int:
    mask = 0
    for name in sections:
        mask |= SECTION_BIT.get(name, 0)
    return mask


def measurements_mm(text: str) -> set:
    """Every number of a measurement with mm or cm, converted to mm and rounded to 0.1 mm."""
    out = set()
    for numbers, unit in MEASUREMENT.findall(text or ""):
        factor = 10.0 if unit.lower() == "cm" else 1.0
        for n in NUMBER.findall(numbers):
            out.add(round(float(n) * factor, 1))
    return out


def measurement_conflict(impression: str, findings: str) -> int:
    if not impression or not findings:
        return 0
    return int(bool(measurements_mm(impression) - measurements_mm(findings)))


def side_conflict(impression: str, findings: str) -> int:
    if not impression or not findings:
        return 0
    for side in (LEFT, RIGHT):
        if side.search(impression) and not side.search(findings):
            return 1
    return 0


def critical_unreported(text: str, sections: dict) -> int:
    """N5: a critical-finding term that is not negated, and no communication phrase or notification section."""
    if not isinstance(text, str) or "notification" in sections or COMMUNICATION.search(text):
        return 0
    for match in CRITICAL.finditer(text):
        before = text[max(0, match.start() - 80):match.start()]
        window = " ".join(re.findall(r"\S+", before)[-NEGATION_WINDOW_WORDS:])
        if not NEGATION.search(window):
            return 1
    return 0


def tokens(text) -> list:
    return TOKEN.findall(text.lower()) if isinstance(text, str) else []


def report_row(text) -> dict:
    """Everything of one report that the candidates need, without the text (pass 1)."""
    text = text if isinstance(text, str) else ""
    sec = sections_of(text)
    impression, findings = sec.get("impression", ""), sec.get("findings", "")
    return {
        "section_mask": section_mask(sec),
        "has_findings": int(bool(findings.strip())),
        "has_impression": int(bool(impression.strip())),
        "impression_findings_ratio": (len(impression) / len(findings)) if findings.strip() and impression.strip() else np.nan,
        "n2_measurement_conflict": measurement_conflict(impression, findings),
        "n3_side_conflict": side_conflict(impression, findings),
        "n4_repeated_word": int(bool(REPEATED_WORD.search(text))),
        "n5_critical_unreported": critical_unreported(text, sec),
        "n_tokens": len(tokens(text)),
    }


def rare_token_count(text, vocabulary: Counter, min_count: int = 5) -> int:
    return sum(1 for t in tokens(text) if vocabulary.get(t, 0) < min_count)


def n1_flag(frame: pd.DataFrame, ratio_threshold: float) -> np.ndarray:
    missing_impression = (frame["has_findings"] == 1) & (frame["has_impression"] == 0)
    low_ratio = frame["impression_findings_ratio"].le(ratio_threshold).fillna(False)
    return (missing_impression | low_ratio).to_numpy().astype("int8")


def n4_flag(frame: pd.DataFrame, rare_share_threshold: float) -> np.ndarray:
    share = frame["n_rare_tokens"] / frame["n_tokens"].where(frame["n_tokens"] > 0)
    return ((share > rare_share_threshold).fillna(False) | (frame["n4_repeated_word"] == 1)).to_numpy().astype("int8")


def expected_sections(exam: pd.Series, mask: pd.Series, min_reports: int = 500, min_share: float = 0.90) -> dict:
    """Sections present in at least ``min_share`` of the reports of each exam with at least ``min_reports`` reports."""
    out = {}
    frame = pd.DataFrame({"exam": exam.to_numpy(), "mask": mask.to_numpy()})
    for name, g in frame.groupby("exam", sort=False):
        if len(g) < min_reports:
            continue
        bits = 0
        for section, bit in SECTION_BIT.items():
            if ((g["mask"].to_numpy() & bit) > 0).mean() >= min_share:
                bits |= bit
        if bits:
            out[name] = bits
    return out


def n7_flag(exam: pd.Series, mask: pd.Series, norms: dict) -> np.ndarray:
    expected = exam.map(norms).fillna(0).astype("int64").to_numpy()
    return ((expected & ~mask.to_numpy().astype("int64")) > 0).astype("int8")


def n6_flag(subject: pd.Series, time: pd.Series, positive: pd.Series, gap_days: int = 30) -> np.ndarray:
    """Earlier report of the same patient with an addendum, at least ``gap_days`` before this report."""
    t = pd.to_datetime(time)
    first_positive = t.where(positive.to_numpy() == 1).groupby(subject.to_numpy()).transform("min")
    return (first_positive <= t - pd.Timedelta(days=gap_days)).fillna(False).to_numpy().astype("int8")


def rate_ratio(a: float, n1: float, c: float, n0: float) -> tuple:
    """Rate ratio of cases a / n1 (with) against c / n0 (without), 95 % interval on the log scale."""
    if min(a, c) <= 0 or min(n1, n0) <= 0:
        return (math.nan, math.nan, math.nan)
    rr = (a / n1) / (c / n0)
    se = math.sqrt(max(1 / a - 1 / n1 + 1 / c - 1 / n0, 0.0))
    return (rr, rr * math.exp(-1.959964 * se), rr * math.exp(1.959964 * se))


def mantel_haenszel_rr(y: np.ndarray, x: np.ndarray, strata: np.ndarray) -> tuple:
    """Mantel-Haenszel rate ratio of ``y`` for ``x`` = 1 vs 0 across ``strata``; Greenland-Robins 95 % interval."""
    num = den = var_num = 0.0
    for s in np.unique(strata):
        m = strata == s
        xs, ys = x[m], y[m]
        n1, n0 = float((xs == 1).sum()), float((xs == 0).sum())
        n = n1 + n0
        if n1 == 0 or n0 == 0:
            continue
        a, c = float(ys[xs == 1].sum()), float(ys[xs == 0].sum())
        num += a * n0 / n
        den += c * n1 / n
        var_num += (n1 * n0 * (a + c) - a * c * n) / (n * n)
    if num <= 0 or den <= 0:
        return (math.nan, math.nan, math.nan)
    rr = num / den
    se = math.sqrt(max(var_num / (num * den), 0.0))
    return (rr, rr * math.exp(-1.959964 * se), rr * math.exp(1.959964 * se))
