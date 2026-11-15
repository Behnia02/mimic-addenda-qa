"""WP8 round 2 (protocol section 6l-b): trigger-based candidates T1-T4 from the patient's history, report properties
for the data-driven candidates, and the check at the top of the B3 ranking.

Only information known when a report was signed is used: earlier reports of the same patient (times within a patient
are consistent despite the date shifting) and the report's own text. The addendum is never read here.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from addenda.wp8_candidates import MEASUREMENT, mantel_haenszel_rr, sections_of

ROUND2_VERSION = "WP8-round2-v1"
NEGATION = re.compile(r"\b(?:no|not|without|negative\s+for|absent)\b", re.IGNORECASE)
HEDGE = re.compile(
    r"\b(?:may|might|possibl[ey]|probabl[ey]|likely|suggest(?:s|ive|ing)?|suspicious|questionable|equivocal|"
    r"indeterminate|cannot\s+(?:be\s+)?exclude[d]?|not\s+(?:be\s+)?excluded|concern(?:ing)?\s+for)\b", re.IGNORECASE)
SIDE_WORDS = {"left": re.compile(r"\bleft\b", re.I), "right": re.compile(r"\bright\b", re.I),
              "bilateral": re.compile(r"\bbilateral(?:ly)?\b", re.I)}
WORD = re.compile(r"[A-Za-z]{2,}")
SENTENCE_END = re.compile(r"[.!?](?:\s|$)")
DIGIT = re.compile(r"\d")
INDICATION_MIN_WORDS = 3

PROPERTIES = ("findings_words", "impression_words", "indication_words", "technique_words", "comparison_words",
              "findings_sentences", "n_negations", "n_hedges", "n_measurements", "n_side_words", "n_digits",
              "rare_share", "days_since_previous", "reports_previous_7_days")


def words(text: str) -> int:
    return len(WORD.findall(text or ""))


def sentence_count(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return len(SENTENCE_END.findall(stripped + " ")) + int(stripped[-1] not in ".!?")


def property_row(text) -> dict:
    """Report properties of the discovery list that come from the text (pass 3); no text is returned."""
    text = text if isinstance(text, str) else ""
    sec = sections_of(text)
    findings = sec.get("findings", "")
    return {
        "has_indication": int("indication_history" in sec),
        "findings_words": words(findings),
        "impression_words": words(sec.get("impression", "")),
        "indication_words": words(sec.get("indication_history", "")),
        "technique_words": words(sec.get("technique", "")),
        "comparison_words": words(sec.get("comparison", "")),
        "findings_sentences": sentence_count(findings),
        "n_negations": len(NEGATION.findall(text)),
        "n_hedges": len(HEDGE.findall(text)),
        "n_measurements": len(MEASUREMENT.findall(text)),
        "n_side_words": sum(1 for r in SIDE_WORDS.values() if r.search(text)),
        "n_digits": len(DIGIT.findall(text)),
    }


def earlier_exists(subject: pd.Series, group: pd.Series, time: pd.Series) -> np.ndarray:
    """1 if the patient has a report of the same group with a strictly earlier time."""
    t = pd.to_datetime(time)
    first = t.groupby([subject.to_numpy(), group.to_numpy()]).transform("min")
    return (first < t).to_numpy().astype("int8")


def previous_time(subject: pd.Series, group, time: pd.Series) -> pd.Series:
    """Time of the latest strictly earlier report of the same patient (and group, if given); NaT if none."""
    t = pd.to_datetime(time)
    keys = [subject.to_numpy()] if group is None else [subject.to_numpy(), np.asarray(group)]
    frame = pd.DataFrame({"t": t.to_numpy()}, index=t.index)
    for i, k in enumerate(keys):
        frame[f"k{i}"] = k
    cols = [f"k{i}" for i in range(len(keys))]
    order = frame.sort_values(cols + ["t"], kind="mergesort")
    same = (order[cols].shift() == order[cols]).all(axis=1)
    prev = order["t"].shift().where(same)
    block_start = ~(same & (order["t"] == order["t"].shift()))
    block = block_start.cumsum().to_numpy()
    first_prev = prev[block_start.to_numpy()].to_numpy()
    strict = pd.Series(first_prev[block - 1], index=order.index)
    return strict.reindex(t.index)


def reports_in_window(subject: pd.Series, time: pd.Series, days: float) -> np.ndarray:
    """Number of reports of the same patient strictly earlier than this one and at most ``days`` before it."""
    t = pd.to_datetime(time)
    code = pd.factorize(subject.to_numpy())[0].astype(np.float64)
    d = (t - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy() / 86400.0
    key = code * 1e6 + d
    sorted_keys = np.sort(key)
    return (np.searchsorted(sorted_keys, key, "left") - np.searchsorted(sorted_keys, key - days, "left")).astype(np.int32)


def trigger_flags(frame: pd.DataFrame) -> dict:
    """T1-T4 from the cohort frame (needs subject_id, charttime, modality_group, main_exam_name,
    comparison_category, has_indication, indication_words)."""
    no_comparison = frame["comparison_category"].isin(["no_section", "empty_section", "none"]).to_numpy()
    t1 = earlier_exists(frame["subject_id"], frame["modality_group"], frame["charttime"])
    t2 = earlier_exists(frame["subject_id"], frame["main_exam_name"], frame["charttime"])
    prev_same = previous_time(frame["subject_id"], frame["modality_group"], frame["charttime"])
    t = pd.to_datetime(frame["charttime"])
    t4 = ((t - prev_same) <= pd.Timedelta(hours=24)).fillna(False).to_numpy()
    t3 = (frame["has_indication"].to_numpy() == 0) | (frame["indication_words"].to_numpy() < INDICATION_MIN_WORDS)
    return {"T1": (no_comparison & (t1 == 1)).astype("int8"), "T2": (no_comparison & (t2 == 1)).astype("int8"),
            "T3": t3.astype("int8"), "T4": t4.astype("int8")}


def binarise(values: pd.Series) -> tuple[np.ndarray, str]:
    """Above the median (missing = 0); for a median of 0, at least one. Returns the flag and its rule as text."""
    v = pd.to_numeric(values, errors="coerce")
    median = float(v.median())
    if median == 0:
        return (v > 0).fillna(False).to_numpy().astype("int8"), "at least one"
    return (v > median).fillna(False).to_numpy().astype("int8"), f"above the median ({median:g})"


def top_zone(deciles: np.ndarray) -> np.ndarray:
    return deciles >= 8


def zone_mh(y: np.ndarray, x: np.ndarray, deciles: np.ndarray, mask: np.ndarray) -> tuple:
    """Mantel-Haenszel rate ratio across deciles 9 and 10 (0-based 8 and 9) of the B3 score, within ``mask``."""
    m = mask & top_zone(deciles)
    return mantel_haenszel_rr(y[m], x[m], deciles[m])
