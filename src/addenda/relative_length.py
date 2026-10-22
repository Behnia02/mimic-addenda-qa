"""F1: relative report length, with a lookup that is fitted on the training split only.

Definition (handover section 2b, F1; EDA 6.2 and 9.1)
-----------------------------------------------------
    relative length = log(1 + words of text_clean) - median of the same quantity among TRAIN reports
                      with the same main exam and the same number-of-exam-lines group

Length depends strongly on the exam (a CT of the abdomen is long, a chest film is short), so the raw
length mostly measures the exam. The relative length asks whether a report is long or short *for its exam*.

Fallback (fixed, written down here)
-----------------------------------
1. median of the main exam x exam-lines stratum, if the stratum has at least ``MIN_STRATUM_REPORTS``
   train reports (50, the threshold the EDA used in 6.2 for "exam group < 50 reports");
2. else the median of the modality group (same minimum);
3. else the overall median.

Because only strata with at least 50 reports are stored, every stored median is an aggregate of at least 50
reports and the lookup can be shown without revealing single reports (small-cell rule).

Fit and apply
-------------
``fit_lookup`` must be called with train reports only (the caller selects them; the 14 addendum-only
reports are excluded, as in the EDA). ``apply_lookup`` is then applied unchanged to every split. The
lookup holds no text, no outcome and no identifier.

See:
    docs/data_preparation_handover.md  (section 2b, F1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RELATIVE_LENGTH_VERSION = "F1-v1"

MIN_STRATUM_REPORTS = 50

LINES_GROUPS: tuple[str, ...] = ("0", "1", "2", ">=3")

SOURCES: tuple[str, ...] = ("exam_lines", "modality", "overall")

# Groups of EDA 9.1 (right-closed intervals on the relative length).
RELATIVE_LENGTH_BINS = (-np.inf, -0.5, -0.15, 0.15, 0.5, np.inf)
RELATIVE_LENGTH_LABELS: tuple[str, ...] = ("much_shorter", "shorter", "typical", "longer", "much_longer")


def lines_group(n_regular_exam_lines: pd.Series) -> pd.Series:
    """Number of regular exam lines as the group used in the EDA: 0 / 1 / 2 / >=3 (strings)."""
    lines = pd.to_numeric(n_regular_exam_lines, errors="raise")
    if lines.isna().any() or (lines < 0).any() or (lines % 1 != 0).any():
        raise ValueError("n_regular_exam_lines must be a non-negative integer without missing values.")
    values = lines.to_numpy(dtype="int64")
    group = np.where(values >= 3, ">=3", values.astype(str))
    return pd.Series(group, index=n_regular_exam_lines.index, dtype="object")


def log_words(n_words: pd.Series) -> pd.Series:
    """log(1 + words) as float64; words must be non-negative integers without missing values."""
    words = pd.to_numeric(n_words, errors="raise")
    if words.isna().any() or (words < 0).any():
        raise ValueError("word counts must be non-negative and not missing.")
    return pd.Series(np.log1p(words.to_numpy(dtype="float64")), index=n_words.index)


def _prepare(main_exam_name: pd.Series, modality_group: pd.Series, n_regular_exam_lines: pd.Series) -> pd.DataFrame:
    if main_exam_name.isna().any() or modality_group.isna().any():
        raise ValueError("main_exam_name and modality_group must not have missing values.")
    return pd.DataFrame(
        {
            "exam": main_exam_name.astype(str).to_numpy(),
            "lines": lines_group(n_regular_exam_lines).to_numpy(),
            "modality": modality_group.astype(str).to_numpy(),
        },
        index=main_exam_name.index,
    )


def fit_lookup(
    main_exam_name: pd.Series,
    modality_group: pd.Series,
    n_regular_exam_lines: pd.Series,
    n_words: pd.Series,
    min_reports: int = MIN_STRATUM_REPORTS,
) -> dict:
    """Medians of log(1 + words) for the strata of the fit reports (train only; the caller selects them).

    Returns a JSON-serialisable lookup. Only strata with at least ``min_reports`` reports are stored.
    """
    if min_reports < 10:
        raise ValueError("min_reports must be at least 10 (small-cell rule).")
    if len(n_words) == 0:
        raise ValueError("No reports to fit the lookup on.")
    frame = _prepare(main_exam_name, modality_group, n_regular_exam_lines)
    frame["y"] = log_words(n_words).to_numpy()

    by_stratum = frame.groupby(["exam", "lines"], sort=True)["y"].agg(["size", "median"])
    by_stratum = by_stratum[by_stratum["size"] >= min_reports]
    exam_lines: dict[str, dict[str, float]] = {}
    for (exam, lines), row in by_stratum.iterrows():
        exam_lines.setdefault(str(exam), {})[str(lines)] = float(row["median"])

    by_modality = frame.groupby("modality", sort=True)["y"].agg(["size", "median"])
    by_modality = by_modality[by_modality["size"] >= min_reports]

    return {
        "version": RELATIVE_LENGTH_VERSION,
        "min_reports": int(min_reports),
        "n_fit_reports": int(len(frame)),
        "n_strata_stored": int(len(by_stratum)),
        "exam_lines": exam_lines,
        "modality": {str(k): float(v) for k, v in by_modality["median"].items()},
        "overall": float(frame["y"].median()),
    }


def apply_lookup(
    lookup: dict,
    main_exam_name: pd.Series,
    modality_group: pd.Series,
    n_regular_exam_lines: pd.Series,
    n_words: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Relative length and the fallback level used for each report.

    Returns ``(relative_length, source)`` with the index of the inputs; ``source`` is one of
    ``exam_lines`` / ``modality`` / ``overall``.
    """
    if lookup.get("version") != RELATIVE_LENGTH_VERSION:
        raise ValueError("Lookup was written by a different version of the relative-length rule.")
    frame = _prepare(main_exam_name, modality_group, n_regular_exam_lines)
    y = log_words(n_words).to_numpy()

    stratum_median = pd.Series(
        {(exam, lines): value for exam, groups in lookup["exam_lines"].items() for lines, value in groups.items()},
        dtype="float64",
    )
    if len(stratum_median):
        stratum_median.index = pd.MultiIndex.from_tuples(stratum_median.index, names=["exam", "lines"])
        level_exam = stratum_median.reindex(pd.MultiIndex.from_frame(frame[["exam", "lines"]])).to_numpy()
    else:
        level_exam = np.full(len(frame), np.nan)
    level_modality = frame["modality"].map(lookup["modality"]).to_numpy(dtype="float64", na_value=np.nan)

    reference = np.where(np.isnan(level_exam), level_modality, level_exam)
    source = np.where(~np.isnan(level_exam), "exam_lines", np.where(~np.isnan(level_modality), "modality", "overall"))
    reference = np.where(np.isnan(reference), lookup["overall"], reference)
    return (
        pd.Series(y - reference, index=main_exam_name.index, dtype="float64"),
        pd.Series(source, index=main_exam_name.index, dtype="object"),
    )


def relative_length_group(relative_length: pd.Series) -> pd.Series:
    """Groups of EDA 9.1: much shorter / shorter / typical / longer / much longer (right-closed bins)."""
    return pd.cut(relative_length, bins=list(RELATIVE_LENGTH_BINS), labels=list(RELATIVE_LENGTH_LABELS))
