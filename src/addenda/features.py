"""Feature construction for the radiology addenda thesis (task list F1-F7).

Currently implemented
---------------------
F6  Time block from ``exam_hour`` (late night / early morning / day / evening).
F7  Number of strictly preceding reports of the same patient (optional feature).

Methodological constraints
--------------------------
- Fixed rules only: nothing here is learned from data, so no train-only lookup is needed
  and no information from validation or test can leak in.
- The hour of day is preserved by MIMIC date shifting (data-quality log D3) and is known
  when the report is signed (deployment-valid, handover ground rule 7).
- F7 uses only the order of ``charttime`` within a patient (MIMIC shifts dates per patient,
  so the order inside a patient is preserved) and only reports that exist before the current
  one, so it is known at report time. All reports of a patient are in the same split
  (patient-level split), so the value does not depend on when it is computed.
- Pure functions: no file access, no report text, no outcome, no split assignment.

See:
    docs/data_preparation_handover.md  (section 2b, F6 and F7)
    docs/analysis_specification.md     (section 3, Time)
"""

from __future__ import annotations

import pandas as pd

FEATURES_VERSION = "F6-F7-v1"

# Fixed hour -> block mapping (EDA 3.2). Every hour 0-23 belongs to exactly one block.
TIME_BLOCKS: dict[str, tuple[int, ...]] = {
    "late_night": (23, 0, 1, 2),
    "early_morning": (3, 4, 5, 6),
    "day": tuple(range(7, 16)),        # 07-15
    "evening": tuple(range(16, 23)),   # 16-22
}

TIME_BLOCK_NAMES = tuple(TIME_BLOCKS)

_HOUR_TO_BLOCK = {hour: block for block, hours in TIME_BLOCKS.items() for hour in hours}


def time_block(exam_hour: pd.Series) -> pd.Series:
    """Map the exam hour (0-23) to its time block; missing hours stay missing.

    Raises ValueError for hours outside 0-23 or non-integer values, because that would
    mean the build produced an invalid ``exam_hour``.
    """
    hour = pd.to_numeric(exam_hour, errors="raise")
    present = hour.dropna()
    if ((present < 0) | (present > 23) | (present % 1 != 0)).any():
        raise ValueError("exam_hour must be an integer between 0 and 23.")
    block = hour.astype("Int64").map(_HOUR_TO_BLOCK)
    return pd.Series(block, index=exam_hour.index, dtype="string")


def previous_report_count(subject_id: pd.Series, charttime: pd.Series) -> pd.Series:
    """F7: number of reports of the same patient with a strictly earlier ``charttime``.

    Reports with the same ``charttime`` count as simultaneous (neither precedes the other).
    The first report of a patient is 0. A missing ``charttime`` gives a missing value.

    Caveats (data-quality log G16): the count only covers reports present in the dataset
    (history before the MIMIC period or outside this hospital is unknown, left truncation),
    and it is correlated with age and care setting. Run it on the full eligible dataset;
    it does not use the outcome, the report text or the split.
    """
    time = pd.to_datetime(charttime, errors="raise")
    rank = time.groupby(subject_id).rank(method="min")   # 1 = earliest (ties share the lowest rank)
    return (rank - 1).astype("Int32")


# F7 groups (EDA 3.4b, data-quality log G16). They describe the feature in the summary written by
# scripts/09_time_features.py and in tools/verify_f6_f7.py and, by the decision of 2026-10-19 (analysis
# specification 3.1), they are also how F7 enters the models. Defined here once, so these uses cannot drift apart.
PRIOR_REPORT_BINS = (-1, 0, 3, 10, 25, float("inf"))
PRIOR_REPORT_LABELS = ("0 (first)", "1-3", "4-10", "11-25", ">25")


def prior_report_group(n_prior_reports: pd.Series) -> pd.Series:
    """Group of the number of previous reports: 0 (first), 1-3, 4-10, 11-25, > 25 (ordered categories).

    A missing value stays missing. These fixed groups are the model encoding of F7 (decision of 2026-10-19); the
    raw number stays in the file as ``n_prior_reports``.
    """
    return pd.cut(n_prior_reports, bins=list(PRIOR_REPORT_BINS), labels=list(PRIOR_REPORT_LABELS))
