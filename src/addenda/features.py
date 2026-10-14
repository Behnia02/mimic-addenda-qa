"""Feature construction for the radiology addenda thesis (task list F1-F7).

Currently implemented
---------------------
F6  Time block from ``exam_hour`` (late night / early morning / day / evening).

Methodological constraints
--------------------------
- Fixed rules only: nothing here is learned from data, so no train-only lookup is needed
  and no information from validation or test can leak in.
- The hour of day is preserved by MIMIC date shifting (data-quality log D3) and is known
  when the report is signed (deployment-valid, handover ground rule 7).
- Pure functions: no file access, no report text, no outcome, no split assignment.

See:
    docs/data_preparation_handover.md  (section 2b, F6)
    docs/analysis_specification.md     (section 3, Time)
"""

from __future__ import annotations

import pandas as pd

FEATURES_VERSION = "F6-v1"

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