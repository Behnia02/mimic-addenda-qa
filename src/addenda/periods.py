"""Coarse exam periods from ``approx_exam_year`` — the one definition used by the whole project.

Why this module exists (outline M10, BCR-6)
-------------------------------------------
MIMIC shifts the dates of every patient and only reveals the 3-year window of the patient's anchor
year (``anchor_year_group``: "2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019"). The build
estimates the exam year as the midpoint of that window plus the years from the anchor year
(``approx_exam_year``, build >= v1.1.6). The true anchor year is one of the three years of the
window, so the estimate is at most one year away from the true exam year (data-quality log D4, G11).

Before this module the audit script (``02_audit_and_split.py``) and the EDA notebooks used two
different bin sets. The EDA bins (<= 2009 / 2010-12 / 2013-15 / >= 2016) were chosen for the old
start-year rule (build <= v1.1.5, about one year too early): they are the bins below shifted by
one year, with the two highest bins merged. With the midpoint rule the right bins are the ones
below, which follow the anchor windows, so a report with ``years_from_anchor`` = 0 always falls in
the bin of its own window.

Rules
-----
- The edges are fixed here and nowhere else; nothing is learned from data, so no split-specific
  information can leak in.
- The bins are coarse on purpose: they are for description, drift checks and error analysis by
  period. A finer trend analysis is not supported by an approximation that is +-1 year.
- ``>=2020`` is not a real period: the notes end in 2019. These reports (about 3 % of all reports
  with the midpoint rule) are an approximation artefact of the window (the estimate can be one
  year too late); the label is kept so that they stay visible instead of being dropped.
- For analyses that need an exact, non-approximated period, use ``anchor_year_group`` (patient
  level, no approximation).
- Missing ``approx_exam_year`` stays missing. A value outside 1-3000 raises ``ValueError``,
  because that would mean the build produced an invalid year.

See:
    docs/data_quality/build_change_requests.md  (BCR-6)
    docs/data_quality/data_quality_log.md       (D4, D5, G4, G11, G15)
"""

from __future__ import annotations

import pandas as pd

PERIODS_VERSION = "periods-v1"

# Upper edge (inclusive) of every bin except the last one; the last bin is open to the top.
EXAM_PERIOD_UPPER_EDGES: tuple[int, ...] = (2010, 2013, 2016, 2019)

EXAM_PERIOD_LABELS: tuple[str, ...] = ("<=2010", "2011-2013", "2014-2016", "2017-2019", ">=2020")

_LOWEST_YEAR = 0
_HIGHEST_YEAR = 3000


def exam_period(approx_exam_year: pd.Series) -> pd.Series:
    """Map ``approx_exam_year`` to its coarse exam period (ordered categorical, 5 levels).

    The bins are right-closed: (0, 2010], (2010, 2013], (2013, 2016], (2016, 2019], (2019, 3000].
    The index is kept, missing years stay missing.
    """
    year = approx_exam_year.astype("float")
    present = year.dropna()
    if ((present <= _LOWEST_YEAR) | (present > _HIGHEST_YEAR)).any():
        raise ValueError(f"approx_exam_year must be between {_LOWEST_YEAR + 1} and {_HIGHEST_YEAR}.")
    return pd.cut(
        year,
        bins=[_LOWEST_YEAR, *EXAM_PERIOD_UPPER_EDGES, _HIGHEST_YEAR],
        labels=list(EXAM_PERIOD_LABELS),
    )
