"""Helpers for aggregate results that may be shared: no cell below 10, shown or derivable (outline M1).

Why this module exists
----------------------
The text-feature script and the validation tools publish counts. A count between 1 and 9 must not be
shown, and it must not be possible to calculate it from numbers that are shown (a total minus its larger
parts, for example). The build script has its own copy of ``pool_small_cells`` (BCR-10); the tests check
that both give the same result, so the rule cannot drift.

Rules
-----
- ``suppress``: a count between 1 and 9 is replaced by the string "<10". Zero stays zero.
- ``flag_count``: for a yes / no feature whose total is public, both the yes-count and the no-count
  must be 0 or at least 10; otherwise the yes-count is hidden (the no-count would reveal it).
- ``pool_small_cells``: for a breakdown whose total is public, cells below 10 are pooled together with the
  two smallest other cells, so that the pooled sum contains at least two unknown values of 10 or more.
- ``wilson_interval``: 95 % confidence interval of a proportion; the caller decides whether the counts
  behind it may be shown.

No function here sees report text, identifiers or outcomes.
"""

from __future__ import annotations

import math

MIN_CELL = 10
SUPPRESSED = f"<{MIN_CELL}"
POOLED_LABEL = "pooled_small_cells"


def is_small(count: int) -> bool:
    """True for a count between 1 and 9."""
    return 0 < int(count) < MIN_CELL


def suppress(count: int) -> int | str:
    """The count, or "<10" if it is between 1 and 9."""
    return SUPPRESSED if is_small(count) else int(count)


def flag_count(ones: int, total: int) -> int | str:
    """Yes-count of a yes / no feature, hidden if either side (yes or no) is between 1 and 9."""
    ones, total = int(ones), int(total)
    if ones < 0 or ones > total:
        raise ValueError("ones must be between 0 and total.")
    return SUPPRESSED if is_small(ones) or is_small(total - ones) else ones


def pool_small_cells(counts: dict) -> tuple[dict, list]:
    """Counts of a breakdown with a public total, without small or derivable cells.

    Cells below ``MIN_CELL`` are pooled into one category together with the two smallest remaining cells.
    Returns ``(published, pooled_names)``; shown counts are integers, a pooled sum below 10 is "<10".
    Categories with a count of zero are left out (list them separately if they matter).
    """
    values = {str(k): int(v) for k, v in counts.items() if int(v) > 0}
    small = [k for k, v in values.items() if v < MIN_CELL]
    if not small:
        return dict(sorted(values.items())), []
    rest = sorted((k for k in values if k not in small), key=lambda k: values[k])
    pooled = small + rest[:2]
    published: dict = {k: v for k, v in values.items() if k not in pooled}
    pooled_sum = sum(values[k] for k in pooled)
    published[POOLED_LABEL] = pooled_sum if pooled_sum >= MIN_CELL else SUPPRESSED
    return dict(sorted(published.items())), sorted(pooled)


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a proportion (lower, upper); (nan, nan) if n is 0."""
    if n <= 0:
        return (math.nan, math.nan)
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n.")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))
