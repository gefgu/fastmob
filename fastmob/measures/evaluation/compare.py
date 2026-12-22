"""Generic grouped-comparison engine backing ``BaseDataFrame.compare_to()``.

Replaces the earlier per-grouping-semantic wrapper functions
(``column_distribution_wasserstein_distance``, ``visits_per_user_wasserstein_distance``,
``dwell_time_wasserstein_distance``, ...): grouping is just "an existing column",
and the metric is a pluggable callable. Fine for a handful of groups
(``day_period``, ``purpose``, weekday); not intended for high-cardinality grouping
(e.g. ``group_col="uid"`` with thousands of users) -- pre-aggregate first in that
case, then compare the aggregate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import narwhals as nw

from fastmob.utils._common import _detect_required_column, _finite_arrow_array

from .metrics import wasserstein_distance


@dataclass(frozen=True)
class ComparisonResult:
    """Result of `compare_to`: an overall value and, if grouped, a per-group breakdown."""

    overall: float
    groups: list[tuple[Any, float]] | None = None


def compare_to(
    df1: Any,
    df2: Any,
    value_col: str,
    *,
    group_col: str | None = None,
    metric: Callable[[Any, Any], float] | None = None,
) -> ComparisonResult:
    """Compare ``value_col`` between two dataframes, optionally grouped by ``group_col``.

    1. Without ``group_col``, compares the finite values of the two columns.
    2. With it, compares them once per label present in both dataframes (sorted for determinism).
    3. ``overall`` is then the mean across groups, or ``nan`` if no group has values on both sides.

    Parameters
    ----------
    df1 : dataframe
        First dataframe; any Narwhals-compatible eager backend.
    df2 : dataframe
        Second dataframe.
    value_col : str
        Column whose values are compared, present in both.
    group_col : str or None, optional
        Column that defines the groups, present in both.
    metric : callable, optional
        ``(array, array) -> float``, e.g. `jensen_shannon_divergence`. Default `wasserstein_distance`.

    Returns
    -------
    ComparisonResult
        The overall value and, when grouped, one ``(label, value)`` pair per group.

    Raises
    ------
    ValueError
        If a column is missing from either dataframe.

    Examples
    --------
    >>> import pandas as pd
    >>> left = pd.DataFrame({"minutes": [1.0, 2.0]})
    >>> right = pd.DataFrame({"minutes": [2.0, 3.0]})
    >>> compare_to(left, right, "minutes").overall
    1.0
    """
    metric = metric or wasserstein_distance
    n1 = nw.from_native(df1, eager_only=True)
    n2 = nw.from_native(df2, eager_only=True)
    for frame in (n1, n2):
        _detect_required_column(frame, value_col, [])

    if group_col is None:
        v1 = _finite_arrow_array(n1.get_column(value_col))
        v2 = _finite_arrow_array(n2.get_column(value_col))
        return ComparisonResult(overall=float(metric(v1, v2)))

    for frame in (n1, n2):
        _detect_required_column(frame, group_col, [])
    labels1 = set(n1.get_column(group_col).unique().to_list())
    labels2 = set(n2.get_column(group_col).unique().to_list())
    labels = sorted((labels1 & labels2) - {None}, key=str)

    groups: list[tuple[Any, float]] = []
    for label in labels:
        v1 = _finite_arrow_array(n1.filter(nw.col(group_col) == label).get_column(value_col))
        v2 = _finite_arrow_array(n2.filter(nw.col(group_col) == label).get_column(value_col))
        if len(v1) and len(v2):
            groups.append((label, float(metric(v1, v2))))

    if not groups:
        return ComparisonResult(overall=float("nan"), groups=None)
    overall = sum(value for _, value in groups) / len(groups)
    return ComparisonResult(overall=overall, groups=groups)
