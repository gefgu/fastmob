"""Grouped comparison of one column between two dataframes, behind ``BaseDataFrame.compare_to()``.

A group is simply an existing column and the metric is a pluggable function. Each group filters both frames once, so
this suits a handful of groups (day period, purpose, weekday), not thousands (such as ``group_col="uid"``):
aggregate first in that case, then compare the aggregates.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa

from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _detect_required_column,
    _finite_arrow_array,
    _from_native,
    _is_nested,
    _nested_keys,
)

from .metrics import wasserstein_distance

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


@dataclass(frozen=True)
class ComparisonResult:
    """Result of `compare_to`.

    Parameters
    ----------
    overall : float
        The metric over all values or, when grouped, its mean over the groups.
    groups : list of (label, float) or None
        The metric of each group, or None when not grouped or no group could be compared.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.evaluation import compare_to
    >>> observed = pd.DataFrame({"group": ["a", "a", "b"], "value": [1.0, 2.0, 5.0]})
    >>> generated = pd.DataFrame({"group": ["a", "a", "b"], "value": [2.0, 3.0, 5.0]})
    >>> compare_to(observed, generated, "value", group_col="group")
    ComparisonResult(overall=0.5, groups=[('a', 1.0), ('b', 0.0)])
    """

    overall: float
    groups: list[tuple[Hashable, float]] | None = None


def _text_groups(df: nw.DataFrame, column: str, originals: dict[str, Hashable]) -> nw.DataFrame:
    """Replace a struct or list ``column`` by the text of its values, adding each text's value to ``originals``.

    >>> import narwhals as nw, pyarrow as pa
    >>> originals = {}
    >>> df = nw.from_native(pa.table({"uid": [["a"]]}), eager_only=True)
    >>> _text_groups(df, "uid", originals).get_column("uid").to_list(), originals
    (["('a',)"], {"('a',)": ['a']})
    """
    values = _as_arrow(df.get_column(column))
    texts = _nested_keys(values)
    originals.update(zip(texts.to_pylist(), values.to_pylist()))
    return df.with_columns(_arrow_series(df, column, texts))


def compare_to(
    df1: IntoDataFrame,
    df2: IntoDataFrame,
    value_col: str,
    *,
    group_col: str | None = None,
    metric: Callable[[pa.Array | pa.ChunkedArray, pa.Array | pa.ChunkedArray], float] | None = None,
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
    n1 = _from_native(df1)
    n2 = _from_native(df2)
    for frame in (n1, n2):
        _detect_required_column(frame, value_col, [])

    if group_col is None:
        v1 = _finite_arrow_array(n1.get_column(value_col))
        v2 = _finite_arrow_array(n2.get_column(value_col))
        return ComparisonResult(overall=float(metric(v1, v2)))

    for frame in (n1, n2):
        _detect_required_column(frame, group_col, [])
    # Structs and lists cannot be collected into a set or compared with a column: group by their text.
    originals: dict[str, Hashable] = {}
    dtype = n1.schema[group_col]
    # A map has no Narwhals type of its own on PyArrow.
    if isinstance(dtype, (nw.Struct, nw.List, nw.Array)) or (
        dtype == nw.Unknown and _is_nested(_as_arrow(n1.get_column(group_col)).type)
    ):
        n1, n2 = (_text_groups(frame, group_col, originals) for frame in (n1, n2))
    labels1 = set(n1.get_column(group_col).unique().to_list())
    labels2 = set(n2.get_column(group_col).unique().to_list())
    labels = sorted((labels1 & labels2) - {None}, key=str)

    groups: list[tuple[Hashable, float]] = []
    for label in labels:
        v1 = _finite_arrow_array(n1.filter(nw.col(group_col) == label).get_column(value_col))
        v2 = _finite_arrow_array(n2.filter(nw.col(group_col) == label).get_column(value_col))
        if len(v1) and len(v2):
            groups.append((originals.get(label, label), float(metric(v1, v2))))

    if not groups:
        return ComparisonResult(overall=float("nan"), groups=None)
    overall = sum(value for _, value in groups) / len(groups)
    return ComparisonResult(overall=overall, groups=groups)
