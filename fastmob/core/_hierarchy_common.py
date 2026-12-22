"""Helpers shared by the Staypoints, Triplegs, Trips and Tours levels of the hierarchy.

These levels describe intervals, with two datetime columns (``started_at``/``finished_at``) rather than the single
``datetime_col`` of `TrajDataFrame`, so they detect their columns here instead of with
`fastmob.utils._common._detect_trajectory_columns`.

The Trips and Tours kernels scan rows grouped by user and ordered in time. Users are passed to them as ``uint32``
codes (`_with_uid_codes`), and their times as microseconds (`_with_interval_datetimes` turns the output back).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import narwhals as nw

from fastmob.constants import NULL_I64, UID_CANDIDATES
from fastmob.utils._common import _factorize_arrow_values, _pick_existing_column, _uint32_series

STARTED_AT_CANDIDATES: list[str] = ["started_at", "datetime", "start_time"]
FINISHED_AT_CANDIDATES: list[str] = ["finished_at", "leaving_datetime", "end_time"]

_UID_CODE_COL = "__fastmob_uid_codes__"


def _detect_interval_columns(
    columns: Iterable[str],
    uid_col: str | None = None,
    started_at_col: str | None = None,
    finished_at_col: str | None = None,
) -> tuple[str | None, str, str]:
    """Resolve ``(uid_col, started_at_col, finished_at_col)`` from ``columns``.

    Accepts explicit overrides for any column; auto-detects the rest. Raises ValueError when no start or end column
    is found; a missing user column is None.
    """
    if uid_col is None:
        uid_col = _pick_existing_column(columns, UID_CANDIDATES)
    if started_at_col is None:
        started_at_col = _pick_existing_column(columns, STARTED_AT_CANDIDATES)
    if finished_at_col is None:
        finished_at_col = _pick_existing_column(columns, FINISHED_AT_CANDIDATES)

    if started_at_col is None:
        raise ValueError(f"Could not find a 'started_at' column; checked {STARTED_AT_CANDIDATES}")
    if finished_at_col is None:
        raise ValueError(f"Could not find a 'finished_at' column; checked {FINISHED_AT_CANDIDATES}")

    return uid_col, started_at_col, finished_at_col


def _with_uid_codes(df: nw.DataFrame, uid_col: str | None) -> nw.DataFrame:
    """Add the ``_UID_CODE_COL`` column: one ``uint32`` code per user, or 0 everywhere when there is no user column."""
    if not uid_col:
        return df.with_columns(nw.lit(0, dtype=nw.UInt32).alias(_UID_CODE_COL))
    codes, _ = _factorize_arrow_values(df.get_column(uid_col), sort=False, labels=False)
    return df.with_columns(_uint32_series(df, codes, _UID_CODE_COL))


def _uid_labels_by_code(df: nw.DataFrame, uid_col: str) -> dict[int, Any]:
    """Map each code of `_with_uid_codes` back to its user ID."""
    return dict(zip(df.get_column(_UID_CODE_COL).to_list(), df.get_column(uid_col).to_list()))


def _with_interval_datetimes(df: nw.DataFrame) -> nw.DataFrame:
    """Replace a kernel's ``__started_at_us__``/``__finished_at_us__`` by ``started_at``/``finished_at`` datetimes."""
    return df.with_columns(
        nw.col("__started_at_us__").cast(nw.Datetime("us")).alias("started_at"),
        nw.col("__finished_at_us__").cast(nw.Datetime("us")).alias("finished_at"),
    ).drop("__started_at_us__", "__finished_at_us__")


def _id_or_sentinel(df: nw.DataFrame, column: str) -> nw.Expr:
    """``column`` as ``Int64`` with ``NULL_I64`` where the id is missing, whatever holds the gaps.

    Ids are widened to ``Int64`` before filling, since a narrower or unsigned type cannot hold the sentinel. Float
    ids of pandas are filled first: pandas keeps missing integers as NaN, which cannot be cast.

    >>> import narwhals as nw, pyarrow as pa
    >>> df = nw.from_native(pa.table({"id": pa.array([1, None], type=pa.uint32())}), eager_only=True)
    >>> df.select(_id_or_sentinel(df, "id")).get_column("id").to_list()
    [1, -9223372036854775808]
    """
    ids = nw.col(column)
    if df.implementation.is_pandas_like() and df.schema[column].is_float():
        return ids.fill_null(NULL_I64).cast(nw.Int64)
    return ids.cast(nw.Int64).fill_null(NULL_I64)
