"""Position of each user at given timestamps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

from fastmob._core import interpolate_at_indexed, interpolate_at_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _take_uid_values,
    _timestamp_arrow,
    _timestamps_ms_to_datetime_ns,
    _to_native,
    _warn_user,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    from narwhals.typing import IntoDataFrame

    from fastmob.utils._common import ColumnLike

_INTERPOLATE_AT_METHODS = ("linear", "nearest")


def _query_timestamps_s(at: str | datetime | np.datetime64 | Iterable[str | datetime | np.datetime64]) -> np.ndarray:
    """Normalize a scalar or sequence of timestamp-likes into a float64 seconds-since-epoch array.

    Accepts anything NumPy's ``datetime64`` constructor understands (Python
    ``datetime``, ``numpy.datetime64``, ISO-8601 strings, pandas
    ``Timestamp`` objects, ...) without importing pandas/polars directly
    (forbidden under `fastmob/`, see AGENTS.md).
    """
    values = [at] if isinstance(at, (str, bytes)) or not hasattr(at, "__iter__") else at
    if not hasattr(values, "dtype"):
        # `pandas.NaT` is a `datetime` to NumPy and fails to convert; NaN and NaT are the values unequal to themselves.
        values = [np.datetime64("NaT") if value is None or value != value else value for value in values]  # noqa: PLR0124
    arr = np.asarray(values, dtype="datetime64[ns]")
    null = np.isnat(arr)
    if null.any():
        _warn_user(f"Dropped {int(null.sum())} null query time(s).")
        arr = arr[~null]
    return arr.astype("int64").astype("float64") / 1e9


def interpolate_at(
    traj: IntoDataFrame | BaseDataFrame,
    at: str | datetime | np.datetime64 | Iterable[str | datetime | np.datetime64],
    method: str = "linear",
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Query each user's interpolated position at one or more timestamps.

    1. Order each user's points by time.
    2. For every user and every time in ``at``, find the two points around it and interpolate between them.
    3. A time before a user's first point or after the last one gets ``valid=False`` and a ``NaN`` position.

    Unlike `fastmob.trajectory.interpolate` this does not extend the trajectory: it returns only the queried
    positions.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    at : timestamp or iterable of timestamps
        Anything ``numpy.datetime64`` accepts. Every user is queried at every one. For time-zone-aware data give
        the times in UTC.
    method : str, optional
        ``"linear"`` (default) interpolates between the two surrounding points; ``"nearest"`` returns the closer
        of the two in time.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.

    Returns
    -------
    DataFrame
        One row per ``(uid, query_time)`` pair (or one row per query
        timestamp when no user column is present), with columns ``uid``
        (when present), ``query_time``, `lat_col`, `lng_col`, and ``valid``.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> df = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "lat": [0.0, 1.0, 2.0],
    ...     "lng": [0.0, 0.0, 0.0],
    ...     "datetime": pd.to_datetime(
    ...         ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"]
    ...     ),
    ... })
    >>> from fastmob.trajectory import interpolate_at
    >>> out = interpolate_at(df, at="2020-01-01 00:30", method="linear")
    >>> bool(out["valid"].iloc[0])
    True
    """
    if method not in _INTERPOLATE_AT_METHODS:
        raise ValueError(f"unknown interpolate_at method: {method!r}; choose from {sorted(_INTERPOLATE_AT_METHODS)}")

    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _drop_null_datetimes(df, datetime_col)

    lats_data = _as_arrow(df.get_column(lat_col))
    lngs_data = _as_arrow(df.get_column(lng_col))
    times_data = _timestamp_arrow(df, datetime_col, as_ms=True)
    timestamp_arrow = _timestamp_arrow(df, datetime_col)

    query_times_s = _query_timestamps_s(at)

    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), timestamp_arrow, coordinates=(lats_data, lngs_data)
    )
    if indices is None:
        out_lats, out_lngs, out_valid = interpolate_at_presorted(
            lats_data, lngs_data, times_data, ends, query_times_s, method
        )
    else:
        out_lats, out_lngs, out_valid = interpolate_at_indexed(
            lats_data, lngs_data, times_data, indices, ends, query_times_s, method
        )

    num_users = 1 if uid_values is None else len(uid_values)
    num_queries = len(query_times_s)
    user_positions = np.repeat(np.arange(num_users), num_queries)
    query_time_values = np.tile(query_times_s, num_users)

    result_dict: dict[str, ColumnLike] = {}
    if uid_col is not None:
        result_dict[uid_col] = _take_uid_values(uid_values, user_positions)
    result_dict["query_time"] = _timestamps_ms_to_datetime_ns(np.rint(query_time_values * 1000.0))
    result_dict[lat_col] = _as_arrow(out_lats)
    result_dict[lng_col] = _as_arrow(out_lngs)
    result_dict["valid"] = _as_arrow(out_valid)

    return _to_native(result_dict, df)


interpolate_at.__module__ = "fastmob.trajectory"
