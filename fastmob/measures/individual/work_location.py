"""Work-location inference from weekday daytime observations."""

from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _hour_of_day,
    _iso_weekday,
    _skip_missing_coordinates,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame
from .home_location import _modal_coordinates_in_hours

_HOUR_COL = "__hour__"
_WEEKDAY_COL = "__fastmob_weekday"


def work_location(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    start_work: int = 8,
    end_work: int = 18,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return each user's most visited place on weekdays during working hours.

    1. Checks the hour bounds, resolves the column names and casts the coordinates to ``Float64``.
       Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Keeps the rows with ``start_work <= hour < end_work`` (local clock hours, no time-zone
       conversion) on Monday to Friday.
    3. Picks each user's most frequent ``(lat, lng)`` pair among those rows, with the kernel
       behind `home_location`. Users without a row in the window are omitted.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    start_work : int, optional
        First hour (0–23) of the working window. Default 8.
    end_work : int, optional
        Hour (up to 24) at which the working window ends, excluded. Default 18.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        One row per user with columns ``[uid_col, lat_col, lng_col]`` (using the detected column
        names; without the uid column for a single individual), in the input's backend.

    Raises
    ------
    ValueError
        Unless ``0 <= start_work < end_work <= 24`` and ``start_work <= 23``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import work_location
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 23:00", "2020-01-02 10:00", "2020-01-02 11:00"]),
    ...     "lat": [0.0, 1.0, 1.0],
    ...     "lng": [0.0, 2.0, 2.0],
    ... })
    >>> print(work_location(traj).to_string(index=False))
     uid  lat  lng
       1  1.0  2.0
    """
    if not (0 <= start_work <= 23 and 0 <= end_work <= 24 and start_work < end_work):
        raise ValueError("work-hour bounds must satisfy 0 <= start_work < end_work <= 24")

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
    df = _skip_missing_coordinates(df, lat_col, lng_col)
    df = _with_datetime_column(df, datetime_col)
    df = df.with_columns(
        _hour_of_day(df, datetime_col).alias(_HOUR_COL), _iso_weekday(df, datetime_col).alias(_WEEKDAY_COL)
    )
    hours, weekday = nw.col(_HOUR_COL), nw.col(_WEEKDAY_COL)
    # Monday to Friday, with Monday as 1.
    work = df.filter((weekday <= 5) & (hours >= start_work) & (hours < end_work))
    if len(work) == 0:
        empty = {lat_col: _as_arrow([]), lng_col: _as_arrow([])}
        return _to_user_frame(df, uid_col, _as_arrow([]), empty)

    lats = _as_arrow(work.get_column(lat_col))
    lngs = _as_arrow(work.get_column(lng_col))
    work_hours = _as_arrow(work.get_column(_HOUR_COL))
    uid_values, indices, ends = _build_user_ranges_auto(len(work), _uid_arrow(work, uid_col), coordinates=(lats, lngs))
    # The kernel's window is the working window itself, so it takes the mode of all the rows
    # kept above.
    work_lats, work_lngs = _modal_coordinates_in_hours(lats, lngs, work_hours, indices, ends, start_work, end_work)
    return _to_user_frame(work, uid_col, uid_values, {lat_col: work_lats, lng_col: work_lngs})


work_location.__module__ = "fastmob.measures.individual"
