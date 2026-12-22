from __future__ import annotations

import narwhals as nw
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import home_location_indexed, home_location_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _hour_of_day,
    _skip_missing_coordinates,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


def _modal_coordinates_in_hours(
    latitudes: pa.Array,
    longitudes: pa.Array,
    hours: pa.Array,
    indices: pa.Array | None,
    ends: pa.Array,
    start_hour: int,
    end_hour: int,
) -> tuple[pa.Array, pa.Array]:
    """Find each user's most visited coordinates within a time-of-day window.

    1. Calls ``home_location_presorted`` when ``indices`` is None, else ``home_location_indexed``.
    2. The kernel counts the rows whose hour is from ``start_hour`` up to ``end_hour``, or all of a
       user's rows when none is; ties go to the smallest latitude, then longitude.

    Parameters
    ----------
    latitudes : pyarrow.Array
        ``Float64`` latitude of each row.
    longitudes : pyarrow.Array
        ``Float64`` longitude of each row.
    hours : pyarrow.Array
        ``Float64`` hour of day of each row.
    indices : pyarrow.Array or None
        Row numbers grouped by user, or None when the rows can be read in place.
    ends : pyarrow.Array
        Exclusive end of each user's range.
    start_hour : int
        First hour of the window.
    end_hour : int
        Hour at which the window ends, excluded. The window wraps past midnight when ``start_hour`` is the larger.

    Returns
    -------
    latitudes : pyarrow.Array
        One per user, NaN for a user without a usable row.
    longitudes : pyarrow.Array
        One per user, NaN for a user without a usable row.

    Examples
    --------
    >>> import pyarrow as pa
    >>> lats, lngs = _modal_coordinates_in_hours(
    ...     pa.array([1.0, 2.0, 2.0]), pa.array([1.0, 2.0, 2.0]), pa.array([23.0, 12.0, 13.0]),
    ...     None, pa.array([3], type=pa.uint64()), 22, 7,
    ... )
    >>> lats.to_pylist(), lngs.to_pylist()
    ([1.0], [1.0])
    """
    window = (float(start_hour), float(end_hour))
    if indices is None:
        home_lats, home_lngs = home_location_presorted(latitudes, longitudes, hours, ends, *window)
    else:
        home_lats, home_lngs = home_location_indexed(latitudes, longitudes, hours, indices, ends, *window)
    return _as_arrow(home_lats), _as_arrow(home_lngs)


def home_location(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    start_night: int = 22,
    end_night: int = 7,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the most-visited nighttime location for each user.

    The home location :math:`h(u)` of an individual :math:`u` is the location
    visited most often during the nighttime window, the hours from ``start_night``
    up to, not including, ``end_night`` (through midnight when ``start_night`` is
    the larger, as with the default ``[22, 24) ∪ [0, 7)``) [CBTDHVSB2012], [PSO2012]:

    .. math::

        h(u) = \\arg\\max_{i}
            \\bigl|\\{r_i \\mid t(r_i) \\in [t_{\\text{start}}, t_{\\text{end}}]\\}\\bigr|

    where :math:`r_i` is a location visited by :math:`u`, :math:`t(r_i)` is
    the time of the visit, and :math:`t_{\\text{start}}` / :math:`t_{\\text{end}}`
    bound the nighttime window.

    1. Resolves the column names, casts the coordinates to ``Float64`` and takes the local clock
       hour of each row. Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user, in place when they are already grouped with finite coordinates,
       else through an index.
    3. Picks each user's most frequent ``(lat, lng)`` pair among the night rows, or among all
       their rows when they have no night row. Ties go to the smallest latitude, then longitude.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    start_night : int, optional
        Hour (0–23) at which the nighttime window begins. Default 22.
    end_night : int, optional
        Hour (0–23) at which the nighttime window ends (exclusive). Default 7. Smaller than
        ``start_night``, the window runs through midnight; larger, it is that part of one day
        (1 to 5 is 01:00 to 05:00). Equal values raise.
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
        When ``start_night`` equals ``end_night``, or a column is missing.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import home_location
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 23:00", "2020-01-02 12:00", "2020-01-02 13:00"]),
    ...     "lat": [0.0, 1.0, 1.0],
    ...     "lng": [0.0, 2.0, 2.0],
    ... })
    >>> print(home_location(traj).to_string(index=False))
     uid  lat  lng
       1  0.0  0.0

    References
    ----------
    - [CBTDHVSB2012] Csaji, B. C., Browet, A., Traag, V. A., Delvenne, J.-C., Huens, E., Van Dooren, P., Smoreda, Z. & Blondel, V. D. (2012) Exploring the Mobility of Mobile Phone Users. Physica A: Statistical Mechanics and its Applications 392(6), 1459-1473, https://www.sciencedirect.com/science/article/pii/S0378437112010059
    - [PSO2012] Phithakkitnukoon, S., Smoreda, Z. & Olivier, P. (2012) Socio-geography of human mobility: A study using longitudinal mobile phone data. PLOS ONE 7(6): e39253. https://doi.org/10.1371/journal.pone.0039253

    See Also
    --------
    max_distance_from_home : Maximum distance from the inferred home location.
    """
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

    hours = _as_arrow(_hour_of_day(df, datetime_col))
    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(len(df), _uid_arrow(df, uid_col), coordinates=(lats, lngs))
    home_lats, home_lngs = _modal_coordinates_in_hours(lats, lngs, hours, indices, ends, start_night, end_night)
    return _to_user_frame(df, uid_col, uid_values, {lat_col: home_lats, lng_col: home_lngs})
