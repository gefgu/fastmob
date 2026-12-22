from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import (
    max_distance_from_point_indexed,
    max_distance_from_point_presorted,
)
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
from .home_location import _modal_coordinates_in_hours


def max_distance_from_home(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    start_night: int = 22,
    end_night: int = 7,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the maximum Haversine distance (km) from each user's home location.

    The maximum distance from home :math:`dh_{max}(u)` of an individual
    :math:`u` is defined as [CM2015]:

    .. math::

        dh_{max}(u) = \\max_{1 \\leq i \\leq n_u} dist(r_i, h(u))

    where :math:`n_u` is the number of recorded points for :math:`u`,
    :math:`r_i` is a location as a :math:`(lat, lng)` pair, :math:`h(u)` is
    the home location of :math:`u` (see `home_location`), and
    :math:`dist` is the Haversine distance.

    1. Resolves the column names, casts the coordinates to ``Float64`` and takes the local clock
       hour of each row. Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user, in place when they are already grouped with finite coordinates,
       else through an index.
    3. Finds each user's home as `home_location` does, then the farthest of their points from it.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    start_night : int, optional
        Hour (0–23) at which the nighttime window begins, as in `home_location`. Default 22.
    end_night : int, optional
        Hour (0–23) at which the nighttime window ends (exclusive), as in `home_location`: larger
        than ``start_night``, the window is that part of one day; equal values raise. Default 7.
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
        One row per user with columns ``[uid_col, "max_distance_from_home"]`` (without the uid
        column for a single individual), distances in kilometres, in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import max_distance_from_home
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 23:00", "2020-01-02 12:00"]),
    ...     "lat": [0.0, 0.0],
    ...     "lng": [0.0, 2.0],
    ... })
    >>> print(max_distance_from_home(traj).round(1).to_string(index=False))
     uid  max_distance_from_home
       1                   222.4

    References
    ----------
    - [CM2015] Canzian, L. & Musolesi, M. (2015) Trajectories of depression: unobtrusive monitoring of depressive states by means of smartphone mobility traces analysis. Proceedings of the 2015 ACM International Joint Conference on Pervasive and Ubiquitous Computing, 1293-1304, https://dl.acm.org/citation.cfm?id=2805845

    See Also
    --------
    home_location : Inferred home location from nighttime visits.
    maximum_distance : Largest single jump length per user.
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
    if indices is None:
        distances = max_distance_from_point_presorted(home_lats, home_lngs, lats, lngs, ends)
    else:
        distances = max_distance_from_point_indexed(home_lats, home_lngs, lats, lngs, indices, ends)

    return _to_user_frame(df, uid_col, uid_values, {"max_distance_from_home": _as_arrow(distances)})
