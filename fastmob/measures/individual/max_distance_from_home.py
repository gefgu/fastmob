from __future__ import annotations

from typing import Any

import narwhals as nw

from fastmob._core import (
    home_location_indexed,
    home_location_presorted,
    max_distance_from_point_indexed,
    max_distance_from_point_presorted,
)
from fastmob.core.base import unwrap_native
from fastmob.utils._arrow import _as_arrow
from fastmob.utils._backend import _to_native
from fastmob.utils._grouping import _build_user_ranges_auto
from fastmob.utils._time import _extract_hours
from fastmob.utils._trajectory import _detect_trajectory_columns


def max_distance_from_home(
    traj: Any,
    *,
    start_night: int = 22,
    end_night: int = 7,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> Any:
    """Return the maximum Haversine distance (km) from each user's home location.

    The maximum distance from home :math:`dh_{max}(u)` of an individual
    :math:`u` is defined as [CM2015]:

    .. math::

        dh_{max}(u) = \\max_{1 \\leq i \\leq n_u} dist(r_i, h(u))

    where :math:`n_u` is the number of recorded points for :math:`u`,
    :math:`r_i` is a location as a :math:`(lat, lng)` pair, :math:`h(u)` is
    the home location of :math:`u` (see `home_location`), and
    :math:`dist` is the Haversine distance.

    Parameters
    ----------
    traj : dataframe
        Trajectory dataframe; any Narwhals-compatible eager backend (pandas,
        polars, …).  Must have datetime, latitude, and longitude columns.
        A user-ID column is optional; when absent the whole frame is treated
        as a single individual.
    start_night : int, optional
        Hour (0–23) at which the nighttime window begins.  Forwarded to
        `home_location`.  Default: 22.
    end_night : int, optional
        Hour (0–23) at which the nighttime window ends (exclusive).  Forwarded
        to `home_location`.  Default: 7.
    datetime_col : str or None, optional
        Explicit datetime column name.  Auto-detected when None.
    lat_col : str or None, optional
        Explicit latitude column name.  Auto-detected when None.
    lng_col : str or None, optional
        Explicit longitude column name.  Auto-detected when None.
    uid_col : str or None, optional
        Explicit user-ID column name.  Auto-detected when None.
    Returns
    -------
    pandas or Polars DataFrame
        One row per user with columns ``[uid_col, "max_distance_from_home"]``.
        Distance values are in kilometres.  The returned backend matches the
        input backend.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> url = fastmob.data.BRIGHTKITE_SAMPLE
    >>> df = pd.read_csv(
    ...     url,
    ...     sep="\\t",
    ...     header=0,
    ...     nrows=5000,
    ...     names=["uid", "datetime", "lat", "lng", "location id"],
    ... )
    >>> df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    >>> df["location_id"] = df["location id"].astype("string")
    >>> df = df.dropna(subset=["uid", "datetime", "lat", "lng"])[
    ...     ["uid", "datetime", "lat", "lng", "location_id"]
    ... ]
    >>> print(df.head().to_string(index=False))
     uid                  datetime       lat         lng                              location_id
       0 2010-10-16 06:02:04+00:00 39.891383 -105.070814         7a0f88982aa015062b95e3b4843f9ca2
       0 2010-10-16 03:48:54+00:00 39.891077 -105.068532         dd7cd3d264c2d063832db506fba8bf79
       0 2010-10-14 18:25:51+00:00 39.750469 -104.999073 9848afcc62e500a01cf6fbf24b797732f8963683
       0 2010-10-14 00:21:47+00:00 39.752713 -104.996337         2ef143e12038c870038df53e0478cefc
       0 2010-10-13 23:31:51+00:00 39.752508 -104.996637         424eb3dd143292f9e013efa00486c907
    >>> from fastmob import max_distance_from_home
    >>> result = max_distance_from_home(df)
    >>> print(result.round({"max_distance_from_home": 3}).head().to_string(index=False))
     uid  max_distance_from_home
       0               11286.959
       1               12800.565
       2               11282.764

    References
    ----------
    - [CM2015] Canzian, L. & Musolesi, M. (2015) Trajectories of depression: unobtrusive monitoring of depressive states by means of smartphone mobility traces analysis. Proceedings of the 2015 ACM International Joint Conference on Pervasive and Ubiquitous Computing, 1293-1304, https://dl.acm.org/citation.cfm?id=2805845

    See Also
    --------
    home_location : Inferred home location from nighttime visits.
    maximum_distance : Largest single jump length per user.
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
    )
    df = df.with_columns(
        nw.col(lat_col).cast(nw.Float64),
        nw.col(lng_col).cast(nw.Float64),
    )

    df, hours = _extract_hours(df, datetime_col)
    lats_data = df.get_column(lat_col).to_arrow()
    lngs_data = df.get_column(lng_col).to_arrow()
    hours_data = hours.to_arrow()
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df),
        df.get_column(uid_col).to_arrow() if uid_col is not None else None,
        coordinates=(lats_data, lngs_data),
    )
    if indices is None:
        home_lats, home_lngs = home_location_presorted(
            lats_data, lngs_data, hours_data, ends, float(start_night), float(end_night)
        )
        max_distances = _as_arrow(max_distance_from_point_presorted(home_lats, home_lngs, lats_data, lngs_data, ends))
        if uid_col is None:
            return _to_native({"max_distance_from_home": max_distances}, df)
        return _to_native({uid_col: uid_values, "max_distance_from_home": max_distances}, df)

    home_lats, home_lngs = home_location_indexed(
        lats_data, lngs_data, hours_data, indices, ends, float(start_night), float(end_night)
    )
    max_distances = _as_arrow(
        max_distance_from_point_indexed(home_lats, home_lngs, lats_data, lngs_data, indices, ends)
    )

    if uid_col is None:
        return _to_native({"max_distance_from_home": max_distances}, df)
    return _to_native({uid_col: uid_values, "max_distance_from_home": max_distances}, df)
