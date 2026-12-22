"""Trajectory compression: replace consecutive nearby points by one representative point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

from fastmob._core import compress_trajectory_representatives_indexed, single_user_indices
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.utils._common import ColumnLike


def _unpack_result(result: tuple[ColumnLike, ColumnLike, ColumnLike]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert the kernel's arrays to NumPy: representative row numbers, median latitudes, median longitudes."""
    return (
        np.asarray(_as_arrow(result[0]), dtype=np.intp),
        np.asarray(_as_arrow(result[1]), dtype=np.float64),
        np.asarray(_as_arrow(result[2]), dtype=np.float64),
    )


def compress(
    traj: IntoDataFrame | BaseDataFrame,
    spatial_radius_km: float = 0.2,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Compress trajectory by collapsing nearby points into single representative points.

    1. Order each user's points by time.
    2. Start a group at the first point; add the following points while they stay within ``spatial_radius_km`` of
       it. The first point farther away starts the next group.
    3. Keep one row per group: the first point's row, with the group's median latitude and longitude.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    spatial_radius_km : float, optional
        Radius of a group around its first point, in km. Default 0.2.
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
        One row per group, in the input backend, ordered by user and time.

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
    >>> from fastmob.preprocessing import compress
    >>> compressed = compress(df, spatial_radius_km=0.2)
    >>> print(len(compressed))
    3173
    >>> print(compressed.head().to_string(index=False))
     uid                  datetime       lat         lng                      location_id
       0 2009-05-25 20:56:10+00:00 37.774929 -122.419415 ee81ef22a22411ddb5e97f082c799f59
       0 2009-05-25 21:35:28+00:00 37.600747 -122.382376 248b82709e6c11ddbf68003048c0801e
       0 2009-05-25 22:13:23+00:00 37.615223 -122.389979 be2f1e669cc111dd9a50003048c0801e
       0 2009-05-26 02:21:12+00:00 39.878664 -104.682105 e12721ce84e911dd8019003048c0801e
       0 2009-05-26 04:59:44+00:00 39.739154 -104.984703 ee8b1d0ea22411ddb074dbd65f1665cf

    References
    ----------
    - [Z2015] Zheng, Y. (2015) Trajectory data mining: an overview. ACM Transactions on Intelligent Systems and Technology 6(3), <a href="https://dl.acm.org/citation.cfm?id=2743025">https://dl.acm.org/citation.cfm?id=2743025</a>

    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
    )
    df = _with_datetime_column(df, datetime_col)

    df = df.with_columns(
        nw.col(lat_col).cast(nw.Float64),
        nw.col(lng_col).cast(nw.Float64),
    )

    lats_data = _as_arrow(df.get_column(lat_col))
    lngs_data = _as_arrow(df.get_column(lng_col))
    timestamp_arrow = _as_arrow(df.get_column(datetime_col))
    uid_values = _uid_arrow(df, uid_col)
    _, indices, ends = _build_user_ranges_auto(
        len(df),
        uid_values,
        timestamp_arrow,
        coordinates=(lats_data, lngs_data),
    )
    del timestamp_arrow, uid_values
    if indices is None:
        indices, _ = single_user_indices(len(df))
    result_raw = compress_trajectory_representatives_indexed(lats_data, lngs_data, indices, ends, spatial_radius_km)
    del lats_data, lngs_data, indices, ends

    representative_indices, median_lats, median_lngs = _unpack_result(result_raw)

    result = df[representative_indices].with_columns(
        nw.new_series(lat_col, median_lats, backend=df.implementation),
        nw.new_series(lng_col, median_lngs, backend=df.implementation),
    )
    return result.to_native()


compress.__module__ = "fastmob.preprocessing"
