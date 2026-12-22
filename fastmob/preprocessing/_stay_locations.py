"""Stay detection: find the places where someone stopped."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob._core import detect_stay_locations_batch_indexed, single_user_indices
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _take_uid_values,
    _timestamp_arrow,
    _timestamps_ms_to_datetime_ns,
    _to_native,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.utils._common import ColumnLike


class _StayDetection(NamedTuple):
    """Result of `_detect_stays`: one entry per stay in every field but ``uid_values``."""

    uid_values: pa.Array | pa.ChunkedArray | None  # one per user, not per stay
    lats: ColumnLike  # float64 arrow array from the kernel
    lngs: ColumnLike  # float64 arrow array from the kernel
    entry_ms: ColumnLike  # int64 arrow array, milliseconds since the epoch
    leaving_ms: ColumnLike  # int64 arrow array, milliseconds since the epoch
    user_ranges: np.ndarray  # position of the stay's user in ``uid_values``


def _detect_stays(
    df: nw.DataFrame,
    datetime_col: str,
    lat_col: str,
    lng_col: str,
    uid_col: str | None,
    spatial_radius_km: float,
    minutes_for_a_stop: float,
    no_data_for_minutes: float,
    min_speed_kmh: float,
    include_last: bool,
) -> _StayDetection:
    """Run the stay-detection kernel over every user of a prepared dataframe.

    1. Group the rows by user, each user in time order.
    2. Run the Rust kernel over the groups, users in parallel.

    Parameters
    ----------
    df : narwhals.DataFrame
        Trajectory with a datetime column and ``Float64`` coordinates.
    datetime_col : str
        Datetime column.
    lat_col : str
        Latitude column.
    lng_col : str
        Longitude column.
    uid_col : str or None
        User column, or None for a single user.
    spatial_radius_km : float
        Radius of a stay.
    minutes_for_a_stop : float
        Shortest stay.
    no_data_for_minutes : float
        Longest gap inside a stay.
    min_speed_kmh : float
        Speed above which the last points of a stay are trimmed; ``inf`` trims nothing.
    include_last : bool
        Whether to emit a stay still open at the end of a user's track.

    Returns
    -------
    _StayDetection
        ``uid_values`` (one uid per user, or None for a single user) and, per stay, ``lats``, ``lngs``,
        ``entry_ms``, ``leaving_ms`` and ``user_ranges`` (the position of its user in ``uid_values``).

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> times = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 01:00"])
    >>> df = nw.from_native(pd.DataFrame({"datetime": times, "lat": [0.0, 0.0, 1.0], "lng": [0.0, 0.0, 0.0]}))
    >>> stays = _detect_stays(df, "datetime", "lat", "lng", None, 0.2, 20.0, 1e12, float("inf"), False)
    >>> _as_arrow(stays.lats).to_pylist()
    [0.0]
    """
    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), _as_arrow(df.get_column(datetime_col)), coordinates=(lats, lngs)
    )
    if indices is None:  # already grouped and in time order: read the rows as they are
        indices, _ = single_user_indices(len(df))
    stays = detect_stay_locations_batch_indexed(
        lats,
        lngs,
        _timestamp_arrow(df, datetime_col, as_ms=True),
        indices,
        ends,
        spatial_radius_km,
        minutes_for_a_stop,
        no_data_for_minutes,
        min_speed_kmh,
        include_last,
    )
    return _StayDetection(uid_values, *stays)


def stay_locations(
    traj: IntoDataFrame | BaseDataFrame,
    minutes_for_a_stop: float = 20.0,
    spatial_radius_km: float = 0.2,
    leaving_time: bool = True,
    no_data_for_minutes: float = 1e12,
    min_speed_kmh: float | None = None,
    include_last: bool = True,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Detect stay locations (stops) in trajectory data.

    1. Order each user's points by time.
    2. A stop starts where the following points stay within ``spatial_radius_km`` of its first point.
    3. It counts when it lasts at least ``minutes_for_a_stop``.
    4. Its coordinates are the median latitude and longitude of its points.

    Parameters
    ----------
    traj : DataFrame or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    minutes_for_a_stop : float, optional
        Shortest stop, in minutes. Default 20.
    spatial_radius_km : float, optional
        Radius of a stop, in kilometres. Default 0.2.
    leaving_time : bool, optional
        Whether to add a ``leaving_datetime`` column. Default True.
    no_data_for_minutes : float, optional
        A gap longer than this, in minutes, is missing data rather than time spent. Default 1e12 (never).
    min_speed_kmh : float, optional
        If given, trim the fast points at the end of each stop.
    include_last : bool, optional
        Whether to emit the stop still open at the end of a user's track. Default True; trackintel's
        ``generate_staypoints`` defaults to False.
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
        One row per stop, in the input backend, with the latitude, longitude, datetime (arrival) and user columns
        under their input names, plus ``leaving_datetime`` when ``leaving_time``.

    References
    ----------
    - Hariharan, R. and Toyama, K. (2004). Project Lachesis: parsing and modeling location histories. GIScience,
      106-124. http://kentarotoyama.com/papers/Hariharan_2004_Project_Lachesis.pdf
    - Zheng, Y. (2015). Trajectory data mining: an overview. ACM TIST 6(3).
      https://dl.acm.org/citation.cfm?id=2743025

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import stay_locations
    >>> traj = pd.DataFrame({
    ...     "uid": "a",
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:30", "2020-01-01 09:00"]),
    ...     "lat": [48.8566, 48.8567, 48.9],
    ...     "lng": [2.3522, 2.3522, 2.4],
    ... })
    >>> stops = stay_locations(traj, include_last=False)
    >>> list(stops.columns)
    ['lat', 'lng', 'datetime', 'uid', 'leaving_datetime']
    >>> str(stops["leaving_datetime"].iloc[0])
    '2020-01-01 09:00:00'
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
    )
    df = _with_datetime_column(df, datetime_col)

    detected = _detect_stays(
        df,
        datetime_col,
        lat_col,
        lng_col,
        uid_col,
        spatial_radius_km,
        minutes_for_a_stop,
        no_data_for_minutes,
        math.inf if min_speed_kmh is None else min_speed_kmh,
        include_last,
    )

    if len(detected.lats) == 0:
        empty: dict[str, list] = {lat_col: [], lng_col: [], datetime_col: []}
        if uid_col is not None:
            empty[uid_col] = []
        if leaving_time:
            empty["leaving_datetime"] = []
        return nw.from_dict(empty, backend=df.implementation).to_native()

    stops = {
        lat_col: detected.lats,
        lng_col: detected.lngs,
        datetime_col: _timestamps_ms_to_datetime_ns(detected.entry_ms),
    }
    if uid_col is not None:
        stops[uid_col] = _take_uid_values(detected.uid_values, detected.user_ranges)
    if leaving_time:
        stops["leaving_datetime"] = _timestamps_ms_to_datetime_ns(detected.leaving_ms)
    return _to_native(stops, df)


stay_locations.__module__ = "fastmob.preprocessing"
