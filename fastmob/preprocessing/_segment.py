"""Trajectory segmentation: add a per-user ``segment_id`` column without dropping rows."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob._core import (
    SegmentConfig,
    segment_trajectory_indexed,
    segment_trajectory_presorted,
    timestamps_ms_all_valid,
)
from fastmob.constants import TEMPORAL_TRUNCATE_UNITS
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _factorize_arrow_values,
    _timestamp_arrow,
    _uint32_series,
)
from fastmob.utils._user_ranges import _build_indexed_user_ranges, _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

__all__ = [
    "segment",
    "segment_by_angle_change",
    "segment_by_observation_gap",
    "segment_by_speed",
    "segment_by_stop",
    "segment_by_temporal",
    "segment_by_value_change",
]

_MS_PER_DAY = 86_400_000


def segment_by_angle_change(
    traj: IntoDataFrame | BaseDataFrame,
    min_angle: float = 45.0,
    min_speed_kmh: float = 0.0,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Add ``segment_id``, starting a segment where the heading turns by at least ``min_angle`` degrees.

    Points whose incoming speed is below ``min_speed_kmh`` are not evaluated. Same as
    ``segment(traj, method="angle_change", ...)``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    min_angle : float, default 45.0
        Minimum bearing change, in degrees, between the running reference heading and a point's incoming heading.
    min_speed_kmh : float, default 0.0
        Minimum incoming speed, in km/h, for a point to be evaluated at all.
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
        ``traj`` in its own backend with an unsigned integer ``segment_id`` column added, restarting at ``0`` for each
        user. The row count and order are unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import segment_by_angle_change
    >>> traj = pd.DataFrame({
    ...     "uid": [1] * 4,
    ...     "lat": [0.0, 0.0, 0.0, 0.001],
    ...     "lng": [0.0, 0.001, 0.002, 0.002],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:01", "2020-01-01 08:02", "2020-01-01 08:03"]),
    ... })
    >>> segment_by_angle_change(traj)["segment_id"].tolist()
    [0, 0, 0, 1]
    """
    config = SegmentConfig(method="angle_change", min_angle_deg=min_angle, angle_min_speed_kmh=min_speed_kmh)
    return _segment_dataframe(traj, config, datetime_col, lat_col, lng_col, uid_col)


def segment_by_observation_gap(
    traj: IntoDataFrame | BaseDataFrame,
    gap_s: float = 3600.0,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Add ``segment_id``, starting a segment where consecutive observations are more than ``gap_s`` seconds apart.

    Same as ``segment(traj, method="observation_gap", ...)``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    gap_s : float, default 3600.0
        Time gap, in seconds, above which a new segment starts.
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
        ``traj`` in its own backend with an unsigned integer ``segment_id`` column added, restarting at ``0`` for each
        user. The row count and order are unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import segment_by_observation_gap
    >>> traj = pd.DataFrame({
    ...     "uid": [1] * 4,
    ...     "lat": [0.0, 0.0, 0.0, 0.0],
    ...     "lng": [0.0, 0.001, 0.002, 0.003],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:01", "2020-01-01 12:00", "2020-01-01 12:01"]),
    ... })
    >>> segment_by_observation_gap(traj, gap_s=3600)["segment_id"].tolist()
    [0, 0, 1, 1]
    """
    config = SegmentConfig(method="observation_gap", gap_s=gap_s)
    return _segment_dataframe(traj, config, datetime_col, lat_col, lng_col, uid_col)


def segment_by_speed(
    traj: IntoDataFrame | BaseDataFrame,
    speed_kmh: float = 0.0,
    max_speed_kmh: float = math.inf,
    duration_s: float = 300.0,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Add ``segment_id``, bracketing every non-moving run that lasts at least ``duration_s`` seconds.

    A point is moving when its incoming speed lies in ``[speed_kmh, max_speed_kmh]``. Same as
    ``segment(traj, method="speed", ...)``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    speed_kmh : float, default 0.0
        Lower speed bound, in km/h, of a moving point.
    max_speed_kmh : float, default inf
        Upper speed bound, in km/h, of a moving point.
    duration_s : float, default 300.0
        Minimum duration, in seconds, a non-moving run must span to bracket a new segment; shorter runs are folded
        into the surrounding segment.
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
        ``traj`` in its own backend with an unsigned integer ``segment_id`` column added, restarting at ``0`` for each
        user. The row count and order are unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import segment_by_speed
    >>> traj = pd.DataFrame({
    ...     "uid": [1] * 6,
    ...     "lat": [0.0] * 6,
    ...     "lng": [0.0, 0.01, 0.01, 0.01, 0.02, 0.03],
    ...     "datetime": pd.to_datetime([f"2020-01-01 {time}" for time in ["08:00", "08:01", "08:06", "08:11", "08:12", "08:13"]]),
    ... })
    >>> segment_by_speed(traj, speed_kmh=1.0)["segment_id"].tolist()
    [0, 0, 1, 1, 2, 2]
    """
    config = SegmentConfig(method="speed", speed_min_kmh=speed_kmh, speed_max_kmh=max_speed_kmh, duration_s=duration_s)
    return _segment_dataframe(traj, config, datetime_col, lat_col, lng_col, uid_col)


def segment_by_stop(
    traj: IntoDataFrame | BaseDataFrame,
    stop_radius_km: float = 0.2,
    minutes_for_a_stop: float = 20.0,
    no_data_for_minutes: float = 1e12,
    min_speed_kmh: float | None = None,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Add ``segment_id``, giving each detected stop its own segment between the moving segments around it.

    The stop parameters match `stay_locations`; ``min_speed_kmh=None`` disables end-trimming. Same as
    ``segment(traj, method="stop", ...)``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    stop_radius_km : float, default 0.2
        Radius, in km, within which points count as one stop.
    minutes_for_a_stop : float, default 20.0
        Minimum dwell, in minutes, to call a stop.
    no_data_for_minutes : float, default 1e12
        Observation gap, in minutes, that ends a stop.
    min_speed_kmh : float or None, default None
        Speed, in km/h, used to trim the ends of a stop; ``None`` disables trimming.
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
        ``traj`` in its own backend with an unsigned integer ``segment_id`` column added, restarting at ``0`` for each
        user. The row count and order are unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import segment_by_stop
    >>> traj = pd.DataFrame({
    ...     "uid": [1] * 6,
    ...     "lat": [0.0] * 6,
    ...     "lng": [0.0, 0.1, 0.1, 0.1, 0.2, 0.3],
    ...     "datetime": pd.to_datetime([f"2020-01-01 {time}" for time in ["08:00", "08:10", "08:20", "08:40", "08:50", "09:00"]]),
    ... })
    >>> segment_by_stop(traj)["segment_id"].tolist()
    [0, 1, 1, 1, 1, 2]
    """
    config = SegmentConfig(
        method="stop",
        stop_radius_km=stop_radius_km,
        stop_minutes_for_a_stop=minutes_for_a_stop,
        stop_no_data_for_minutes=no_data_for_minutes,
        stop_min_speed_kmh=math.inf if min_speed_kmh is None else min_speed_kmh,
    )
    return _segment_dataframe(traj, config, datetime_col, lat_col, lng_col, uid_col)


def segment_by_value_change(
    traj: IntoDataFrame | BaseDataFrame,
    col_name: str,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Add ``segment_id``, starting a segment wherever the value of ``col_name`` changes between consecutive rows.

    Same as ``segment(traj, method="value_change", col_name=...)``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    col_name : str
        Column whose changes between consecutive rows start a new segment.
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
        ``traj`` in its own backend with an unsigned integer ``segment_id`` column added, restarting at ``0`` for each
        user. The row count and order are unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import segment_by_value_change
    >>> traj = pd.DataFrame({
    ...     "uid": [1] * 4,
    ...     "lat": [0.0, 0.0, 0.0, 0.0],
    ...     "lng": [0.0, 0.001, 0.002, 0.003],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:01", "2020-01-01 08:02", "2020-01-01 08:03"]),
    ... })
    >>> traj["mode"] = ["walk", "walk", "bus", "walk"]
    >>> segment_by_value_change(traj, "mode")["segment_id"].tolist()
    [0, 0, 1, 2]
    """
    return _segment_dataframe(
        traj,
        SegmentConfig(method="value_change"),
        datetime_col,
        lat_col,
        lng_col,
        uid_col,
        bucket_col=col_name,
    )


def segment_by_temporal(
    traj: IntoDataFrame | BaseDataFrame,
    mode: str = "day",
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Add ``segment_id``, starting a segment whenever the datetime crosses an hour, day, week, month or year boundary.

    Runs the ``value_change`` kernel on the datetime truncated to ``mode``. Same as
    ``segment(traj, method="temporal", mode=...)``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    mode : {"hour", "day", "week", "month", "year"}, default "day"
        Calendar unit whose boundaries start a new segment; weeks start on Monday.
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
        ``traj`` in its own backend with an unsigned integer ``segment_id`` column added, restarting at ``0`` for each
        user. The row count and order are unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import segment_by_temporal
    >>> traj = pd.DataFrame({
    ...     "uid": [1] * 4,
    ...     "lat": [0.0, 0.0, 0.0, 0.0],
    ...     "lng": [0.0, 0.001, 0.002, 0.003],
    ...     "datetime": pd.to_datetime(["2020-01-01 22:00", "2020-01-01 23:00", "2020-01-02 00:00", "2020-01-02 01:00"]),
    ... })
    >>> segment_by_temporal(traj, mode="day")["segment_id"].tolist()
    [0, 0, 1, 1]
    """
    if mode not in TEMPORAL_TRUNCATE_UNITS:
        raise ValueError(f"unknown temporal mode: {mode!r}; choose from {sorted(TEMPORAL_TRUNCATE_UNITS)}")
    return _segment_dataframe(
        traj,
        SegmentConfig(method="value_change"),
        datetime_col,
        lat_col,
        lng_col,
        uid_col,
        temporal_unit=TEMPORAL_TRUNCATE_UNITS[mode],
    )


def _temporal_bucket_ids(df: nw.DataFrame, datetime_col: str, temporal_unit: str) -> pa.Array | pa.ChunkedArray:
    """Integer ids that change whenever the datetime crosses a ``temporal_unit`` boundary."""
    if temporal_unit != "1w":
        truncated = df.with_columns(nw.col(datetime_col).dt.truncate(temporal_unit).alias(datetime_col))
        return _timestamp_arrow(truncated, datetime_col, as_ms=True)
    # Narwhals cannot truncate to weeks. Truncate to the local calendar day, read it as wall-clock time and count
    # Monday-started weeks (the epoch, 1970-01-01, was a Thursday, hence the three-day shift).
    wall_clock = nw.col(datetime_col)
    if getattr(df.schema[datetime_col], "time_zone", None) is not None:
        wall_clock = wall_clock.dt.replace_time_zone(None)
    days = wall_clock.dt.truncate("1d")
    day_ms = np.asarray(_timestamp_arrow(df.with_columns(days.alias(datetime_col)), datetime_col, as_ms=True))
    return pa.array(np.floor_divide(day_ms + 3 * _MS_PER_DAY, 7 * _MS_PER_DAY).astype(np.int64))


def _segment_dataframe(
    traj: IntoDataFrame | BaseDataFrame,
    config: SegmentConfig,
    datetime_col: str | None,
    lat_col: str | None,
    lng_col: str | None,
    uid_col: str | None,
    *,
    bucket_col: str | None = None,
    temporal_unit: str | None = None,
) -> IntoDataFrame:
    """Run one segmentation kernel over every user and return the frame with ``segment_id`` added.

    1. Resolve the columns and read coordinates and times as Arrow.
    2. For ``value_change``, build the ids it compares: dense codes of ``bucket_col``, or the datetime truncated to
       ``temporal_unit``.
    3. Group the rows by user in time order, reading them in place when they already are.
    4. Call the presorted or the indexed Rust kernel and attach its ids.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    config : SegmentConfig
        Method and settings of the Rust kernel.
    datetime_col : str or None
        Datetime column; auto-detected when None.
    lat_col : str or None
        Latitude column; auto-detected when None.
    lng_col : str or None
        Longitude column; auto-detected when None.
    uid_col : str or None
        User column; auto-detected when None.
    bucket_col : str, optional
        Column whose changes ``value_change`` splits on.
    temporal_unit : str, optional
        Truncation unit (for example ``"1d"``) whose changes ``value_change`` splits on.

    Returns
    -------
    DataFrame
        ``traj`` with ``segment_id``, rows unchanged.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({
    ...     "datetime": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:01", "2020-01-01 05:00"]),
    ...     "lat": [0.0] * 3, "lng": [0.0] * 3,
    ... })
    >>> config = SegmentConfig(method="observation_gap", gap_s=3600.0)
    >>> _segment_dataframe(traj, config, None, None, None, None)["segment_id"].tolist()
    [0, 0, 1]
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
    lats_data = _as_arrow(df.get_column(lat_col))
    lngs_data = _as_arrow(df.get_column(lng_col))
    timestamps = _timestamp_arrow(df, datetime_col)
    if isinstance(timestamps, pa.TimestampArray) and timestamps.type.unit == "ms" and timestamps.null_count == 0:
        # Arrow timestamps store epoch ticks in an Int64 buffer.
        times_ms = timestamps.view(pa.int64())
        timestamps_valid = True
    else:
        times_ms = _timestamp_arrow(df, datetime_col, as_ms=True)
        timestamps_valid = timestamps_ms_all_valid(times_ms)

    bucket_ids = None
    if bucket_col is not None:
        codes, _ = _factorize_arrow_values(df.get_column(bucket_col), sort=False, labels=False)
        bucket_ids = codes.cast(pa.int64())
    elif temporal_unit is not None:
        bucket_ids = _temporal_bucket_ids(df, datetime_col, temporal_unit)

    # Rows already in time order are read in place; otherwise each user's rows are ordered by time. The contiguous
    # kernel also needs real timestamps (checked here), finite coordinates and grouped users (checked by
    # `_build_user_ranges_auto`). Float uids stay on the indexed route because its factorizer treats -0.0 and 0.0
    # as one user while a run scan sees two.
    uid_values = _uid_arrow(df, uid_col)
    ranges = None
    if timestamps_valid and not (uid_col is not None and df.schema[uid_col].is_float()):
        try:
            ranges = _build_user_ranges_auto(len(df), uid_values, timestamps, coordinates=(lats_data, lngs_data))
        except pa.ArrowNotImplementedError:
            pass  # run-end encoding has no kernel for this uid type (dictionary, string_view, ...)
    if ranges is None:
        ranges = _build_indexed_user_ranges(len(df), uid_values, timestamps)
    _, indices, ends = ranges

    if indices is None:
        raw_ids = segment_trajectory_presorted(lats_data, lngs_data, times_ms, ends, config, bucket_ids)
    else:
        raw_ids = segment_trajectory_indexed(lats_data, lngs_data, times_ms, indices, ends, config, bucket_ids)

    return df.with_columns(_uint32_series(df, raw_ids, "segment_id")).to_native()


def segment(
    traj: IntoDataFrame | BaseDataFrame,
    method: str = "value_change",
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    **method_kwargs: object,
) -> IntoDataFrame:
    """Partition a trajectory into segments using a named algorithm.

    1. Pick the ``segment_by_*`` function for ``method`` and pass it the keywords it accepts.
    2. It runs one Rust kernel over each user's rows, in time order (`_segment_dataframe`).

    Unlike `simplify`/`filter`, `segment` never drops rows: it adds an integer ``segment_id`` column, restarting at
    ``0`` for each user. The methods are ported from MovingPandas' ``trajectory_splitter.py``; where its splitters
    drop short, parked or gap rows, these keep them, in a neighbouring segment or (``stop``) in their own.

    Rows already grouped by user and in time order, with finite coordinates and real timestamps, are read in place;
    anything else is regrouped and sorted first.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    method : str, optional
        ``"angle_change"``, ``"observation_gap"``, ``"speed"``, ``"stop"``, ``"value_change"`` (default) or
        ``"temporal"``.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    **method_kwargs : object
        Method-specific parameters. Keywords that the chosen method does not
        take are ignored. Each method is also available as its own function
        (``segment_by_angle_change``, ``segment_by_observation_gap``,
        ``segment_by_speed``, ``segment_by_stop``, ``segment_by_value_change``
        and ``segment_by_temporal``) in this module.

        - ``angle_change``: ``min_angle`` (default ``45.0``) — minimum
          bearing change, in degrees, between the running reference heading
          and a point's incoming heading required to start a new segment;
          ``min_speed_kmh`` (default ``0.0``) — minimum incoming speed, in
          km/h, for a point to be evaluated at all.
        - ``observation_gap``: ``gap_s`` (default ``3600.0``) — time gap, in
          seconds, above which a new segment starts.
        - ``speed``: ``speed_kmh`` (default ``0.0``) and ``max_speed_kmh``
          (default ``inf``) — a point is "moving" when its incoming speed,
          in km/h, falls in ``[speed_kmh, max_speed_kmh]``; ``duration_s``
          (default ``300.0``) — minimum duration, in seconds, a contiguous
          non-moving run must span to bracket a new segment (shorter
          non-moving runs are folded into the surrounding segment).
        - ``stop``: ``stop_radius_km`` (default ``0.2``), ``minutes_for_a_stop``
          (default ``20.0``), ``no_data_for_minutes`` (default ``1e12``),
          ``min_speed_kmh`` (default ``None``, disabling end-trimming) — same
          stop-detection parameters as `stay_locations`; the rows of each
          detected stop form their own segment, between the moving segments
          before and after it.
        - ``value_change``: ``col_name`` (required) — name of the column
          whose consecutive-value changes start a new segment.
        - ``temporal``: ``mode`` (default ``"day"``) — one of ``"hour"``,
          ``"day"``, ``"week"``, ``"month"``, ``"year"``; truncates the
          datetime column to that bucket length and starts a new segment on
          every bucket change (delegates to the same kernel as
          ``value_change``).

    Returns
    -------
    DataFrame
        Input trajectory with an added ``segment_id`` column, in the same
        backend as input.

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
    >>> df = df.dropna(subset=["uid", "datetime", "lat", "lng"])[
    ...     ["uid", "datetime", "lat", "lng"]
    ... ]
    >>> from fastmob.preprocessing import segment
    >>> segmented = segment(df, method="observation_gap", gap_s=3600.0)
    >>> len(segmented) == len(df)
    True
    >>> "segment_id" in segmented.columns
    True

    References
    ----------
    - [GJH2020] Graser, A., Jankowski, P., & Heistermann, M. (2020).
      MovingPandas. <a href="https://github.com/movingpandas/movingpandas">https://github.com/movingpandas/movingpandas</a>
    """
    methods: dict[str, Callable[..., IntoDataFrame]] = {
        "angle_change": segment_by_angle_change,
        "observation_gap": segment_by_observation_gap,
        "speed": segment_by_speed,
        "stop": segment_by_stop,
        "value_change": segment_by_value_change,
        "temporal": segment_by_temporal,
    }
    if method not in methods:
        raise ValueError(f"unknown segment method: {method!r}; choose from {sorted(methods)}")

    if method == "value_change" and method_kwargs.get("col_name") is None:
        raise ValueError("segment(method='value_change') requires a 'col_name' keyword argument")
    segment_by = methods[method]
    accepted = inspect.signature(segment_by).parameters
    return segment_by(
        traj,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        **{name: value for name, value in method_kwargs.items() if name in accepted},
    )


for _function in (
    segment,
    segment_by_angle_change,
    segment_by_observation_gap,
    segment_by_speed,
    segment_by_stop,
    segment_by_temporal,
    segment_by_value_change,
):
    _function.__module__ = "fastmob.preprocessing"
del _function
