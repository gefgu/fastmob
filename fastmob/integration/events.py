"""PyMove-style trajectory/event spatiotemporal join.

Mirrors ``pymove.utils.integration.join_with_events``: augments a
trajectory dataframe with columns describing the nearest event within a
time window of each trajectory point, rather than aggregating the
trajectory into a per-user summary like the measures under
``fastmob.measures``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.core.base import unwrap_native
from fastmob.integration._columns import _matched_series, _numpy_series
from fastmob.utils._common import (
    _as_arrow,
    _coordinate_arrow,
    _detect_trajectory_columns,
    _from_native,
    _own_data,
    _timestamp_arrow,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame


def join_with_events(
    traj: IntoDataFrame | BaseDataFrame,
    events_df: IntoDataFrame,
    *,
    lat_col: str | None = None,
    lng_col: str | None = None,
    datetime_col: str | None = None,
    event_lat_col: str = "lat",
    event_lng_col: str = "lng",
    event_datetime_col: str = "datetime",
    event_id_col: str = "event_id",
    event_type_col: str = "event_type",
    time_window_s: float = 900.0,
) -> IntoDataFrame:
    """Join each trajectory point with the nearest event within a time window.

    Mirrors PyMove's ``join_with_events``: among events whose timestamp
    falls within ``[t - time_window_s, t + time_window_s]`` of a
    trajectory point's own timestamp ``t``, picks the *spatially* nearest
    one (not the temporally nearest one).

    1. Reads the trajectory's coordinates and timestamps as Arrow arrays.
    2. Sorts the events by time.
    3. Searches each point's window in Rust.
    4. Adds ``event_id``, ``event_type`` and ``dist_event`` columns. A point with no event in its window gets null
       ``event_id``/``event_type`` and an ``inf`` ``dist_event``.

    Parameters
    ----------
    traj : dataframe
        Trajectory dataframe; any Narwhals-compatible eager backend.
    events_df : dataframe
        Events; any Narwhals-compatible eager backend, with coordinate, datetime, id and type columns.
    lat_col : str or None, optional
        Trajectory latitude column; auto-detected when None.
    lng_col : str or None, optional
        Trajectory longitude column; auto-detected when None.
    datetime_col : str or None, optional
        Trajectory datetime column; auto-detected when None.
    event_lat_col : str, optional
        Latitude column of ``events_df``.
    event_lng_col : str, optional
        Longitude column of ``events_df``.
    event_datetime_col : str, optional
        Datetime column of ``events_df``.
    event_id_col : str, optional
        Id column of ``events_df``.
    event_type_col : str, optional
        Type column of ``events_df``.
    time_window_s : float, optional
        Symmetric time window (seconds) around each trajectory point's
        timestamp to search for a matching event.

    Returns
    -------
    DataFrame
        ``traj``'s columns plus ``event_id``, ``event_type``, ``dist_event``,
        in the same backend as ``traj``.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"datetime": pd.to_datetime(["2020-01-01 00:00"]), "lat": [0.0], "lng": [0.0]})
    >>> events = traj.assign(event_id=["e1"], event_type=["show"])
    >>> join_with_events(traj, events)[["event_id", "event_type", "dist_event"]].values.tolist()
    [['e1', 'show', 0.0]]
    """
    from fastmob._core import nearest_event_within_window_arrow

    df = _from_native(unwrap_native(traj))
    datetime_col, lat_col, lng_col, _ = _detect_trajectory_columns(df, datetime_col, lat_col, lng_col, source=traj)

    query_lat = _coordinate_arrow(df, lat_col)
    query_lng = _coordinate_arrow(df, lng_col)
    query_time_ms = _timestamp_arrow(df, datetime_col, as_ms=True)

    events = _from_native(events_df)
    event_lat = _coordinate_arrow(events, event_lat_col)
    event_lng = _coordinate_arrow(events, event_lng_col)
    event_ids = events.get_column(event_id_col)
    event_types = events.get_column(event_type_col)

    n_points = len(df)
    if len(events) == 0:
        distances_m = pa.repeat(pa.scalar(float("inf")), n_points)
        rows = np.full(n_points, -1)
    else:
        event_time_ms = _timestamp_arrow(events, event_datetime_col, as_ms=True)
        order = pc.sort_indices(event_time_ms)
        rows, distances_m = nearest_event_within_window_arrow(
            query_lat,
            query_lng,
            query_time_ms,
            pc.take(event_lat, order),
            pc.take(event_lng, order),
            pc.take(event_time_ms, order),
            order,
            round(time_window_s * 1000.0),
        )
        rows = _as_arrow(rows).to_numpy(zero_copy_only=False)

    # The kernel marks a point without a match with -1.
    matched = rows >= 0
    rows = np.where(matched, rows, 0)

    def event_column(name: str, source: nw.Series) -> nw.Series:
        if not df.implementation.is_pandas_like():
            return _matched_series(df, name, source, pa.array(rows, mask=~matched, type=pa.int64()))
        # pandas holds ids of any type in an object column, where an unmatched point is None.
        values = source.to_numpy()
        picked = np.where(matched, values[rows], None) if len(values) else np.full(n_points, None, dtype=object)
        return _numpy_series(df, name, picked)

    result = df.with_columns(
        event_column("event_id", event_ids),
        event_column("event_type", event_types),
        _numpy_series(df, "dist_event", _as_arrow(distances_m)),
    )
    return _own_data(result.to_native(), "event_id", "event_type", "dist_event")


join_with_events.__module__ = "fastmob.integration"
