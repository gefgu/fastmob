"""Origin-destination counts and trips from the consecutive H3 cells of each user's trajectory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

from fastmob._core import od_edge_counts_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import _as_arrow, _from_native, _prepare_trajectory, _restore_ids, _to_native
from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

from ._h3 import latlng_to_h3

if TYPE_CHECKING:
    import pyarrow as pa
    from narwhals.typing import IntoDataFrame

    from fastmob.core import Trips

_ORIGIN_COL = "__od_origin_cell__"


def _trajectory_cells(
    traj: IntoDataFrame | BaseDataFrame,
    resolution: int,
    *,
    datetime_col: str | None,
    lat_col: str | None,
    lng_col: str | None,
    uid_col: str | None,
    presorted: bool,
) -> tuple[nw.DataFrame, str, str | None]:
    """Clean and sort a trajectory and give every point its H3 cell.

    1. Drop rows with a missing value and, unless ``presorted``, sort by user and time.
    2. Drop coordinates outside the valid ranges.
    3. Add the H3 cell of each point as ``_ORIGIN_COL``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    resolution : int
        H3 resolution, 0-15.
    datetime_col : str or None
        Datetime column; auto-detected when None.
    lat_col : str or None
        Latitude column; auto-detected when None.
    lng_col : str or None
        Longitude column; auto-detected when None.
    uid_col : str or None
        User column; auto-detected when None.
    presorted : bool
        Whether to keep the input row order.

    Returns
    -------
    df : narwhals.DataFrame
        The remaining rows, with ``_ORIGIN_COL``. It has no cell column when no row remains.
    datetime_col : str
        Resolved datetime column.
    uid_col : str or None
        Resolved user column.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"datetime": pd.to_datetime(["2020-01-01"]), "lat": [0.0], "lng": [0.0]})
    >>> df, datetime_col, uid_col = _trajectory_cells(
    ...     traj, 7, datetime_col=None, lat_col=None, lng_col=None, uid_col=None, presorted=False)
    >>> len(df), datetime_col, uid_col
    (1, 'datetime', None)
    """
    df, datetime_col, lat_col, lng_col, uid_col = _prepare_trajectory(
        traj,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        sort=not presorted,
    )
    df = df.filter(nw.col(lat_col).is_between(-90.0, 90.0) & nw.col(lng_col).is_between(-180.0, 180.0))
    if len(df) == 0:
        return df, datetime_col, uid_col
    with_cells = latlng_to_h3(df.to_native(), resolution, lat_col=lat_col, lng_col=lng_col, output_col=_ORIGIN_COL)
    df = _from_native(with_cells).drop_nulls(subset=[_ORIGIN_COL])
    return df, datetime_col, uid_col


def trajectory_to_od(
    traj: IntoDataFrame | BaseDataFrame,
    resolution: int = 9,
    *,
    uid_col: str | None = None,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    drop_self_loops: bool = True,
    presorted: bool = False,
) -> IntoDataFrame:
    """Build a long-format Origin-Destination matrix directly from a raw trajectory.

    1. Clean the points, sort them by user and time and take the H3 cell of each (`_trajectory_cells`).
    2. Count, for every user, the moves from each point's cell to the next point's cell (`_paired_od_edges`).

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    resolution : int, optional
        H3 resolution, 0-15. Default 9.
    uid_col : str, optional
        User column; auto-detected when None. Without one the whole frame is one user.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    drop_self_loops : bool, optional
        When True (default), two consecutive points in the same cell do not count as a trip.
    presorted : bool, optional
        When True, trust that the rows are already ordered by ``[uid_col, datetime_col]`` and do not sort them.
        Interleaved users then produce wrong pairs without any error.

    Returns
    -------
    DataFrame
        Long-format OD counts with columns ``["origin", "destination",
        "count"]``, sorted by ``["origin", "destination"]`` -- the same shape
        `fastmob.measures.collective.od.od_matrix` returns. Callers that
        want the wide pivoted form used by some report code can
        ``.pivot(on="destination", index="origin", values="count")`` this
        themselves.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import trajectory_to_od
    >>> traj = pd.DataFrame(
    ...     {
    ...         "uid": ["u1", "u1", "u1"],
    ...         "datetime": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"]),
    ...         "lat": [37.7793, 37.6007, 37.6007],
    ...         "lng": [-122.4194, -122.3824, -122.3824],
    ...     }
    ... )
    >>> result = trajectory_to_od(traj, resolution=7)
    >>> len(result)
    1
    """
    df, _, uid_col = _trajectory_cells(
        traj,
        resolution,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        presorted=presorted,
    )
    if len(df) > 0:
        origins, destinations, counts = _paired_od_edges(df, uid_col, drop_self_loops)
        if len(origins) > 0:
            return _to_native({"origin": origins, "destination": destinations, "count": counts}, df)
    return nw.from_dict({"origin": [], "destination": [], "count": []}, backend=df.implementation).to_native()


def _paired_od_edges(
    df: nw.DataFrame, uid_col: str | None, drop_self_loops: bool
) -> tuple[pa.Array, pa.Array, pa.Array]:
    """Count the moves between consecutive H3 cells of each user, in one Rust pass.

    Parameters
    ----------
    df : narwhals.DataFrame
        Rows grouped by user and in time order, with ``_ORIGIN_COL``.
    uid_col : str or None
        User column, or None for a single user.
    drop_self_loops : bool
        Whether to skip moves that stay in the same cell.

    Returns
    -------
    origins : pyarrow.Array
        Origin cell of each distinct move.
    destinations : pyarrow.Array
        Destination cell.
    counts : pyarrow.Array
        Number of times the move happened.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> cells = pd.DataFrame({_ORIGIN_COL: pd.array([1, 2, 1, 2], dtype="uint64")})
    >>> [array.to_pylist() for array in _paired_od_edges(nw.from_native(cells, eager_only=True), None, True)]
    [[1, 2], [2, 1], [2, 1]]
    """
    cells = _as_arrow(df.get_column(_ORIGIN_COL))
    _, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, uid_col))
    origins, destinations, counts = od_edge_counts_presorted(cells, ends, drop_self_loops)
    return _as_arrow(origins), _as_arrow(destinations), _as_arrow(counts)


def _pair_locations(
    df: nw.DataFrame, uid_col: str | None, drop_self_loops: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pair each row with the same user's next row.

    Unlike `_paired_od_edges` this keeps one entry per move and the rows it came from, which trips need for their
    start and finish times.

    1. Every row but the last one of each user is the source of a move to the row after it.
    2. With ``drop_self_loops``, discard the moves that stay in the same cell.

    Parameters
    ----------
    df : narwhals.DataFrame
        Rows grouped by user and in time order, with ``_ORIGIN_COL``.
    uid_col : str or None
        User column, or None for a single user.
    drop_self_loops : bool
        Whether to discard moves that stay in the same cell.

    Returns
    -------
    origins : numpy.ndarray
        ``uint64`` cell of each move's first row.
    destinations : numpy.ndarray
        ``uint64`` cell of each move's second row.
    source_idx : numpy.ndarray
        Position of the first row.
    destination_idx : numpy.ndarray
        Position of the second row.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> cells = pd.DataFrame({"uid": [1, 1, 2], _ORIGIN_COL: pd.array([7, 8, 9], dtype="uint64")})
    >>> [array.tolist() for array in _pair_locations(nw.from_native(cells, eager_only=True), "uid", True)]
    [[7], [8], [0], [1]]
    """
    cells = df.get_column(_ORIGIN_COL).to_numpy().astype(np.uint64)
    _, user_ends = _build_presorted_user_ends(len(df), _uid_arrow(df, uid_col))
    last_rows = np.asarray(user_ends, dtype=np.int64) - 1
    source_idx = np.delete(np.arange(len(cells), dtype=np.int64), last_rows)
    destination_idx = source_idx + 1
    if drop_self_loops:
        moved = cells[source_idx] != cells[destination_idx]
        source_idx = source_idx[moved]
        destination_idx = destination_idx[moved]
    return cells[source_idx], cells[destination_idx], source_idx, destination_idx


def trajectory_to_trips(
    traj: IntoDataFrame | BaseDataFrame,
    resolution: int = 9,
    *,
    uid_col: str | None = None,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    drop_self_loops: bool = True,
    presorted: bool = False,
) -> Trips:
    """Build a `fastmob.Trips` row for each consecutive ping pair.

    1. Clean the points, sort them by user and time and take the H3 cell of each (`_trajectory_cells`).
    2. Pair each point with the same user's next one (`_pair_locations`); each pair is a trip.

    These are movements between consecutive points, not the activity-to-activity trips built from triplegs and
    staypoints. The user column, when there is one, is kept under its own name and is the first column.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    resolution : int, optional
        H3 resolution, 0-15. Default 9.
    uid_col : str, optional
        User column; auto-detected when None. Without one the whole frame is one user.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    drop_self_loops : bool, optional
        When True (default), two consecutive points in the same cell do not make a trip.
    presorted : bool, optional
        When True, trust that the rows are already ordered by ``[uid_col, datetime_col]`` and do not sort them.
        Interleaved users then produce wrong pairs without any error.

    Returns
    -------
    Trips
        Columns ``uid_col`` (without it for a single user), ``trip_id``, ``started_at``, ``finished_at``,
        ``origin_location_id`` and ``destination_location_id`` (H3 cells), for sparse origin-destination
        comparisons.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import trajectory_to_trips
    >>> traj = pd.DataFrame({
    ...     "uid": "a",
    ...     "datetime": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00"]),
    ...     "lat": [37.7793, 37.6007],
    ...     "lng": [-122.4194, -122.3824],
    ... })
    >>> trajectory_to_trips(traj, resolution=7)["trip_id"].tolist()
    [0]
    """
    df, datetime_col, uid_col = _trajectory_cells(
        traj,
        resolution,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        presorted=presorted,
    )
    if len(df) == 0:
        return _empty_trajectory_trips(traj, df, uid_col)
    origins, destinations, source_idx, destination_idx = _pair_locations(df, uid_col, drop_self_loops)
    if origins.size == 0:
        return _empty_trajectory_trips(traj, df, uid_col)

    timestamps = df.get_column(datetime_col).to_numpy()
    columns = {
        "trip_id": np.arange(origins.size, dtype=np.int64),
        "started_at": timestamps[source_idx],
        "finished_at": timestamps[destination_idx],
        "origin_location_id": origins,
        "destination_location_id": destinations,
    }
    return _trips_frame(traj, df, uid_col, columns, source_idx)


def _trips_frame(
    traj: IntoDataFrame | BaseDataFrame,
    df: nw.DataFrame,
    uid_col: str | None,
    columns: dict[str, np.ndarray],
    rows: np.ndarray,
) -> Trips:
    """Build `Trips` from ``columns``, led by the user of each trip's first point, ``df`` row ``rows``.

    ``traj`` is the input the user ids get their type from.
    """
    from fastmob.core.trips_dataframe import Trips

    trips = nw.from_dict(columns, backend=df.implementation)
    if uid_col is not None:
        # Taken in the backend: converting a column of strings to Arrow and back costs more than the trips.
        trips = trips.with_columns(df.get_column(uid_col)[rows].alias(uid_col)).select(uid_col, *columns)
    native = _restore_ids(trips.to_native(), _from_native(unwrap_native(traj)), uid_col)
    return Trips(native, uid_col=uid_col)


def _empty_trajectory_trips(traj: IntoDataFrame | BaseDataFrame, df: nw.DataFrame, uid_col: str | None) -> Trips:
    """Return `Trips` with the columns of `trajectory_to_trips` and no row, in the backend of ``df``."""
    columns = {
        "trip_id": np.array([], dtype=np.int64),
        "started_at": np.array([], dtype="datetime64[us]"),
        "finished_at": np.array([], dtype="datetime64[us]"),
        "origin_location_id": np.array([], dtype=np.uint64),
        "destination_location_id": np.array([], dtype=np.uint64),
    }
    return _trips_frame(traj, df, uid_col, columns, np.array([], dtype=np.int64))


trajectory_to_od.__module__ = "fastmob.preprocessing"
trajectory_to_trips.__module__ = "fastmob.preprocessing"
