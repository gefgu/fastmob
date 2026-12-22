"""Trajectory map matching over a prepared `RoadNetwork`.

The matching itself runs in Rust (``fastmob-py/src/network/map_match.rs``). Roads are taken as straight lines
between their end nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.core.base import unwrap_native
from fastmob.network.road_graph import RoadNetwork
from fastmob.utils._common import _decoded_arrow, _detect_trajectory_columns
from fastmob.utils._user_ranges import _build_user_ranges_auto

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame

# Numeric times above this are read as milliseconds: in seconds it is the year 2286.
_MILLISECONDS_ABOVE = 10_000_000_000

_MATCH_COLUMNS = (
    "matched_edge_from",
    "matched_edge_to",
    "matched_fraction",
    "matched_lat",
    "matched_lng",
    "distance_to_road_m",
    "match_status",
    "match_score",
)


def _number_or_none(value: object) -> float | None:
    """Read a value as a float, or None when it is not a number (for example a date string)."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _epoch_seconds(times: pa.Array) -> pa.Array:
    """Return the time of each fix in seconds, null where there is none.

    1. A timestamp column becomes seconds since the epoch, with microsecond precision. A naive timestamp is read
       as UTC.
    2. Any other column is read as numbers; magnitudes above ``_MILLISECONDS_ABOVE`` are milliseconds.
       Values that are not numbers, such as date strings, give null.

    Parameters
    ----------
    times : pyarrow.Array
        The datetime column.

    Returns
    -------
    pyarrow.Array
        ``float64`` seconds.

    Examples
    --------
    >>> import pyarrow as pa
    >>> _epoch_seconds(pa.array([1_500, None], pa.timestamp("ms"))).to_pylist()
    [1.5, None]
    >>> _epoch_seconds(pa.array([60, 1_700_000_000_000])).to_pylist()
    [60.0, 1700000000.0]
    """
    kind = times.type
    if pa.types.is_timestamp(kind):
        microseconds = times.cast(pa.timestamp("us", tz=kind.tz), safe=False).cast(pa.int64())
        return pc.divide(microseconds.cast(pa.float64(), safe=False), 1e6)
    if pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_decimal(kind):
        numbers = times.cast(pa.float64(), safe=False)
    else:
        numbers = pa.array([_number_or_none(value) for value in times.to_pylist()], pa.float64())
    return pc.if_else(pc.greater(pc.abs(numbers), _MILLISECONDS_ABOVE), pc.divide(numbers, 1000.0), numbers)


def match_trajectory(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    network: RoadNetwork,
    uid_col: str | None = None,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    candidate_radius_m: float = 75.0,
    max_candidates: int = 8,
    gps_sigma_m: float = 20.0,
    gap_seconds: float = 1800.0,
    max_transition_speed_kmh: float = 180.0,
) -> pa.Table:
    """Map-match a trajectory with a directed-edge HMM/Viterbi model.

    1. For every fix, take the nearest road segments within ``candidate_radius_m`` as candidates.
    2. Within each user, choose with Viterbi the chain of candidates that are close to the fixes and linked by
       short routes. Fixes are taken in input order, so sort by time first.
    3. Start a new chain after a time gap, a time that does not increase, a fix without candidates, or a move
       that no route allows.

    Users are matched in parallel in Rust; set the ``RAYON_NUM_THREADS`` environment variable to limit threads.

    Parameters
    ----------
    traj : DataFrame
        Trajectory table (any eager dataframe) with latitude, longitude and datetime columns, and optionally a user
        column. The datetime column holds timestamps (naive ones are read as UTC) or numbers (seconds, or
        milliseconds above 1e10). Date strings are not parsed: such fixes are matched one by one.
    network : RoadNetwork
        A prepared road network (see `RoadNetwork.build`).
    uid_col : str, optional
        User column; auto-detected when None. Without one, all fixes belong to one user.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    candidate_radius_m : float, optional
        Segments within this distance (metres) of a fix are candidates. Default 75.
    max_candidates : int, optional
        Most candidate segments kept per fix, nearest first. Default 8.
    gps_sigma_m : float, optional
        Assumed standard deviation of the GPS error, in metres: larger values trust the fix less and the route
        more. Default 20.
    gap_seconds : float, optional
        A time gap longer than this between consecutive fixes starts a new chain. Default 1800 (30 minutes).
    max_transition_speed_kmh : float, optional
        A move that would need a higher speed than this between consecutive fixes is not allowed. Default 180.

    Returns
    -------
    pyarrow.Table
        The input columns, in the input row order, plus:

        - ``matched_edge_from`` and ``matched_edge_to``: node indexes of the matched segment.
        - ``matched_fraction``: position along the segment, 0 to 1.
        - ``matched_lat`` and ``matched_lng``: the projected point.
        - ``distance_to_road_m``: distance from the fix to that point.
        - ``match_status``: ``"gap_start"`` for the first fix of a chain, ``"matched"`` for the others, or
          ``"unmatched"`` (with nulls in the other columns) when no segment is close enough.
        - ``match_score``: how clearly the best candidate of the fix beats the second, from 0.5 (a tie) to 1.

    Raises
    ------
    ValueError
        If a required column is missing, ``max_candidates`` is negative or ``gps_sigma_m`` is not positive.

    Examples
    --------
    >>> import pyarrow as pa
    >>> from fastmob.network import RoadNetwork, match_trajectory
    >>> nodes = pa.table({"node_idx": [0, 1], "lat": [0.0, 0.0], "lng": [0.0, 0.001]})
    >>> edges = pa.table({"from_node": [0], "to_node": [1], "weight_ds": [100], "length_m": [111.0]})
    >>> traj = pa.table({"datetime": [0, 30], "lat": [0.0001, 1.0], "lng": [0.0005, 0.0]})
    >>> matched = match_trajectory(traj, network=RoadNetwork.build(edges, nodes))
    >>> matched.column("match_status").to_pylist()
    ['gap_start', 'unmatched']
    >>> matched.column("matched_fraction").to_pylist()
    [0.5, None]
    """
    from fastmob._core import match_trajectories

    if max_candidates < 0:
        raise ValueError("max_candidates must not be negative")
    if not gps_sigma_m > 0:
        raise ValueError("gps_sigma_m must be positive")
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col, source=traj
    )
    table = df.to_arrow()

    def column(source: pa.Table, name: str, kind: pa.DataType | None = None) -> pa.Array:
        values = _decoded_arrow(source.column(name))  # the grouping helpers cannot read categoricals
        return values if kind is None else values.cast(kind, safe=False)

    uid_values = None if uid_col is None else column(table, uid_col)
    # No timestamps: a user's fixes are matched in the order they are given.
    _, indices, ends = _build_user_ranges_auto(table.num_rows, uid_values)

    edges, nodes = network.edges_df, network.nodes_df
    matched = match_trajectories(
        network._handle,
        column(edges, "from_node"),
        column(edges, "to_node"),
        column(edges, "length_m"),
        column(nodes, "node_idx", pa.int64()),
        column(nodes, "lat"),
        column(nodes, "lng"),
        column(table, lat_col, pa.float64()),
        column(table, lng_col, pa.float64()),
        _epoch_seconds(column(table, datetime_col)),
        indices,
        ends,
        candidate_radius_m,
        max_candidates,
        gps_sigma_m,
        gap_seconds,
        max_transition_speed_kmh / 3.6,
    )

    columns = {name: table.column(name) for name in table.column_names}
    columns.update(zip(_MATCH_COLUMNS, (pa.array(values) for values in matched)))
    return pa.table(columns)
