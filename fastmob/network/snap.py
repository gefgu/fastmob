"""Attach points to the nearest node of a road or rail graph."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.utils._common import _as_arrow, _coordinate_arrow

from ._nearest import nearest_candidate

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


def snap_locations_to_graph(
    tessellation_df: IntoDataFrame,
    nodes_df: IntoDataFrame,
    max_distance_m: float,
    lat_col: str = "lat",
    lng_col: str = "lng",
) -> pa.Array:
    """Find the nearest graph node of every location.

    1. Search the nearest node of each row by Haversine distance, in Rust. A row or node with a missing (null or NaN)
       coordinate matches nothing.
    2. Turn the matching node row into its ``node_idx``.
    3. Give ``-1`` to the rows with no node within ``max_distance_m``.

    Parameters
    ----------
    tessellation_df : DataFrame
        The locations to snap, in any eager backend (tiles, stops, GPS fixes, ...).
    nodes_df : DataFrame
        Graph nodes with ``node_idx``, ``lat`` and ``lng``, such as `RoadNetwork.nodes_df`.
    max_distance_m : float
        Longest distance to snap over, in metres.
    lat_col : str, optional
        Latitude column of ``tessellation_df``. Default ``"lat"``.
    lng_col : str, optional
        Longitude column of ``tessellation_df``. Default ``"lng"``.

    Returns
    -------
    pyarrow.Int64Array
        One node id per row of ``tessellation_df``, ``-1`` where there is none.

    Examples
    --------
    >>> import pyarrow as pa
    >>> from fastmob.network import snap_locations_to_graph
    >>> nodes = pa.table({"node_idx": [0, 1], "lat": [0.0, 0.0], "lng": [0.0, 0.001]})
    >>> places = pa.table({"lat": [0.0, 1.0], "lng": [0.0009, 1.0]})
    >>> snap_locations_to_graph(places, nodes, max_distance_m=100.0).to_pylist()
    [1, -1]
    """
    nodes = nw.from_native(nodes_df, eager_only=True)
    tess = nw.from_native(tessellation_df, eager_only=True)
    if len(tess) == 0:
        return pa.array([], type=pa.int64())
    if len(nodes) == 0:
        return pa.array([-1] * len(tess), type=pa.int64())

    rows, _ = nearest_candidate(
        _coordinate_arrow(tess, lat_col),
        _coordinate_arrow(tess, lng_col),
        _coordinate_arrow(nodes, "lat"),
        _coordinate_arrow(nodes, "lng"),
        max_distance_m,
    )
    # The kernel returns row positions in `nodes`, which need not be sorted by node id.
    node_ids = pc.take(_as_arrow(nodes.get_column("node_idx")), rows)
    return pc.fill_null(pc.cast(node_ids, pa.int64()), -1)
