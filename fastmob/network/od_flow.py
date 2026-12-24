"""Add origin-destination flows onto the roads they use."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc

from fastmob.network.road_graph import RoadNetwork

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def od_desire_lines(
    road_network: RoadNetwork,
    from_nodes: ArrayLike,
    to_nodes: ArrayLike,
    flows: ArrayLike,
) -> tuple[pa.Table, float]:
    """Sum origin-destination flows edge by edge along their routes.

    1. Route every pair along the fastest path.
    2. Add the pair's flow to each edge of that path, so that pairs sharing a road add up on it.
    3. Look up the coordinates of both ends of every used edge.

    This is what ``overline`` does in the R package stplanr.

    Parameters
    ----------
    road_network : RoadNetwork
        A prepared network (see `RoadNetwork.build`).
    from_nodes : array-like of int
        Origin node id of each pair, for example from `snap_locations_to_graph`. Negative means unsnapped.
    to_nodes : array-like of int
        Destination node id of each pair.
    flows : array-like of float
        Flow of each pair, for example a number of trips.

    Returns
    -------
    edges_df : pyarrow.Table
        One row per edge used by at least one route, largest flow first: ``edge_from``, ``edge_to``, ``from_lat``,
        ``from_lng``, ``to_lat``, ``to_lng``, ``total_flow``.
    dropped_flow : float
        Total flow of the pairs without a route (unsnapped, or in separate parts of the graph).

    Examples
    --------
    >>> import pyarrow as pa
    >>> from fastmob.network import RoadNetwork, od_desire_lines
    >>> nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
    >>> edges = pa.table(
    ...     {"from_node": [0, 1], "to_node": [1, 2], "weight_ds": [100, 100], "length_m": [111.0, 111.0]}
    ... )
    >>> lines, dropped = od_desire_lines(RoadNetwork.build(edges, nodes), [0, 1, -1], [2, 2, 2], [5.0, 3.0, 1.0])
    >>> lines.select(["edge_from", "edge_to", "total_flow"]).to_pylist()[0]
    {'edge_from': 1, 'edge_to': 2, 'total_flow': 8.0}
    >>> dropped
    1.0
    """
    edge_from, edge_to, total_flow, dropped_flow = road_network._handle.route_edge_flows(
        road_network._node_ids(from_nodes, "from_nodes"),
        road_network._node_ids(to_nodes, "to_nodes"),
        pa.array(flows, type=pa.float64()),
    )
    edge_from, edge_to, total_flow = pa.array(edge_from), pa.array(edge_to), pa.array(total_flow)

    # `nodes_df` is sorted by the dense `node_idx`, so row `i` is node `i`.
    lat_by_node = road_network.nodes_df.column("lat")
    lng_by_node = road_network.nodes_df.column("lng")
    edges_df = pa.table(
        {
            "edge_from": edge_from,
            "edge_to": edge_to,
            "from_lat": pc.take(lat_by_node, edge_from),
            "from_lng": pc.take(lng_by_node, edge_from),
            "to_lat": pc.take(lat_by_node, edge_to),
            "to_lng": pc.take(lng_by_node, edge_to),
            "total_flow": total_flow,
        }
    )
    return edges_df, float(dropped_flow)
