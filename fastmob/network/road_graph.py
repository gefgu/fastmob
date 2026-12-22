"""A road or rail graph prepared for fast routing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.utils._common import _as_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame
    from numpy.typing import ArrayLike

    from fastmob._core import RoadNetworkHandle


class RoadNetwork:
    """A road (or rail) network, prepared once and queried many times.

    Preparing builds a contraction hierarchy: shortcuts that make each later route query fast. Make one with
    `RoadNetwork.build`, not with the constructor.

    The routes are the fastest ones (least travel time at the edge speeds).

    Attributes
    ----------
    nodes_df : pyarrow.Table
        The nodes, sorted by ``node_idx``. Snap points to them with `snap_locations_to_graph`.
    edges_df : pyarrow.Table
        The directed edges.
    """

    def __init__(self, nodes_df: pa.Table, edges_df: pa.Table, handle: RoadNetworkHandle) -> None:
        self.nodes_df = nodes_df
        self.edges_df = edges_df
        self._handle = handle

    @classmethod
    def build(cls, edges_df: IntoDataFrame, nodes_df: IntoDataFrame) -> RoadNetwork:
        """Prepare a network from its edges and nodes.

        1. Sort the nodes by ``node_idx``, so that row ``i`` is node ``i``.
        2. Build the contraction hierarchy in Rust. This is the slow step.

        Parameters
        ----------
        edges_df : DataFrame
            One row per directed edge, in any eager backend:

            - ``from_node``, ``to_node``: ``int64`` node ids.
            - ``weight_ds``: ``int64`` travel time in deciseconds.
            - ``length_m``: ``float64`` length in metres.

            `fetch_road_network` and `fetch_rail_network` return this shape.
        nodes_df : DataFrame
            One row per node: ``node_idx`` (0, 1, 2, ...), ``lat`` and ``lng`` in degrees.

        Returns
        -------
        RoadNetwork
            The prepared network.

        Examples
        --------
        >>> import pyarrow as pa
        >>> from fastmob.network import RoadNetwork
        >>> nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
        >>> edges = pa.table(
        ...     {"from_node": [0, 1], "to_node": [1, 2], "weight_ds": [100, 100], "length_m": [111.0, 111.0]}
        ... )
        >>> RoadNetwork.build(edges, nodes).nodes_df.num_rows
        3
        """
        from fastmob._core import RoadNetworkHandle

        nodes_sorted = nw.from_native(nodes_df, eager_only=True).sort("node_idx")
        edges = nw.from_native(edges_df, eager_only=True)
        handle = RoadNetworkHandle(
            _as_arrow(edges.get_column("from_node")),
            _as_arrow(edges.get_column("to_node")),
            _as_arrow(edges.get_column("weight_ds")),
            _as_arrow(edges.get_column("length_m")),
            _as_arrow(nodes_sorted.get_column("lat")),
            _as_arrow(nodes_sorted.get_column("lng")),
        )
        return cls(nodes_sorted.to_arrow(), edges.to_arrow(), handle)

    def _node_ids(self, values: ArrayLike, name: str) -> pa.Array:
        """Return node ids as ``int64``, raising a ValueError for an id the network does not have.

        A negative id stands for an unsnapped point and is kept. The kernels abort on an id past the last node.

        Examples
        --------
        >>> ids = network._node_ids([0, -1], "from_nodes")  # doctest: +SKIP
        """
        ids = pa.array(values, type=pa.int64())
        largest = pc.max(ids).as_py()
        if largest is not None and largest >= self.nodes_df.num_rows:
            raise ValueError(
                f"{name} contains node id {largest}, but the network has nodes 0 to {self.nodes_df.num_rows - 1}."
            )
        return ids

    def batch_distances(self, from_nodes: ArrayLike, to_nodes: ArrayLike) -> tuple[pa.Array, pa.Array]:
        """Measure the route length between many pairs of nodes.

        The length is that of the fastest route, which is not always the shortest one.

        Parameters
        ----------
        from_nodes : array-like of int
            Origin node ids. A negative id means an unsnapped point.
        to_nodes : array-like of int
            Destination node ids, one per origin.

        Returns
        -------
        distances_m : pyarrow.Array
            Route length in metres for each pair.
        connected : pyarrow.Array
            False where there is no route: an unsnapped id, or nodes in separate parts of the graph. The
            distance is then 0; use the straight-line distance instead.

        Examples
        --------
        >>> import pyarrow as pa
        >>> from fastmob.network import RoadNetwork
        >>> nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
        >>> edges = pa.table(
        ...     {"from_node": [0, 1], "to_node": [1, 2], "weight_ds": [100, 100], "length_m": [111.0, 111.0]}
        ... )
        >>> distances, connected = RoadNetwork.build(edges, nodes).batch_distances([0, 2], [2, 0])
        >>> distances.to_pylist(), connected.to_pylist()
        ([222.0, 0.0], [True, False])
        """
        distances, connected = self._handle.batch_distances(
            self._node_ids(from_nodes, "from_nodes"), self._node_ids(to_nodes, "to_nodes")
        )
        return pa.array(distances), pa.array(connected)

    def batch_routes(self, from_nodes: ArrayLike, to_nodes: ArrayLike, max_waypoints: int = 50) -> pa.Table:
        """Trace the route between many pairs of nodes.

        1. Route every pair in Rust.
        2. Thin each route to at most ``max_waypoints`` points, keeping the first and last.
        3. Return all routes in one table, one row per point.

        Parameters
        ----------
        from_nodes : array-like of int
            Origin node ids. A negative id means an unsnapped point.
        to_nodes : array-like of int
            Destination node ids, one per origin.
        max_waypoints : int, optional
            Most points per route. Pass a large number to get every node. Default 50.

        Returns
        -------
        pyarrow.Table
            - ``query_id``: index of the pair in ``from_nodes``.
            - ``lat``, ``lng``: the point.
            - ``cum_weight_ds``: travel time from the start of the route, in deciseconds.

            A pair without a route has no rows; `batch_distances` says which pairs those are.

        Examples
        --------
        >>> import pyarrow as pa
        >>> from fastmob.network import RoadNetwork
        >>> nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
        >>> edges = pa.table(
        ...     {"from_node": [0, 1], "to_node": [1, 2], "weight_ds": [100, 100], "length_m": [111.0, 111.0]}
        ... )
        >>> routes = RoadNetwork.build(edges, nodes).batch_routes([0, 2], [2, 0])
        >>> routes.column("query_id").to_pylist(), routes.column("cum_weight_ds").to_pylist()
        ([0, 0, 0], [0, 100, 200])
        """
        lats, lngs, cum_weight_ds, _connected, starts, ends = self._handle.batch_routes(
            self._node_ids(from_nodes, "from_nodes"), self._node_ids(to_nodes, "to_nodes"), max_waypoints
        )
        lats, lngs, cum_weight_ds = pa.array(lats), pa.array(lngs), pa.array(cum_weight_ds)
        starts, ends = pa.array(starts), pa.array(ends)
        counts = pc.subtract(ends, starts).to_pylist()
        query_id = pa.array([query for query, count in enumerate(counts) for _ in range(count)], type=pa.int64())
        return pa.table(
            {
                "query_id": query_id,
                "lat": lats,
                "lng": lngs,
                "cum_weight_ds": cum_weight_ds,
            }
        )
