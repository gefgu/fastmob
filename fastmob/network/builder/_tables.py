"""Collect segment pieces into the node and edge tables of a routable graph."""

from __future__ import annotations

from typing import Literal, NamedTuple, TypedDict

import pyarrow as pa

# The directions a segment piece can be travelled, seen from its first connector.
_Direction = Literal["both", "forward", "backward"]

_NODES_SCHEMA = pa.schema(
    [
        ("node_idx", pa.int64()),
        ("connector_id", pa.string()),
        ("lat", pa.float64()),
        ("lng", pa.float64()),
    ]
)
_EDGES_SCHEMA = pa.schema(
    [
        ("from_node", pa.int64()),
        ("to_node", pa.int64()),
        ("length_m", pa.float64()),
        ("speed_kmh", pa.float64()),
        ("weight_ds", pa.int64()),
        ("class", pa.string()),
        ("segment_id", pa.string()),
        ("name", pa.string()),
    ]
)

# A piece with no measurable length still gets this many metres, so that it has a travel time.
_MIN_LENGTH_M = 0.1


class _Piece(TypedDict):
    """One row of `_fetch_pieces`: the part of a segment between two consecutive connectors."""

    segment_id: str
    name: str | None
    segment_class: str
    from_connector: str
    from_at: float
    to_connector: str
    to_at: float
    from_lat: float
    from_lng: float
    to_lat: float
    to_lng: float
    length_m: float | None


class _Edge(NamedTuple):
    """One directed edge, with its endpoints still named by connector id."""

    from_connector: str
    to_connector: str
    length_m: float
    speed_kmh: float
    weight_ds: int
    road_class: str
    segment_id: str
    name: str | None


class _GraphTables:
    """The edges of a graph being built, and the coordinates of the connectors they use.

    Examples
    --------
    >>> graph = _GraphTables()
    >>> piece = {
    ...     "from_connector": "b", "from_lat": 0.0, "from_lng": 0.001, "to_connector": "a", "to_lat": 0.0,
    ...     "to_lng": 0.0, "length_m": 100.0, "segment_class": "tram", "segment_id": "s", "name": None,
    ... }
    >>> graph.add_piece(piece, speed_kmh=36.0, speed_mps=10.0, direction="both")
    >>> nodes, edges = graph.to_arrow()
    >>> nodes.column("connector_id").to_pylist()
    ['a', 'b']
    >>> edges.column("from_node").to_pylist(), edges.column("weight_ds").to_pylist()
    ([1, 0], [100, 100])
    """

    def __init__(self) -> None:
        self.node_coords: dict[str, tuple[float, float]] = {}
        self.edges: list[_Edge] = []

    def add_piece(self, row: _Piece, speed_kmh: float, speed_mps: float, direction: _Direction) -> None:
        """Add one segment piece as one or two directed edges.

        1. Take the length measured along the segment, or a tiny one when there is none.
        2. Weight the edge by its travel time in deciseconds, at least 1.
        3. Keep the coordinates of both connectors.

        Parameters
        ----------
        row : _Piece
            One row of `_fetch_pieces`.
        speed_kmh : float
            Speed stored on the edge.
        speed_mps : float
            Speed used for the travel time.
        direction : {"both", "forward", "backward"}
            Which directed edges to add.
        """
        length_m = float(row["length_m"]) if row["length_m"] and row["length_m"] > 0 else _MIN_LENGTH_M
        weight_ds = max(1, round(length_m / speed_mps * 10))
        start, end = row["from_connector"], row["to_connector"]
        self.node_coords[start] = (row["from_lat"], row["from_lng"])
        self.node_coords[end] = (row["to_lat"], row["to_lng"])
        rest = (length_m, speed_kmh, weight_ds, row["segment_class"], row["segment_id"], row["name"])
        if direction in ("both", "forward"):
            self.edges.append(_Edge(start, end, *rest))
        if direction in ("both", "backward"):
            self.edges.append(_Edge(end, start, *rest))

    def to_arrow(self) -> tuple[pa.Table, pa.Table]:
        """Build the node and edge tables, numbering the connectors densely in the order of their ids.

        Returns
        -------
        nodes_df : pyarrow.Table
            ``node_idx``, ``connector_id``, ``lat``, ``lng``.
        edges_df : pyarrow.Table
            ``from_node``, ``to_node``, ``length_m``, ``speed_kmh``, ``weight_ds``, ``class``, ``segment_id``, ``name``.
        """
        connector_ids = sorted(self.node_coords)
        node_of = {connector: i for i, connector in enumerate(connector_ids)}
        nodes_df = pa.table(
            {
                "node_idx": range(len(connector_ids)),
                "connector_id": connector_ids,
                "lat": (self.node_coords[c][0] for c in connector_ids),
                "lng": (self.node_coords[c][1] for c in connector_ids),
            },
            schema=_NODES_SCHEMA,
        )
        edges_df = pa.table(
            {
                "from_node": (node_of[e.from_connector] for e in self.edges),
                "to_node": (node_of[e.to_connector] for e in self.edges),
                "length_m": (e.length_m for e in self.edges),
                "speed_kmh": (e.speed_kmh for e in self.edges),
                "weight_ds": (e.weight_ds for e in self.edges),
                "class": (e.road_class for e in self.edges),
                "segment_id": (e.segment_id for e in self.edges),
                "name": (e.name for e in self.edges),
            },
            schema=_EDGES_SCHEMA,
        )
        return nodes_df, edges_df
