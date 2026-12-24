"""Car and pedestrian networks from Overture road segments."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import pyarrow as pa

from fastmob.constants import (
    CAR_SPEED_FACTOR,
    DEFAULT_SPEED_KMH_BY_CLASS,
    DEFAULT_WALK_SPEED_KMH,
    DRIVABLE_CLASSES,
    WALKABLE_CLASSES,
)

from ._access import _AccessRestriction, _direction_for_pair, _speed_kmh_for_pair, _SpeedLimit, _walk_direction
from ._cache import _read_cached_graph, _write_cached_graph
from ._overture import _fetch_pieces, _require_duckdb
from ._tables import _GraphTables, _Piece

logger = logging.getLogger(__name__)

# Raise it when the graph built from the same request changes, so that saved graphs are rebuilt.
_ROAD_CACHE_VERSION = 1


class _RoadPiece(_Piece):
    """A road piece, with the Overture rules of its segment."""

    speed_limits: list[_SpeedLimit] | None
    access_restrictions: list[_AccessRestriction] | None


def _add_road_piece(graph: _GraphTables, row: _RoadPiece, walk: bool, directed: bool, speeds: dict[str, float]) -> None:
    """Add one road piece to the graph if it can be used.

    1. Walking: the access restrictions give the direction, and the class gives a walking speed.
    2. Driving: the speed limit (or class default) and the car restrictions; travel is at a fraction of the limit.
    3. Ignore one-way rules unless ``directed``, and skip closed pieces and speeds of 0 or less.

    Parameters
    ----------
    graph : _GraphTables
        Graph to add to.
    row : _RoadPiece
        One row of `_fetch_pieces` with ``road_fields``.
    walk : bool
        Whether the graph is for pedestrians.
    directed : bool
        Whether to honour one-way restrictions.
    speeds : dict of str to float
        Speeds by class: the walking overrides, or the full table of driving defaults.

    Examples
    --------
    >>> graph = _GraphTables()
    >>> piece = {
    ...     "segment_class": "primary", "speed_limits": None, "access_restrictions": None, "from_at": 0.0,
    ...     "to_at": 1.0, "length_m": 100.0, "segment_id": "s", "name": None, "from_connector": "a",
    ...     "from_lat": 0.0, "from_lng": 0.0, "to_connector": "b", "to_lat": 0.0, "to_lng": 0.001,
    ... }
    >>> _add_road_piece(graph, piece, walk=False, directed=True, speeds={"primary": 45.0})
    >>> [(e.from_connector, e.speed_kmh, e.weight_ds) for e in graph.edges]
    [('a', 45.0, 100), ('b', 45.0, 100)]
    """
    road_class = row["segment_class"]
    if walk:
        direction = _walk_direction(row["access_restrictions"], row["from_at"], row["to_at"])
        speed_kmh = float(speeds.get(road_class, DEFAULT_WALK_SPEED_KMH))
        speed_mps = speed_kmh / 3.6
    else:
        speed_kmh = _speed_kmh_for_pair(
            row["speed_limits"], road_class, row["from_at"], row["to_at"], default_by_class=speeds
        )
        direction = _direction_for_pair(row["access_restrictions"])
        speed_mps = (speed_kmh * CAR_SPEED_FACTOR) / 3.6
    if direction is None or speed_kmh <= 0:
        return
    graph.add_piece(row, speed_kmh, speed_mps, direction if directed else "both")


def fetch_road_network(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    overture_release: str,
    mode: Literal["drive", "walk"] = "drive",
    classes: list[str] | None = None,
    speed_kmh_by_class: dict[str, float] | None = None,
    directed: bool | None = None,
) -> tuple[pa.Table, pa.Table]:
    """Fetch and build a routable graph from Overture road segments, for cars or for pedestrians.

    With ``mode="drive"`` (default) the graph is for cars: the drivable classes, travel time at 80% of the speed
    limit (or of the class speed when the segment has none) and one-way streets honoured. With ``mode="walk"``
    it is for pedestrians: footways, steps, paths and pedestrian streets plus the streets that can be walked
    (not motorways or trunk roads), edges usable both ways at a fixed walking speed of 5.04 km/h (1.4 m/s), leaving out
    pieces where access is denied to pedestrians (an explicit foot allowance, as on pedestrian-only streets, wins).

    Parameters
    ----------
    min_lon : float
        Western edge of the bounding box, in decimal degrees.
    min_lat : float
        Southern edge of the bounding box, in decimal degrees.
    max_lon : float
        Eastern edge of the bounding box, in decimal degrees.
    max_lat : float
        Northern edge of the bounding box, in decimal degrees.
    overture_release : str
        Overture Maps release to read, as listed in the public bucket, for
        example ``"2025-06-25.0"``. Overture removes old releases.
    mode : {"drive", "walk"}, optional
        The kind of network. Default ``"drive"``.
    classes : list of str, optional
        Overture road classes to keep. Default: the drivable classes for ``"drive"``, the walkable classes
        (``fastmob.constants.WALKABLE_CLASSES``) for ``"walk"``.
    speed_kmh_by_class : dict of str to float, optional
        Speed in km/h for each class, which overrides the default. For ``"drive"`` it applies to segments that have
        no speed limit; for ``"walk"`` it replaces the walking speed of that class.
    directed : bool, optional
        Whether one-way (heading) restrictions are honoured: those that apply to cars for ``"drive"`` and those that
        name pedestrians (``foot`` or ``pedestrian``) for ``"walk"``; a heading restriction that names no mode is
        treated as a car one-way and ignored when walking. Default ``True`` for ``"drive"`` and ``False`` for ``"walk"``;
        ``False`` makes every edge usable in both directions.

    Returns
    -------
    nodes_df : pyarrow.Table
        ``node_idx`` (dense, 0-based), ``connector_id``, ``lat``, ``lng``.
    edges_df : pyarrow.Table
        ``from_node``, ``to_node``, ``length_m``, ``speed_kmh``, ``weight_ds``, ``class``, ``segment_id`` (the
        Overture segment the edge belongs to) and ``name`` (its primary street name, null when it has none). An
        edge is the piece of a segment between two connectors; ``length_m`` is measured along the street, so
        curved pieces are not shortened to the straight line. ``RoadNetwork.build`` ignores the extra columns.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"drive"`` or ``"walk"``, or ``classes`` is empty.
    ImportError
        If DuckDB is not installed.

    Examples
    --------
    >>> from fastmob.network import RoadNetwork, fetch_road_network
    >>> nodes, edges = fetch_road_network(2.34, 48.85, 2.36, 48.87, "2026-10-21.0")  # doctest: +SKIP
    >>> network = RoadNetwork.build(edges, nodes)  # doctest: +SKIP
    """
    if mode not in ("drive", "walk"):
        raise ValueError(f"mode must be 'drive' or 'walk', got {mode!r}")
    walk = mode == "walk"
    if directed is None:
        directed = not walk
    duckdb = _require_duckdb()

    road_classes = list(classes) if classes is not None else list(WALKABLE_CLASSES if walk else DRIVABLE_CLASSES)
    speeds = dict(speed_kmh_by_class or {})
    if not walk:
        speeds = {**DEFAULT_SPEED_KMH_BY_CLASS, **speeds}
    logger.info("Fetching Overture Maps %s road segments (%s) ...", overture_release, mode)
    pieces = _fetch_pieces(
        duckdb, overture_release, "road", road_classes, (min_lon, min_lat, max_lon, max_lat), road_fields=True
    )
    logger.info("Fetched %d road segment pieces; deriving speeds/direction ...", pieces.num_rows)

    graph = _GraphTables()
    for row in pieces.to_pylist():
        if row["from_at"] != row["to_at"]:
            _add_road_piece(graph, row, walk, directed, speeds)
    return graph.to_arrow()


def build_road_graph(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    overture_release: str,
    nodes_output: str,
    edges_output: str,
    mode: Literal["drive", "walk"] = "drive",
    classes: list[str] | None = None,
    speed_kmh_by_class: dict[str, float] | None = None,
    directed: bool | None = None,
) -> tuple[pa.Table, pa.Table]:
    """Load a saved road graph from disk, or fetch it from Overture Maps and save it.

    If both ``nodes_output`` and ``edges_output`` exist they are read (no download); otherwise the network is
    fetched with ``fetch_road_network`` and written there as Parquet.

    Parameters
    ----------
    min_lon : float
        Western edge of the bounding box, in decimal degrees (WGS 84).
    min_lat : float
        Southern edge of the bounding box.
    max_lon : float
        Eastern edge of the bounding box.
    max_lat : float
        Northern edge of the bounding box.
    overture_release : str
        Overture Maps release id, for example ``"2026-10-21.0"``. Old releases are removed from the public bucket,
        so choose a current one.
    nodes_output : str
        Parquet file of the graph nodes.
    edges_output : str
        Parquet file of the graph edges; a different path from ``nodes_output``.
    mode : {"drive", "walk"}, optional
        As in ``fetch_road_network``. Saved graphs are reused when their configuration matches. Older caches
        without configuration metadata are rebuilt.
    classes : list of str, optional
        As in ``fetch_road_network``.
    speed_kmh_by_class : dict of str to float, optional
        As in ``fetch_road_network``.
    directed : bool, optional
        As in ``fetch_road_network``.

    Returns
    -------
    (nodes, edges) : tuple of pyarrow.Table
        As returned by ``fetch_road_network``: nodes with ``node_idx``, ``connector_id``, ``lat``, ``lng``; edges with
        ``from_node``, ``to_node``, ``length_m``, ``speed_kmh``, ``weight_ds`` (travel time in deciseconds), ``class``,
        ``segment_id`` and ``name``.

    Raises
    ------
    ValueError
        If ``mode`` is invalid or the two output paths are the same.
    ImportError
        If the graph has to be fetched and DuckDB is not installed.

    Examples
    --------
    >>> from fastmob.network import build_road_graph
    >>> nodes, edges = build_road_graph(  # doctest: +SKIP
    ...     2.34, 48.85, 2.36, 48.87, "2026-10-21.0", "nodes.parquet", "edges.parquet"
    ... )
    """
    if mode not in ("drive", "walk"):
        raise ValueError(f"mode must be 'drive' or 'walk', got {mode!r}")
    paths = (Path(nodes_output), Path(edges_output))
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError("nodes_output and edges_output must be different paths")
    # Spell out every default, so that equivalent requests share a cache key.
    defaults = WALKABLE_CLASSES if mode == "walk" else DRIVABLE_CLASSES
    classes = sorted(set(defaults if classes is None else classes))
    speeds = {name: float(value) for name, value in (speed_kmh_by_class or {}).items()}
    directed = mode == "drive" if directed is None else directed
    bbox = [float(value) for value in (min_lon, min_lat, max_lon, max_lat)]
    config = {
        "version": _ROAD_CACHE_VERSION,
        "bbox": bbox,
        "overture_release": overture_release,
        "mode": mode,
        "classes": classes,
        "speed_kmh_by_class": speeds,
        "directed": directed,
    }
    key = json.dumps(config, sort_keys=True).encode()
    cached = _read_cached_graph(paths, key)
    if cached is not None:
        return cached

    nodes_df, edges_df = fetch_road_network(*bbox, overture_release, mode, classes, speeds, directed)
    _write_cached_graph((nodes_df, edges_df), paths, key)
    logger.info(
        "Saved road graph: %d nodes, %d directed edges -> %s, %s",
        nodes_df.num_rows,
        edges_df.num_rows,
        nodes_output,
        edges_output,
    )
    return nodes_df, edges_df
