"""Rail networks from Overture rail segments."""

from __future__ import annotations

import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from fastmob.constants import DEFAULT_RAIL_CLASSES, DEFAULT_RAIL_SPEED_KMH_BY_CLASS

from ._overture import _fetch_pieces, _require_duckdb
from ._tables import _GraphTables

logger = logging.getLogger(__name__)


def fetch_rail_network(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    overture_release: str,
    classes: list[str] | None = None,
    speed_kmh_by_class: dict[str, float] | None = None,
    default_speed_kmh: float = 35.0,
) -> tuple[pa.Table, pa.Table]:
    """Fetch rail segments from Overture Maps and build a bidirectional rail graph.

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
    classes : list of str, optional
        Overture rail classes to keep (default: ``fastmob.constants.DEFAULT_RAIL_CLASSES``: subway, tram, light rail,
        monorail and standard gauge).
    speed_kmh_by_class : dict of str to float, optional
        Speed in km/h for each class, used to compute travel times.
    default_speed_kmh : float, optional
        Speed for a class not in ``speed_kmh_by_class``. Default 35.

    Returns
    -------
    (nodes, edges) : tuple of pyarrow.Table
        Same columns as ``fetch_road_network``; every segment appears in both directions. Rail and road graphs are
        separate and not connected.

    Raises
    ------
    ImportError
        If DuckDB is not installed.

    Examples
    --------
    >>> from fastmob.network import fetch_rail_network
    >>> nodes, edges = fetch_rail_network(2.34, 48.85, 2.36, 48.87, "2026-10-21.0")  # doctest: +SKIP
    """
    duckdb = _require_duckdb()

    rail_classes = classes or DEFAULT_RAIL_CLASSES
    speed_by_class = speed_kmh_by_class or DEFAULT_RAIL_SPEED_KMH_BY_CLASS
    logger.info("Fetching Overture Maps %s rail segments ...", overture_release)
    pieces = _fetch_pieces(
        duckdb, overture_release, "rail", rail_classes, (min_lon, min_lat, max_lon, max_lat), road_fields=False
    )

    logger.info("Fetched %d rail segment pieces; deriving weights ...", pieces.num_rows)
    graph = _GraphTables()
    for row in pieces.to_pylist():
        speed_kmh = float(speed_by_class.get(row["segment_class"], default_speed_kmh))
        if speed_kmh > 0:
            graph.add_piece(row, speed_kmh, speed_kmh / 3.6, "both")
    return graph.to_arrow()


def build_rail_graph(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    overture_release: str,
    nodes_output: str,
    edges_output: str,
    classes: list[str] | None = None,
    speed_kmh_by_class: dict[str, float] | None = None,
    default_speed_kmh: float = 35.0,
) -> tuple[pa.Table, pa.Table]:
    """Load a saved rail graph from disk, or fetch it from Overture Maps and save it.

    Arguments are those of ``fetch_rail_network`` plus the two output paths. If both files exist they are read
    (no download); otherwise the graph is fetched and written there as Parquet.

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
        Parquet file of the graph edges.
    classes : list of str, optional
        As in ``fetch_rail_network``.
    speed_kmh_by_class : dict of str to float, optional
        As in ``fetch_rail_network``.
    default_speed_kmh : float, optional
        As in ``fetch_rail_network``.

    Returns
    -------
    (nodes, edges) : tuple of pyarrow.Table
        As returned by ``fetch_rail_network``.

    Examples
    --------
    >>> from fastmob.network import build_rail_graph
    >>> nodes, edges = build_rail_graph(  # doctest: +SKIP
    ...     2.34, 48.85, 2.36, 48.87, "2026-10-21.0", "nodes.parquet", "edges.parquet"
    ... )
    """
    if Path(nodes_output).exists() and Path(edges_output).exists():
        logger.info("Loading cached rail graph from %s / %s ...", nodes_output, edges_output)
        return pq.read_table(nodes_output), pq.read_table(edges_output)

    nodes_df, edges_df = fetch_rail_network(
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        overture_release,
        classes,
        speed_kmh_by_class,
        default_speed_kmh,
    )
    Path(nodes_output).parent.mkdir(parents=True, exist_ok=True)
    Path(edges_output).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(nodes_df, nodes_output)
    pq.write_table(edges_df, edges_output)
    logger.info(
        "Saved rail graph: %d nodes, %d directed edges -> %s, %s",
        nodes_df.num_rows,
        edges_df.num_rows,
        nodes_output,
        edges_output,
    )
    return nodes_df, edges_df
