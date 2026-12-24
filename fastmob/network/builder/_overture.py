"""Read Overture Maps transportation segments with DuckDB, one row per piece between two connectors."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import pyarrow as pa

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


def _require_duckdb() -> ModuleType:
    """Import DuckDB, which is not a fastmob dependency, or say how to install it."""
    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover - exercised only without duckdb installed
        raise ImportError(
            "fetching a road/rail network requires duckdb. Install it with `pip install duckdb`."
        ) from exc
    return duckdb


def _segment_source(overture_release: str) -> str:
    """The Parquet glob of the Overture transportation segments of a release (replaced by a local file in tests)."""
    return f"s3://overturemaps-us-west-2/release/{overture_release}/theme=transportation/type=segment/*"


def _fetch_pieces(
    duckdb: ModuleType,
    overture_release: str,
    subtype: str,
    classes: list[str],
    bbox: tuple[float, float, float, float],
    road_fields: bool,
) -> pa.Table:
    """Fetch the pieces of the segments between consecutive connectors.

    1. Check the class list and quote it for SQL.
    2. Run the query on a private connection, so that its ``SET`` statements do not leak into the default one.

    ``length_m`` is the length along the segment between the two connectors (the geometry cut at their ``at``
    fractions, measured on the spheroid), so a curved piece is not shortened to the straight line.

    Parameters
    ----------
    duckdb : module
        The DuckDB module from `_require_duckdb`.
    overture_release : str
        Overture Maps release to read.
    subtype : str
        ``"road"`` or ``"rail"``.
    classes : list of str
        Overture classes to keep.
    bbox : tuple of float
        ``(min_lon, min_lat, max_lon, max_lat)``; segments whose bounding box overlaps it are read.
    road_fields : bool
        Whether to read ``speed_limits`` and ``access_restrictions``.

    Returns
    -------
    pyarrow.Table
        ``segment_id``, ``name``, ``segment_class``, ``from_connector``, ``from_at``, ``to_connector``,
        ``to_at``, ``from_lat``, ``from_lng``, ``to_lat``, ``to_lng``, ``length_m``, and with ``road_fields``
        also ``speed_limits`` and ``access_restrictions``.

    Raises
    ------
    ValueError
        If ``classes`` is empty.

    Examples
    --------
    >>> pieces = _fetch_pieces(  # doctest: +SKIP
    ...     _require_duckdb(), "2026-10-21.0", "rail", ["tram"], (2.34, 48.85, 2.36, 48.87), road_fields=False
    ... )
    """
    if not classes:
        raise ValueError("classes must name at least one road class")
    class_list = ", ".join("'" + str(c).replace("'", "''") + "'" for c in classes)
    extra = "speed_limits, access_restrictions," if road_fields else ""
    carried = "o1.speed_limits, o1.access_restrictions," if road_fields else ""
    con = duckdb.connect()
    try:
        return _query_pieces(con, duckdb, overture_release, subtype, class_list, bbox, extra, carried)
    finally:
        con.close()


def _query_pieces(
    con: DuckDBPyConnection,
    duckdb: ModuleType,
    overture_release: str,
    subtype: str,
    class_list: str,
    bbox: tuple[float, float, float, float],
    extra: str,
    carried: str,
) -> pa.Table:
    """Run the piece query of `_fetch_pieces` on ``con``.

    1. Load the spatial extension and pick the axis order it expects.
    2. Keep the segments of the wanted subtype and classes that overlap the box, one row per connector.
    3. Pair each connector with the next one along its segment.
    4. Interpolate the two endpoints and measure the length between them.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Connection to run on.
    duckdb : module
        The DuckDB module, for its error type.
    overture_release : str
        Overture Maps release to read.
    subtype : str
        ``"road"`` or ``"rail"``.
    class_list : str
        Quoted, comma-separated classes, ready for SQL.
    bbox : tuple of float
        ``(min_lon, min_lat, max_lon, max_lat)``.
    extra : str
        Extra columns to select from the segments.
    carried : str
        The same columns as selected from the paired rows.

    Returns
    -------
    pyarrow.Table
        One row per piece.

    Examples
    --------
    >>> duckdb = _require_duckdb()  # doctest: +SKIP
    >>> pieces = _query_pieces(  # doctest: +SKIP
    ...     duckdb.connect(), duckdb, "2026-10-21.0", "rail", "'tram'", (2.34, 48.85, 2.36, 48.87), "", ""
    ... )
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    con.sql("INSTALL spatial; LOAD spatial;")
    try:  # DuckDB 2.x asks for the axis order explicitly; older versions have no such setting
        con.sql("SET geometry_always_xy = true")
        along = "ST_LineSubstring(o1.geometry, o1.at, o2.at)"
    except duckdb.Error:  # ST_Length_Spheroid expects latitude first there
        along = "ST_FlipCoordinates(ST_LineSubstring(o1.geometry, o1.at, o2.at))"
    return con.sql(f"""
        SET s3_region = 'us-west-2';

        WITH segs AS (
            SELECT
                id AS segment_id,
                names.primary AS name,
                class,
                {extra}
                geometry,
                UNNEST(connectors) AS conn
            FROM read_parquet(
                '{_segment_source(overture_release)}',
                filename=true, hive_partitioning=1
            )
            WHERE subtype = '{subtype}'
              AND class IN ({class_list})
              AND bbox.xmin <= {max_lon} AND bbox.xmax >= {min_lon}
              AND bbox.ymin <= {max_lat} AND bbox.ymax >= {min_lat}
        ),
        ordered AS (
            SELECT
                segment_id, name, class, {extra} geometry,
                conn.connector_id AS connector_id,
                conn.at AS at,
                ROW_NUMBER() OVER (PARTITION BY segment_id ORDER BY conn.at) AS rn
            FROM segs
        ),
        pairs AS (
            SELECT
                o1.segment_id,
                o1.name,
                o1.class AS segment_class,
                {carried}
                o1.connector_id AS from_connector,
                o1.at AS from_at,
                o2.connector_id AS to_connector,
                o2.at AS to_at,
                ST_Y(ST_LineInterpolatePoint(o1.geometry, o1.at)) AS from_lat,
                ST_X(ST_LineInterpolatePoint(o1.geometry, o1.at)) AS from_lng,
                ST_Y(ST_LineInterpolatePoint(o1.geometry, o2.at)) AS to_lat,
                ST_X(ST_LineInterpolatePoint(o1.geometry, o2.at)) AS to_lng,
                CASE WHEN o2.at > o1.at
                     THEN ST_Length_Spheroid({along})
                     ELSE 0 END AS length_m
            FROM ordered o1
            JOIN ordered o2 ON o1.segment_id = o2.segment_id AND o2.rn = o1.rn + 1
        )
        SELECT * FROM pairs
    """).to_arrow_table()
