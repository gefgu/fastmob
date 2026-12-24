"""Tessellation tilers ported from scikit-mobility.

``tiler.create(key, ...)`` looks up the registered tiler and calls it. The tiler's ``__call__`` turns its input into
the shape to cover and ``_build`` produces the tiles as a GeoDataFrame.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from fastmob.constants import DEFAULT_CRS, TILE_ID

from . import _utils as utils

if TYPE_CHECKING:
    from collections.abc import Callable

    import geopandas
    import pyproj
    import shapely

# Planar CRS (Web Mercator) for lengths and areas in metres.
_UNIVERSAL_CRS = "EPSG:3857"

# Average cell area (km2) and edge length (km) by resolution, from
# https://github.com/uber/h3/blob/master/docs/core-library/restable.md
_H3_UTILS = {
    "average_hexagon_area": {
        "0": 4250546.8477,
        "1": 607220.9782429,
        "2": 86745.8540347,
        "3": 12392.2648621,
        "4": 1770.3235517,
        "5": 252.9033645,
        "6": 36.1290521,
        "7": 5.1612932,
        "8": 0.7373276,
        "9": 0.1053325,
        "10": 0.0150475,
        "11": 0.0021496,
        "12": 0.0003071,
        "13": 0.0000439,
        "14": 0.0000063,
        "15": 9e-7,
    },
    "average_hexagon_edge_length": {
        "0": 1107.712591,
        "1": 418.6760055,
        "2": 158.2446558,
        "3": 59.81085794,
        "4": 22.6063794,
        "5": 8.544408276,
        "6": 3.229482772,
        "7": 1.220629759,
        "8": 0.461354684,
        "9": 0.174375668,
        "10": 0.065907807,
        "11": 0.024910561,
        "12": 0.009415526,
        "13": 0.003559893,
        "14": 0.001348575,
        "15": 0.000509713,
    },
}


def _is_geodataframe_or_geoseries(value: object) -> bool:
    """Whether ``value`` is a geopandas table or geometry column."""
    gpd = utils._require_geopandas()
    return isinstance(value, (gpd.GeoDataFrame, gpd.GeoSeries))


def _merge_all_polygons(base_shape: geopandas.GeoDataFrame | geopandas.GeoSeries) -> geopandas.GeoSeries:
    """Union every geometry of ``base_shape`` into one, keeping its CRS."""
    gpd = utils._require_geopandas()
    _geometry, ops = utils._require_shapely()
    union = getattr(ops, "cascaded_union", None)
    if union is None:
        union = ops.unary_union
    return gpd.GeoSeries(union(base_shape.geometry.values), crs=base_shape.crs)


class TessellationTilers:
    """Registry for tessellation tiler implementations."""

    def __init__(self) -> None:
        self._tilers: dict[str, Callable[..., geopandas.GeoDataFrame]] = {}

    def register_tiler(self, key: str, tiler_instance: Callable[..., geopandas.GeoDataFrame]) -> None:
        """Register ``tiler_instance`` (a callable tiler object) under ``key``, replacing any tiler of that name."""
        self._tilers[key] = tiler_instance

    def create(self, key: str, **kwargs: object) -> geopandas.GeoDataFrame:
        """Build a tessellation with the tiler registered under ``key``.

        Parameters
        ----------
        key : str
            ``"squared"``, ``"h3_tessellation"``, ``"voronoi"`` or a name you registered.
        **kwargs : object
            Passed to the tiler: ``base_shape`` and ``meters`` for the squared and H3 tilers, ``points`` for the
            Voronoi tiler.

        Returns
        -------
        geopandas.GeoDataFrame
            One row per tile, with ``tile_id`` and ``geometry`` (the H3 tiler adds ``H3_INDEX``).

        Raises
        ------
        ValueError
            For an unknown ``key``.

        Examples
        --------
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> from fastmob.tessellation.tilers import tiler
        >>> area = gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 0.01, 0.01)], crs="EPSG:4326")
        >>> tiler.create("squared", base_shape=area, meters=600)["tile_id"].tolist()
        ['0', '1', '2', '3']
        """
        tiler_instance = self._tilers.get(key)
        if not tiler_instance:
            raise ValueError(key)
        return tiler_instance(**kwargs)

    def get(self, service_id: str, **kwargs: object) -> geopandas.GeoDataFrame:
        """Alias of ``create``: build a tessellation with the tiler registered as ``service_id``."""
        return self.create(service_id, **kwargs)


tiler = TessellationTilers()


class TessellationTiler(ABC):
    """Base class of the tilers: ``__call__`` prepares the input, ``_build`` makes the tiles."""

    @abstractmethod
    def __call__(self, **kwargs: object) -> geopandas.GeoDataFrame:
        """Build the tessellation."""

    @abstractmethod
    def _build(self, **kwargs: object) -> geopandas.GeoDataFrame:
        """Make the tiles from the prepared input."""


class VoronoiTessellationTiler(TessellationTiler):
    """Build a point tessellation from input points."""

    def __call__(
        self,
        points: geopandas.GeoDataFrame,
        crs: str | int | pyproj.CRS = DEFAULT_CRS,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Give every input point its own tile id.

        No Voronoi cells are computed: the geometries of the result are the input points.

        Parameters
        ----------
        points : geopandas.GeoDataFrame
            Point geometries.
        crs : str, int or pyproj.CRS, optional
            CRS of the points. Default EPSG:4326.
        tile_id_col : str, optional
            Name of the id column. Default ``"tile_id"``.

        Returns
        -------
        geopandas.GeoDataFrame
            ``tile_id_col`` (``"0"``, ``"1"``, ...) and ``geometry``.

        Raises
        ------
        ValueError
            If a geometry of the GeoDataFrame is not a point.

        Examples
        --------
        >>> import geopandas as gpd
        >>> from shapely.geometry import Point
        >>> from fastmob.tessellation.tilers import tiler
        >>> points = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326")
        >>> tiler.create("voronoi", points=points)["tile_id"].tolist()
        ['0', '1']
        """
        gpd = utils._require_geopandas()
        geometry, _ops = utils._require_shapely()

        if isinstance(points, gpd.GeoDataFrame) and not all(isinstance(x, geometry.Point) for x in points.geometry):
            raise ValueError("Not valid points object. Accepted type is GeoDataFrame with Point geometries.")
        return self._build(points=points, crs=crs, tile_id_col=tile_id_col)

    def _build(
        self,
        points: geopandas.GeoDataFrame,
        crs: str | int | pyproj.CRS = DEFAULT_CRS,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Number the points; see ``__call__``."""
        gpd = utils._require_geopandas()

        gdf = gpd.GeoDataFrame(points.copy(), crs=crs)
        gdf.loc[:, tile_id_col] = list(np.arange(0, len(gdf)))
        gdf[tile_id_col] = gdf[tile_id_col].astype("str")
        return gdf[[tile_id_col, "geometry"]]


tiler.register_tiler("voronoi", VoronoiTessellationTiler())


class SquaredTessellationTiler(TessellationTiler):
    """Build a square grid over a base shape."""

    def __call__(
        self,
        base_shape: str | geopandas.GeoDataFrame | geopandas.GeoSeries,
        meters: float = 50,
        which_osm_result: int = -1,
        crs: str | int | pyproj.CRS = DEFAULT_CRS,
        window_size: object = None,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Cover the shape with a grid of squares.

        1. Turn ``base_shape`` into the polygon (or bounding box) to cover.
        2. Lay the grid over it in Web Mercator (EPSG:3857) and keep the squares that intersect it (`_build`).

        Parameters
        ----------
        base_shape : str, GeoDataFrame or GeoSeries
            Area to cover: polygons (merged into one), points (their bounding box is used) or a place name looked up
            in OpenStreetMap, which needs network access.
        meters : float, optional
            Side of a square in Web Mercator metres. On the ground a side is shorter by the cosine of the
            latitude. Default 50.
        which_osm_result : int, optional
            Place names only: which search result to use. The default, -1, takes the first one with a polygon.
        crs : str, int or pyproj.CRS, optional
            CRS of the returned tiles. Default EPSG:4326.
        window_size : optional
            Accepted and ignored.
        tile_id_col : str, optional
            Name of the id column. Default ``"tile_id"``.

        Returns
        -------
        geopandas.GeoDataFrame
            ``tile_id_col`` and ``geometry``.

        Raises
        ------
        ValueError
            For another type of ``base_shape``, or geometries that are neither all points nor all polygons.

        Examples
        --------
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> from fastmob.tessellation.tilers import tiler
        >>> area = gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 0.01, 0.01)], crs="EPSG:4326")
        >>> len(tiler.create("squared", base_shape=area, meters=600))
        4
        """
        del window_size
        geometry, _ops = utils._require_shapely()

        if isinstance(base_shape, str):
            base_shape = self._str_to_first_polygon(base_shape, which_osm_result)
        elif _is_geodataframe_or_geoseries(base_shape):
            if all(isinstance(x, geometry.Point) for x in base_shape.geometry):
                base_shape = utils.bbox_from_points(base_shape, base_shape.crs)
            elif all(isinstance(x, (geometry.Polygon, geometry.MultiPolygon)) for x in base_shape.geometry):
                base_shape = _merge_all_polygons(base_shape)
            else:
                raise ValueError("Not valid base_shape object. GeoDataFrame geometries must be points or polygons.")
        else:
            raise ValueError("Not valid base_shape object. Accepted types are str, GeoDataFrame or GeoSeries.")

        return self._build(base_shape=base_shape, meters=meters, crs=crs, tile_id_col=tile_id_col)

    def _str_to_first_polygon(self, base_shape: str, which_osm_result: int) -> geopandas.GeoDataFrame:
        """Look a place name up and return its first search result that is a polygon.

        Raises
        ------
        ValueError
            When no kept search result is a polygon.
        """
        geometry, _ops = utils._require_shapely()
        base_shapes = utils.bbox_from_name(base_shape, which_osm_result=which_osm_result)
        for i in range(len(base_shapes)):
            selected = base_shapes.iloc[[i]]
            if isinstance(selected.geometry.iloc[0], (geometry.Polygon, geometry.MultiPolygon)):
                return selected
        raise ValueError(f"No polygon found for place name {base_shape!r} (which_osm_result={which_osm_result}).")

    def _build(
        self,
        base_shape: geopandas.GeoDataFrame | geopandas.GeoSeries,
        meters: float,
        crs: str | int | pyproj.CRS = DEFAULT_CRS,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Return the squares of side ``meters`` that intersect ``base_shape``."""
        gpd = utils._require_geopandas()
        geometry, _ops = utils._require_shapely()

        area = base_shape.to_crs(_UNIVERSAL_CRS)
        min_x, min_y, max_x, max_y = area.total_bounds

        x_squares = math.ceil(math.fabs(max_x - min_x) / meters)
        y_squares = math.ceil(math.fabs(min_y - max_y) / meters)
        shape = area.union_all() if hasattr(area, "union_all") else area.unary_union
        polygons = []

        for i in range(x_squares):
            x1 = min_x + (meters * i)
            x2 = min_x + (meters * (i + 1))
            for j in range(y_squares):
                y1 = min_y + (meters * j)
                y2 = min_y + (meters * (j + 1))
                polygon = geometry.Polygon([(x1, y1), (x1, y2), (x2, y2), (x2, y1)])
                if shape.intersects(polygon):
                    polygons.append({"geometry": polygon})

        gdf = gpd.GeoDataFrame(polygons, crs=_UNIVERSAL_CRS)
        gdf = gdf.reset_index().rename(columns={"index": tile_id_col})
        gdf[tile_id_col] = gdf[tile_id_col].astype("str")
        return gdf.to_crs(crs)


tiler.register_tiler("squared", SquaredTessellationTiler())


class H3TessellationTiler(TessellationTiler):
    """Build an H3 hexagonal tessellation over a base shape."""

    def __call__(
        self,
        base_shape: str | geopandas.GeoDataFrame | geopandas.GeoSeries,
        meters: float = 50,
        which_osm_result: int = -1,
        crs: str | int | pyproj.CRS = DEFAULT_CRS,
        window_size: object = None,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Cover the shape with H3 cells.

        1. Turn ``base_shape`` into one (multi)polygon.
        2. Pick the H3 resolution from ``meters`` (`_get_resolution`).
        3. Take the cells whose centre lies inside the polygon and build their hexagons.

        Parameters
        ----------
        base_shape : str, GeoDataFrame or GeoSeries
            Area to cover: polygons (merged into one), points (their bounding box is used) or a place name looked up
            in OpenStreetMap, which needs network access.
        meters : float, optional
            Wanted cell edge length: the resolution with the nearest average edge is used, unless its cells are
            larger than the whole shape (see `_get_resolution`). Default 50.
        which_osm_result : int, optional
            Place names only: which search result to use. The default, -1, takes the first one with a polygon.
        crs : str, int or pyproj.CRS, optional
            CRS of the returned tiles. Default EPSG:4326.
        window_size : optional
            Accepted and ignored.
        tile_id_col : str, optional
            Name of the id column. Default ``"tile_id"``.

        Returns
        -------
        geopandas.GeoDataFrame
            ``geometry``, ``H3_INDEX`` (the cells as integers) and ``tile_id_col``.

        Raises
        ------
        ValueError
            For another type of ``base_shape``.

        Examples
        --------
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> from fastmob.tessellation.tilers import tiler
        >>> area = gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 0.01, 0.01)], crs="EPSG:4326")
        >>> cells = tiler.create("h3_tessellation", base_shape=area, meters=200)
        >>> list(cells.columns)
        ['geometry', 'H3_INDEX', 'tile_id']
        """
        del window_size
        base_shape_geometry = self._create_geometry_if_does_not_exists(base_shape, which_osm_result)
        merged = _merge_all_polygons(base_shape_geometry)
        return self._build(base_shape=merged, meters=meters, crs=crs, tile_id_col=tile_id_col)

    def _create_geometry_if_does_not_exists(
        self,
        base_shape: str | geopandas.GeoDataFrame | geopandas.GeoSeries,
        which_osm_result: int,
    ) -> geopandas.GeoDataFrame | geopandas.GeoSeries:
        """Turn any accepted ``base_shape`` into geometries: look up names, take the bounding box of points."""
        geometry, _ops = utils._require_shapely()

        if isinstance(base_shape, str):
            return self._str_to_geometry(base_shape, which_osm_result)
        if _is_geodataframe_or_geoseries(base_shape):
            if all(isinstance(x, geometry.Point) for x in base_shape.geometry):
                return utils.bbox_from_points(base_shape, base_shape.crs)
            return base_shape
        raise ValueError("Not valid base_shape object. Accepted types are str, GeoDataFrame or GeoSeries.")

    def _str_to_geometry(self, base_shape: str, which_osm_result: int) -> geopandas.GeoDataFrame:
        """Look a place name up in OpenStreetMap and pick one result."""
        base_shapes = utils.bbox_from_name(base_shape, which_osm_result=which_osm_result)
        return self._find_first_polygon(base_shapes)

    def _find_first_polygon(self, base_shapes: geopandas.GeoDataFrame) -> geopandas.GeoDataFrame:
        """Return the first row that is a (multi)polygon, or the first row when there is none."""
        if len(base_shapes) == 0:
            raise ValueError("No search result for the place name.")
        geometry, _ops = utils._require_shapely()
        return_shape = base_shapes.iloc[[0]]
        for i, current_shape in enumerate(base_shapes["geometry"].values):
            if isinstance(current_shape, (geometry.Polygon, geometry.MultiPolygon)):
                return_shape = base_shapes.iloc[[i]]
                break
        return return_shape

    def _build(
        self,
        base_shape: geopandas.GeoSeries,
        meters: float,
        crs: str | int | pyproj.CRS = DEFAULT_CRS,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Return the H3 hexagons covering ``base_shape``."""
        if base_shape.crs != DEFAULT_CRS:
            base_shape = base_shape.to_crs(DEFAULT_CRS)
        resolution = self._get_resolution(base_shape, meters)
        hexagon_ids = self._handle_polyfill(base_shape, resolution)
        hexagon_polygons = self._create_hexagon_polygons(hexagon_ids)
        hexagon_polygons = self._add_tile_id(hexagon_polygons, tile_id_col=tile_id_col)
        return hexagon_polygons.to_crs(crs)

    def _get_resolution(self, base_shape: geopandas.GeoDataFrame | geopandas.GeoSeries, meters: float) -> int:
        """Pick the H3 resolution for cells of about ``meters`` per edge over ``base_shape``.

        1. Take the resolution whose average edge length is nearest to ``meters``.
        2. If an average cell of that resolution is larger than the whole shape, warn and use the coarsest
           resolution whose average cell fits in the shape (15, the finest, when none does).
        """
        resolution = self._meters_to_resolution(meters)
        base_shape_projected = base_shape.to_crs(_UNIVERSAL_CRS)
        minimum_resolution = self._find_min_resolution(base_shape_projected)
        if minimum_resolution is not None and resolution <= minimum_resolution:
            resolution = min(minimum_resolution + 1, 15)
            self._warn_cells_too_large(resolution)
        return int(resolution)

    def _warn_cells_too_large(self, resolution: int) -> None:
        """Warn that the requested cells are larger than the area, naming the resolution used instead."""
        edge_m = _H3_UTILS["average_hexagon_edge_length"][str(resolution)] * 1000
        warnings.warn(
            "The requested cell side-length is larger than the input area; using H3 resolution "
            f"{resolution} (cells with an edge of about {edge_m:.0f} m) instead.",
            UserWarning,
            stacklevel=2,
        )

    def _handle_polyfill(self, base_shape: geopandas.GeoSeries, resolution: int) -> list[int]:
        """Return the cells of a (multi)polygon, each once."""
        geometry, _ops = utils._require_shapely()
        geom = base_shape.geometry.iloc[0] if hasattr(base_shape, "geometry") else base_shape
        if isinstance(geom, geometry.MultiPolygon):
            hexagons = []
            for polygon in geom.geoms:
                hexagons.extend(self._get_hexagons(polygon, resolution))
            return list(dict.fromkeys(hexagons))
        return list(self._get_hexagons(geom, resolution))

    def _get_hexagons(self, x: shapely.Polygon | shapely.MultiPolygon, resolution: int) -> list[int]:
        """Ask the Rust kernel for the cells whose centre lies inside ``x``."""
        from fastmob._core import h3_polygons_to_cells

        interface = x.__geo_interface__
        geometry_type = interface["type"]
        coordinates = interface["coordinates"]
        if geometry_type == "Polygon":
            polygons = [coordinates]
        elif geometry_type == "MultiPolygon":
            polygons = coordinates
        else:
            raise TypeError(f"H3 tessellation requires a Polygon or MultiPolygon, got {geometry_type}")
        return h3_polygons_to_cells(polygons, resolution)

    def _create_hexagon_polygons(self, hexagon_ids: list[int]) -> geopandas.GeoDataFrame:
        """Return the boundary polygon and ``H3_INDEX`` of each cell, in EPSG:4326."""
        gpd = utils._require_geopandas()
        geometry, _ops = utils._require_shapely()
        from fastmob._core import h3_cells_to_boundaries

        boundaries = h3_cells_to_boundaries(hexagon_ids)

        return gpd.GeoDataFrame(
            {
                "geometry": [geometry.Polygon(boundary) for boundary in boundaries],
                "H3_INDEX": hexagon_ids,
            },
            crs=DEFAULT_CRS,
        )

    def _add_tile_id(
        self,
        hexagon_polygons: geopandas.GeoDataFrame,
        tile_id_col: str = TILE_ID,
    ) -> geopandas.GeoDataFrame:
        """Number the tiles by row, as strings."""
        hexagon_polygons[tile_id_col] = hexagon_polygons.index
        hexagon_polygons[tile_id_col] = hexagon_polygons[tile_id_col].astype("str")
        return hexagon_polygons

    def _meters_to_resolution(self, meters: float) -> int:
        """Return the resolution whose average edge length is nearest to ``meters``."""
        average_hexagon_edge_lengths = self._load_h3_utils("average_hexagon_edge_length")
        return int((np.abs(average_hexagon_edge_lengths - meters / 1000)).argmin())

    def _load_h3_utils(self, util: str) -> np.ndarray:
        """Return one `_H3_UTILS` table as an array indexed by resolution."""
        return np.asarray(list(_H3_UTILS[util].values()))

    def _find_min_resolution(self, base_shape: geopandas.GeoDataFrame | geopandas.GeoSeries) -> int | None:
        """Return the finest resolution whose average cell is larger than the shape, or None if none is.

        ``base_shape`` must be in a projected CRS in metres.
        """
        area_km2 = float(base_shape.area.values[0]) / 1000000
        candidates = np.where(self._load_h3_utils("average_hexagon_area") > area_km2)[0]
        if len(candidates) == 0:
            return None
        return int(candidates[-1])


tiler.register_tiler("h3_tessellation", H3TessellationTiler())


__all__ = [
    "H3TessellationTiler",
    "SquaredTessellationTiler",
    "TessellationTiler",
    "TessellationTilers",
    "VoronoiTessellationTiler",
    "tiler",
]
