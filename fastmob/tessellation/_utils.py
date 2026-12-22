"""Optional geo dependencies and bounding-box builders for the tessellation tilers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from urllib.parse import urlencode
from urllib.request import urlopen

from fastmob.constants import DEFAULT_CRS
from fastmob.utils._common import require_optional

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    import geopandas
    import pyproj


def _require_geopandas() -> ModuleType:
    """Import geopandas, saying how to install it when it is missing."""
    return require_optional("geopandas", "geo")


def _require_shapely() -> tuple[ModuleType, ModuleType]:
    """Import ``shapely.geometry`` and ``shapely.ops``, saying how to install shapely when it is missing."""
    return require_optional("shapely.geometry", "geo"), require_optional("shapely.ops", "geo")


def bbox_from_points(
    points: geopandas.GeoDataFrame | geopandas.GeoSeries | Sequence[float],
    crs: str | int | pyproj.CRS | None = None,
) -> geopandas.GeoDataFrame:
    """Build a GeoDataFrame bounding box around a point collection or bounds.

    Parameters
    ----------
    points : GeoDataFrame, GeoSeries or sequence of float
        Geometries, read in their own CRS, or bounds as ``(min_lng, min_lat, max_lng, max_lat)``, read as longitude
        and latitude (EPSG:4326), which geometries without a CRS are too.
    crs : str, int or pyproj.CRS, optional
        Reproject the box to this CRS. By default it is in EPSG:4326.

    Returns
    -------
    geopandas.GeoDataFrame
        One rectangle.

    Examples
    --------
    >>> from fastmob.tessellation._utils import bbox_from_points
    >>> bbox_from_points((0.0, 0.0, 1.0, 2.0)).total_bounds.tolist()
    [0.0, 0.0, 1.0, 2.0]
    """
    gpd = _require_geopandas()
    geometry, _ops = _require_shapely()

    try:
        coords = points.total_bounds
    except AttributeError:
        coords = points

    base = geometry.box(coords[0], coords[1], coords[2], coords[3], ccw=True)
    # Geometries say which CRS their bounds are in; plain numbers are longitude and latitude.
    base = gpd.GeoDataFrame(geometry=[base], crs=getattr(points, "crs", None) or DEFAULT_CRS)
    return base.to_crs(DEFAULT_CRS if crs is None else crs)


def bbox_from_name(
    query: str, which_osm_result: int = 0, crs: str | int | pyproj.CRS | None = None
) -> geopandas.GeoDataFrame:
    """Create a GeoDataFrame from an OpenStreetMap place-name query.

    This calls the public Nominatim service, so it needs network access.

    Parameters
    ----------
    query : str
        Place name, for example a city.
    which_osm_result : int, optional
        Keep only the search result at this position. A negative value keeps all of them. Default 0.
    crs : str, int or pyproj.CRS, optional
        CRS to convert to; EPSG:4326 by default.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per kept result, with its geometry, ``place_name`` and bounding box. Empty when nothing matches.

    Examples
    --------
    >>> from fastmob.tessellation._utils import bbox_from_name
    >>> bbox_from_name("Milan, Italy")  # doctest: +SKIP
    """
    gpd = _require_geopandas()
    geometry, _ops = _require_shapely()
    query_string = urlencode({"q": query, "polygon_geojson": 1, "format": "json"})
    nominatim_url = f"https://nominatim.openstreetmap.org/search.php?{query_string}"
    with urlopen(nominatim_url, timeout=30) as response:
        data = json.load(response)

    features = []
    for result in data:
        bbox_south, bbox_north, bbox_west, bbox_east = [float(x) for x in result["boundingbox"]]
        coords = result["geojson"]["coordinates"]
        # The nesting depth of the coordinates says whether this is a MultiPolygon or a Polygon; other geometry
        # types stay as GeoJSON.
        try:
            geom = geometry.MultiPolygon([geometry.Polygon(c[0], [inner for inner in c[1:]]) for c in coords])
        except TypeError:
            try:
                geom = geometry.MultiPolygon([geometry.Polygon(coords[0], [inner for inner in coords[1:]])])
            except TypeError:
                geom = result["geojson"]

        features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "place_name": result["display_name"],
                    "bbox_north": bbox_north,
                    "bbox_south": bbox_south,
                    "bbox_east": bbox_east,
                    "bbox_west": bbox_west,
                },
            }
        )

    if not features:
        return gpd.GeoDataFrame(geometry=[], crs=DEFAULT_CRS if crs is None else crs)
    gdf = gpd.GeoDataFrame.from_features(features, crs=DEFAULT_CRS)  # the service answers in longitude, latitude
    if crs is not None:
        gdf = gdf.to_crs(crs)
    if which_osm_result >= 0:
        if which_osm_result >= len(gdf):
            raise ValueError(
                f"which_osm_result={which_osm_result} is out of range: {query!r} has {len(gdf)} search result(s)."
            )
        gdf = gdf.loc[[which_osm_result]]
    return gdf
