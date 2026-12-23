"""Correctness tests for fastmob.tessellation.tilers."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

gpd = pytest.importorskip("geopandas")
shapely_geometry = pytest.importorskip("shapely.geometry")

from fastmob.preprocessing import h3_to_latlng
from fastmob.tessellation import _utils as utils
from fastmob.tessellation import tilers


@pytest.fixture()
def bbox():
    poly = [
        [
            [116.1440758191, 39.8846396072],
            [116.3449987678, 39.8846396072],
            [116.3449987678, 40.0430521004],
            [116.1440758191, 40.0430521004],
            [116.1440758191, 39.8846396072],
        ]
    ]
    geom = [shapely_geometry.Polygon(p) for p in poly]
    return gpd.GeoDataFrame(geometry=geom, crs="EPSG:4326")


def test_tessellation_imports():
    assert tilers.tiler is not None
    assert "squared" in tilers.tiler._tilers
    assert "voronoi" in tilers.tiler._tilers
    assert "h3_tessellation" in tilers.tiler._tilers


def test_tiler_invalid_key_raises():
    with pytest.raises(ValueError, match="missing"):
        tilers.tiler.get("missing")


def test_voronoi_from_points_uses_tile_id():
    points = gpd.GeoDataFrame(
        geometry=[
            shapely_geometry.Point(0.0, 0.0),
            shapely_geometry.Point(1.0, 1.0),
        ],
        crs="EPSG:4326",
    )

    tessellation = tilers.tiler.get("voronoi", points=points)

    assert list(tessellation.columns) == ["tile_id", "geometry"]
    assert tessellation["tile_id"].tolist() == ["0", "1"]
    assert all(isinstance(x, shapely_geometry.Point) for x in tessellation.geometry)


def test_voronoi_can_emit_legacy_tile_id():
    points = gpd.GeoDataFrame(geometry=[shapely_geometry.Point(0.0, 0.0)], crs="EPSG:4326")

    tessellation = tilers.tiler.get("voronoi", points=points, tile_id_col="tile_ID")

    assert "tile_ID" in tessellation.columns
    assert "tile_id" not in tessellation.columns


def test_squared_from_polygon_uses_tile_id(bbox):
    tessellation = tilers.tiler.get("squared", base_shape=bbox, meters=15000)

    assert isinstance(tessellation, gpd.GeoDataFrame)
    assert "tile_id" in tessellation.columns
    assert len(tessellation) > 0
    assert all(isinstance(x, shapely_geometry.Polygon) for x in tessellation.geometry)


def test_squared_from_points_builds_bounding_grid():
    points = gpd.GeoDataFrame(
        geometry=[
            shapely_geometry.Point(116.1440758191, 39.8846396072),
            shapely_geometry.Point(116.3449987678, 40.0430521004),
        ],
        crs="EPSG:4326",
    )

    tessellation = tilers.tiler.get("squared", base_shape=points, meters=15000)

    assert "tile_id" in tessellation.columns
    assert len(tessellation) > 0


def test_h3_tessellation_from_polygon_uses_tile_id(bbox):
    tessellation = tilers.tiler.get("h3_tessellation", base_shape=bbox, meters=5000)

    assert isinstance(tessellation, gpd.GeoDataFrame)
    assert {"tile_id", "H3_INDEX", "geometry"}.issubset(tessellation.columns)
    assert len(tessellation) > 0


@pytest.mark.parametrize("input_meters, expected_resolution", [(50, 10), (500, 8), (5000, 6)])
def test_h3_meters_to_resolution(input_meters, expected_resolution):
    assert tilers.H3TessellationTiler()._meters_to_resolution(input_meters) == expected_resolution


def test_h3_get_resolution_matches_original_fixture(bbox):
    assert tilers.H3TessellationTiler()._get_resolution(base_shape=bbox, meters=5000) == 6


@pytest.mark.parametrize("meters", [5_000_000, 100_000, 5_000])
def test_h3_cells_larger_than_the_area_give_finer_cells_that_fit(meters):
    area = gpd.GeoDataFrame(geometry=[shapely_geometry.box(0.0, 0.0, 0.01, 0.01)], crs="EPSG:4326")

    with pytest.warns(UserWarning, match="larger than the input area"):
        resolution = tilers.H3TessellationTiler()._get_resolution(base_shape=area, meters=meters)

    # The area is about 1.2 km2: resolution 8 is the coarsest whose average cell (0.74 km2) fits in it.
    assert resolution == 8


def test_h3_tiler_with_an_area_larger_than_every_cell_edge_request():
    # A degenerate area smaller than the finest cell still gives a valid resolution.
    area = gpd.GeoDataFrame(geometry=[shapely_geometry.box(0.0, 0.0, 1e-8, 1e-8)], crs="EPSG:4326")

    with pytest.warns(UserWarning, match="larger than the input area"):
        assert tilers.H3TessellationTiler()._get_resolution(base_shape=area, meters=50) == 15


def _nominatim(monkeypatch, *geometries):
    """Answer the place-name query with the given GeoJSON geometries."""
    results = [
        {"boundingbox": ["0", "0.01", "0", "0.01"], "geojson": geometry, "display_name": f"place {i}"}
        for i, geometry in enumerate(geometries)
    ]
    monkeypatch.setattr(utils, "urlopen", lambda url, timeout: io.BytesIO(json.dumps(results).encode()))


_POINT = {"type": "Point", "coordinates": [0.005, 0.005]}
_SQUARE = {"type": "Polygon", "coordinates": [[[0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01], [0, 0]]]}


def test_squared_tiler_uses_the_requested_search_result(monkeypatch):
    _nominatim(monkeypatch, _POINT, _SQUARE)

    tiles = tilers.tiler.create("squared", base_shape="somewhere", meters=500, which_osm_result=1)

    assert len(tiles) > 0


@pytest.mark.parametrize("which_osm_result", [-1, 0, 3])
def test_squared_tiler_reports_a_place_without_a_polygon(monkeypatch, which_osm_result):
    _nominatim(monkeypatch, _POINT)

    with pytest.raises(ValueError, match="somewhere"):
        tilers.tiler.create("squared", base_shape="somewhere", meters=500, which_osm_result=which_osm_result)


def test_bbox_from_name_converts_to_the_requested_crs(monkeypatch):
    _nominatim(monkeypatch, _SQUARE)

    box = utils.bbox_from_name("somewhere", crs="EPSG:3857")

    assert box.crs.to_epsg() == 3857
    assert box.total_bounds[2] == pytest.approx(1113.19, abs=0.1)


def test_bbox_from_name_with_no_match(monkeypatch):
    _nominatim(monkeypatch)

    assert len(utils.bbox_from_name("nowhere", crs="EPSG:3857")) == 0


def test_bbox_from_points_reads_the_crs_of_the_points():
    points = gpd.GeoSeries([shapely_geometry.Point(0, 0), shapely_geometry.Point(1000, 2000)], crs="EPSG:3857")

    box = utils.bbox_from_points(points)

    assert box.crs.to_epsg() == 4326
    assert box.total_bounds[2] == pytest.approx(0.008983, abs=1e-6)


def test_voronoi_rejects_polygons(bbox):
    with pytest.raises(ValueError, match="Point geometries"):
        tilers.tiler.create("voronoi", points=bbox)


def test_a_registered_tiler_is_created_by_its_key():
    registry = tilers.TessellationTilers()
    registry.register_tiler("echo", lambda **kwargs: kwargs)

    assert registry.get("echo", meters=5) == {"meters": 5}


@pytest.mark.parametrize("key", ["squared", "h3_tessellation"])
def test_area_tilers_reject_other_types(key):
    with pytest.raises(ValueError, match="Accepted types"):
        tilers.tiler.create(key, base_shape=[(0, 0), (1, 1)])


def test_squared_tiler_rejects_lines():
    lines = gpd.GeoDataFrame(geometry=[shapely_geometry.LineString([(0, 0), (1, 1)])], crs="EPSG:4326")

    with pytest.raises(ValueError, match="points or polygons"):
        tilers.tiler.create("squared", base_shape=lines)


def _centres_inside(cells, west, south, east, north):
    # fastmob's own conversion, not `h3`, which CI does not install.
    centres = h3_to_latlng(pd.DataFrame({"h3_cell": cells["H3_INDEX"]}))
    return centres["center_lat"].between(south, north).all() and centres["center_lng"].between(west, east).all()


def test_h3_tiler_covers_the_box_of_points():
    points = gpd.GeoDataFrame(
        geometry=[shapely_geometry.Point(0.0, 0.0), shapely_geometry.Point(0.05, 0.03)], crs="EPSG:4326"
    )

    cells = tilers.tiler.create("h3_tessellation", base_shape=points, meters=500)

    assert len(cells) > 10
    assert cells["H3_INDEX"].is_unique
    assert cells["tile_id"].tolist() == [str(i) for i in range(len(cells))]
    assert _centres_inside(cells, 0.0, 0.0, 0.05, 0.03)


def test_h3_tiler_fills_every_part_of_a_multipolygon():
    parts = [shapely_geometry.box(0.0, 0.0, 0.02, 0.02), shapely_geometry.box(1.0, 1.0, 1.02, 1.02)]
    shape = gpd.GeoDataFrame(geometry=[shapely_geometry.MultiPolygon(parts)], crs="EPSG:4326")

    cells = tilers.tiler.create("h3_tessellation", base_shape=shape, meters=500)

    centroids = cells.geometry.to_crs("EPSG:3857").centroid.to_crs("EPSG:4326")
    assert (centroids.x < 0.5).any() and (centroids.x > 0.5).any()
    assert cells["H3_INDEX"].is_unique


def test_h3_tiler_reads_a_shape_in_another_crs():
    shape = gpd.GeoDataFrame(geometry=[shapely_geometry.box(0.0, 0.0, 0.02, 0.02)], crs="EPSG:4326")

    projected = tilers.tiler.create("h3_tessellation", base_shape=shape.to_crs("EPSG:3857"), meters=500)

    plain = tilers.tiler.create("h3_tessellation", base_shape=shape, meters=500)
    assert sorted(projected["H3_INDEX"]) == sorted(plain["H3_INDEX"])


def test_h3_tiler_takes_the_first_polygon_of_a_place(monkeypatch):
    _nominatim(monkeypatch, _POINT, _SQUARE)

    cells = tilers.tiler.create("h3_tessellation", base_shape="somewhere", meters=200)

    assert len(cells) > 0
    assert _centres_inside(cells, 0.0, 0.0, 0.01, 0.01)


def test_h3_tiler_reports_a_place_nobody_knows(monkeypatch):
    _nominatim(monkeypatch)

    with pytest.raises(ValueError, match="No search result"):
        tilers.tiler.create("h3_tessellation", base_shape="nowhere")


def test_h3_kernel_only_fills_polygons():
    with pytest.raises(TypeError, match="Polygon or MultiPolygon"):
        tilers.H3TessellationTiler()._get_hexagons(shapely_geometry.Point(0, 0), 8)
