"""Construction, validation and conversion of `Locations`."""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest
from fastmob.core import Locations


def _places(**columns) -> pd.DataFrame:
    return pd.DataFrame({"location_id": [1, 2], "center_lat": [45.0, 45.5], "center_lng": [7.0, 7.5], **columns})


@pytest.mark.parametrize("name", ["center_lon", "center_longitude", "lng", "lon", "longitude", "long"])
def test_the_longitude_column_is_found_under_its_common_names(name) -> None:
    locations = Locations(_places().rename(columns={"center_lng": name}))

    assert locations.center_lng_col == name
    assert locations.model_input().longitudes.to_pylist() == [7.0, 7.5]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scope": "team"}, "scope must be"),
        ({"scope": "global", "uid_col": "uid"}, "requires uid_col=None"),
        ({"scheme": "zip"}, "scheme must be"),
    ],
)
def test_scope_and_scheme_are_checked(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        Locations(_places(uid=["a", "a"]), **kwargs)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"location_id": [1, 1]}, "unique rows"),
        ({"location_id": [1.0, None]}, "non-null location IDs"),
        ({"center_lat": [45.0, float("nan")]}, "finite 'center_lat'"),
        ({"center_lng": [float("inf"), 7.0]}, "finite 'center_lng'"),
    ],
)
def test_a_global_catalogue_is_validated(columns, message) -> None:
    with pytest.raises(ValueError, match=message):
        Locations(_places().assign(**columns))


def test_users_may_repeat_a_location_id() -> None:
    locations = Locations(_places(uid=["a", "b"]).assign(location_id=[1, 1]), uid_col="uid")

    assert (locations.scope, locations.scheme) == ("user", "cluster")
    with pytest.raises(ValueError, match="global Locations catalogue is required"):
        locations.require_global()


def test_model_columns_are_read_as_floats() -> None:
    model = Locations(_places(relevance=[3, 4])).model_input()

    assert model.latitudes.to_pylist() == [45.0, 45.5]
    assert model.values("relevance").to_pylist() == [3.0, 4.0]
    assert model.values("tot_outflow", required=False) is None
    assert model.location_ids().to_list() == [1, 2]
    with pytest.raises(ValueError, match="tot_outflow"):
        model.values("tot_outflow")


@pytest.mark.parametrize("names", [("lat", "lng"), ("latitude", "longitude"), ("lat", "lon")])
def test_from_tessellation_finds_the_coordinate_columns(names) -> None:
    tiles = pd.DataFrame({"tile_id": ["a"], names[0]: [1.0], names[1]: [2.0]})

    locations = Locations.from_tessellation(tiles)

    assert locations.df.to_dict("records") == [{"location_id": "a", "center_lat": 1.0, "center_lng": 2.0}]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_from_tessellation_reads_named_columns(backend) -> None:
    tiles = pd.DataFrame({"zone": [5], "y": [1.0], "x": [2.0]})
    tiles = pl.from_pandas(tiles) if backend == "polars" else tiles

    locations = Locations.from_tessellation(tiles, tile_id_col="zone", lat_col="y", lng_col="x")

    frame = locations.df if backend == "pandas" else locations.df.to_pandas()
    assert frame.to_dict("records") == [{"location_id": 5, "center_lat": 1.0, "center_lng": 2.0}]


def test_from_tessellation_uses_the_centroids_of_geometries() -> None:
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely.geometry")
    tiles = gpd.GeoDataFrame({"tile_id": ["a", "b"]}, geometry=[shapely.box(0, 10, 2, 14), shapely.Point(5, 6)])

    locations = Locations.from_tessellation(tiles)

    assert locations.df["center_lat"].tolist() == [12.0, 6.0]
    assert locations.df["center_lng"].tolist() == [1.0, 5.0]
    assert "geometry" in locations.df.columns


@pytest.mark.parametrize(
    ("columns", "kwargs", "message"),
    [
        ({"lat": [1.0]}, {"tile_id_col": "zone"}, "missing tile ID column"),
        ({"y": [1.0]}, {"lat_col": "y", "lng_col": "x"}, "Both lat_col and lng_col"),
        ({"geometry": ["POINT"]}, {}, "point-like geometries"),
        ({"name": ["x"]}, {}, "coordinates or a geometry"),
    ],
)
def test_from_tessellation_reports_what_is_missing(columns, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        Locations.from_tessellation(pd.DataFrame({"tile_id": [1], **columns}), **kwargs)


def test_identify_is_only_for_user_locations() -> None:
    with pytest.raises(ValueError, match="user-scoped"):
        Locations(_places()).identify(pd.DataFrame())


def test_assignments_are_checked_against_a_global_catalogue() -> None:
    locations = Locations(_places())
    visits = pd.DataFrame({"uid": ["a", "a"], "place": [2.0, None]})

    locations.validate_staypoint_assignments(visits, user_id_col="uid", location_id_col="place")

    with pytest.raises(ValueError, match="absent from the global"):
        locations.validate_staypoint_assignments(
            visits.assign(place=[2, 3]), user_id_col="uid", location_id_col="place"
        )
    with pytest.raises(ValueError, match="missing location-ID column"):
        locations.validate_staypoint_assignments(visits, user_id_col="uid", location_id_col="location_id")


@pytest.mark.parametrize(
    ("catalogue_uid", "visits", "message"),
    [
        (None, {"uid": ["a"], "location_id": [1]}, "user-ID column in the catalogue"),
        ("uid", {"user": ["a"], "location_id": [1]}, "Staypoints is missing user-ID column"),
        ("uid", {"uid": ["b"], "location_id": [1]}, "absent from the user-scoped"),
    ],
)
def test_assignments_are_checked_per_user(catalogue_uid, visits, message) -> None:
    locations = Locations(_places(uid=["a", "a"]), uid_col=catalogue_uid, scope="user")

    with pytest.raises(ValueError, match=message):
        locations.validate_staypoint_assignments(pd.DataFrame(visits), user_id_col="uid", location_id_col="location_id")
