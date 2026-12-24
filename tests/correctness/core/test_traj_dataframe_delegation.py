"""`TrajDataFrame` methods run on the wrapper's own columns, whatever they are called."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastmob import TrajDataFrame

DEGREE_KM = 6371.0088 * math.pi / 180


def _renamed() -> pd.DataFrame:
    """One user going north along a meridian, one degree an hour, under unusual column names."""
    return pd.DataFrame(
        {
            "who": ["a", "a", "a"],
            "y": [0.0, 1.0, 2.0],
            "x": [0.0, 0.0, 0.0],
            "when": pd.to_datetime(["2020-01-06 10:00", "2020-01-06 11:00", "2020-01-06 12:00"]),
        }
    )


def _wrapper(frame: pd.DataFrame | None = None) -> TrajDataFrame:
    frame = _renamed() if frame is None else frame
    return TrajDataFrame(frame, uid_col="who", lat_col="y", lng_col="x", datetime_col="when")


def test_measures_read_the_wrapper_columns() -> None:
    wrapper = _wrapper()

    assert wrapper.jump_lengths(merge=True).tolist() == pytest.approx([DEGREE_KM, DEGREE_KM])
    radius = wrapper.radius_of_gyration()
    assert radius["radius_of_gyration"].tolist() == pytest.approx([DEGREE_KM * math.sqrt(2 / 3)], rel=1e-6)
    work = wrapper.work_location(start_work=12, end_work=13)  # Monday noon only
    assert work[["y", "x"]].values.tolist() == [[2.0, 0.0]]


def test_interpolation_and_smoothing_return_wrappers_with_the_same_columns() -> None:
    wrapper = _wrapper()

    filled = wrapper.interpolate(sampling_rate_s=1800.0)

    assert isinstance(filled, TrajDataFrame)
    assert (filled.uid_col, filled.lat_col, filled.datetime_col) == ("who", "y", "when")
    assert filled.df["y"].tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])

    smoothed = wrapper.smooth()

    assert isinstance(smoothed, TrajDataFrame) and len(smoothed) == 3
    assert smoothed.df["x"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert smoothed.df["y"].is_monotonic_increasing


def test_positions_at_a_time_and_distance_to_another_trajectory() -> None:
    wrapper = _wrapper()

    position = wrapper.interpolate_at("2020-01-06 10:30")

    assert position["y"].tolist() == pytest.approx([0.5])
    shifted = _wrapper(_renamed().assign(x=1.0))
    assert wrapper.trajectory_distance(wrapper, method="dtw") == 0.0
    # The farthest point of one path from the other is one degree of longitude, taken on the equator.
    assert wrapper.trajectory_distance(shifted, method="hausdorff") == pytest.approx(DEGREE_KM, rel=1e-3)


@pytest.mark.parametrize("inplace", [False, True])
def test_compress_and_stay_locations(inplace) -> None:
    frame = pd.DataFrame(
        {
            "who": ["a"] * 4,
            "y": [0.0, 0.0001, 0.0, 1.0],
            "x": [0.0, 0.0, 0.0001, 0.0],
            "when": pd.to_datetime(["2020-01-06 10:00", "2020-01-06 10:30", "2020-01-06 11:00", "2020-01-06 12:00"]),
        }
    )

    wrapper = _wrapper(frame)
    compressed = wrapper.compress(spatial_radius_km=0.2, inplace=inplace)

    assert (compressed is wrapper) is inplace
    assert len(compressed) == 2
    assert len(wrapper) == (2 if inplace else 4)

    wrapper = _wrapper(frame)
    stays = wrapper.stay_locations(inplace=inplace, minutes_for_a_stop=30.0)

    assert (stays is wrapper) is inplace
    assert stays.df["when"].tolist() == [pd.Timestamp("2020-01-06 10:00")]
    assert stays.df["leaving_datetime"].tolist() == [pd.Timestamp("2020-01-06 12:00")]


def test_wrapping_a_wrapper_keeps_its_data_and_settings() -> None:
    first = TrajDataFrame(_renamed(), uid_col="who", lat_col="y", lng_col="x", datetime_col="when", parameters={"a": 1})

    second = TrajDataFrame(first, lat_col="ignored")

    assert second.df is first.df
    assert (second.uid_col, second.lat_col, second.lng_col, second.datetime_col) == ("who", "y", "x", "when")
    assert second.parameters == {"a": 1} and second.crs == first.crs and second.sorted is False


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_timestamp_parses_strings(backend) -> None:
    frame = pd.DataFrame({"lat": [0.0], "lng": [0.0], "datetime": ["2020-01-06 10:00:00"]})
    frame = pl.from_pandas(frame) if backend == "polars" else frame

    parsed = TrajDataFrame(frame, timestamp=True).df["datetime"]

    value = pd.Timestamp(parsed[0])
    # Polars input is read as UTC.
    assert value == pd.Timestamp("2020-01-06 10:00", tz="UTC" if backend == "polars" else None)


def test_sort_orders_by_user_and_time_and_drops_unusable_rows() -> None:
    frame = pd.DataFrame(
        {
            "uid": [2, 1, 1, 1],
            "lat": [0.0, 3.0, 1.0, np.nan],
            "lng": [0.0, 0.0, 0.0, 0.0],
            "datetime": pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-02", "2020-01-01"]),
        }
    )

    wrapper = TrajDataFrame(frame, sort=True)

    assert wrapper.sorted
    assert wrapper.df["lat"].tolist() == [1.0, 3.0, 0.0]


def _tiles():
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely.geometry")
    # One tile around latitude 0, one around latitude 1.
    return gpd.GeoDataFrame(
        {"tile_id": ["south", "north"]},
        geometry=[shapely.box(-0.5, -0.5, 0.5, 0.5), shapely.box(-0.5, 0.5, 0.5, 1.5)],
        crs="EPSG:4326",
    )


def test_mapping_assigns_the_containing_polygon() -> None:
    wrapper = _wrapper()
    tiles = _tiles()

    kept = wrapper.mapping(tiles)
    inside = wrapper.mapping(tiles.set_crs(None, allow_override=True), remove_na=True)

    assert kept.df["tile_id"].tolist()[:2] == ["south", "north"]
    assert pd.isna(kept.df["tile_id"].iloc[2])
    assert inside.df["tile_id"].tolist() == ["south", "north"]
    assert (kept.uid_col, kept.datetime_col) == ("who", "when")


def test_mapping_assigns_the_nearest_point() -> None:
    wrapper = _wrapper()
    shapely = pytest.importorskip("shapely.geometry")
    centres = _tiles()
    centres["geometry"] = [shapely.Point(0, 0), shapely.Point(0, 1)]

    mapped = wrapper.mapping(centres.to_crs("EPSG:3857"))

    assert mapped.df["tile_id"].tolist() == ["south", "north", "north"]


def test_mapping_checks_the_tessellation() -> None:
    wrapper = _wrapper()
    tiles = _tiles()

    with pytest.raises(ValueError, match="'tile_id' column"):
        wrapper.mapping(tiles.rename(columns={"tile_id": "zone"}))
    shapely = pytest.importorskip("shapely.geometry")
    mixed = tiles.copy()
    mixed.loc[0, "geometry"] = shapely.Point(0, 0)
    with pytest.raises(ValueError, match="all Polygon or all Point"):
        wrapper.mapping(mixed)


@pytest.mark.parametrize("method", ["to_geodataframe", "mapping", "to_flowdataframe"])
def test_geo_methods_say_how_to_install_geopandas(monkeypatch, method) -> None:
    tiles = _tiles()
    wrapper = _wrapper()
    monkeypatch.setitem(__import__("sys").modules, "geopandas", None)

    with pytest.raises(ImportError, match=r"fastmob\[geo\]"):
        getattr(wrapper, method)(*([] if method == "to_geodataframe" else [tiles]))
