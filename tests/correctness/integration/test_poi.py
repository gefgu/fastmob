"""Correctness tests for fastmob.integration.poi."""

from __future__ import annotations

import uuid

import narwhals as nw
import pandas as pd
import pyarrow as pa
import pytest
from fastmob.integration.poi import join_with_pois, join_with_pois_by_category

_TRAJ = pd.DataFrame(
    {
        "uid": ["u1", "u1"],
        "datetime": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:20:00"]),
        "lat": [0.0, 0.01],
        "lng": [0.0, 0.0],
    }
)

_POIS = pd.DataFrame(
    {
        "lat": [0.0001, 0.02],
        "lng": [0.0, 0.0],
        "id": [1, 2],
        "name_poi": ["near", "far"],
        "type_poi": ["shop", "park"],
    }
)


def test_join_with_pois_picks_single_nearest():
    result = join_with_pois(_TRAJ, _POIS)
    assert list(result["id_poi"]) == [1, 1]
    assert list(result["name_poi"]) == ["near", "near"]
    assert result["dist_poi"].iloc[0] == pytest.approx(11.12, abs=0.5)
    # traj point 1 (lat=0.01) is ~1100.8m from poi 1 (lat=0.0001) and
    # ~1111.9m from poi 2 (lat=0.02) -- poi 1 must still win.
    assert result["dist_poi"].iloc[1] == pytest.approx(1100.83, abs=0.5)


def test_join_with_pois_preserves_original_columns():
    result = join_with_pois(_TRAJ, _POIS)
    for col in _TRAJ.columns:
        assert col in result.columns


def test_join_with_pois_empty_pois_returns_none_and_inf():
    empty_pois = _POIS.iloc[:0]
    result = join_with_pois(_TRAJ, empty_pois)
    assert result["id_poi"].isna().all()
    assert (result["dist_poi"] == float("inf")).all()


def test_join_with_pois_polars_matches_pandas():
    pl = pytest.importorskip("polars", reason="Polars not installed")
    pandas_result = join_with_pois(_TRAJ, _POIS)
    polars_result = join_with_pois(pl.from_pandas(_TRAJ), pl.from_pandas(_POIS)).to_pandas()
    assert list(pandas_result["id_poi"]) == list(polars_result["id_poi"])
    assert list(pandas_result["dist_poi"]) == pytest.approx(list(polars_result["dist_poi"]))


def test_join_with_pois_by_category_adds_one_pair_per_category():
    result = join_with_pois_by_category(_TRAJ, _POIS)
    assert "id_shop" in result.columns
    assert "dist_shop" in result.columns
    assert "id_park" in result.columns
    assert "dist_park" in result.columns
    # only one shop poi (id=1) and one park poi (id=2) exist
    assert list(result["id_shop"]) == [1, 1]
    assert list(result["id_park"]) == [2, 2]
    assert result["dist_shop"].iloc[0] < result["dist_park"].iloc[0]


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("missing", [float("nan"), None, float("inf")])
def test_join_with_pois_gives_points_without_coordinates_nulls(backend, missing):
    traj = {"lat": [0.0, missing, 0.01], "lng": [0.0, 0.0, 0.0]}
    traj, pois = _on_backend(traj, backend), _on_backend(_POIS.to_dict("list"), backend)

    nearest = nw.from_native(join_with_pois(traj, pois), eager_only=True)
    assert nearest["id_poi"].is_null().to_list() == [False, True, False]
    assert nearest["name_poi"].is_null().to_list() == [False, True, False]
    assert nearest["dist_poi"].is_null().to_list() == [False, True, False]
    assert [nearest["id_poi"][0], nearest["id_poi"][2]] == [1, 1]

    by_category = nw.from_native(join_with_pois_by_category(traj, pois), eager_only=True)
    for category in ("shop", "park"):
        assert by_category[f"id_{category}"].is_null().to_list() == [False, True, False]
        assert by_category[f"dist_{category}"].is_null().to_list() == [False, True, False]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_join_with_pois_keeps_text_and_uuid_ids_next_to_a_missing_point(backend):
    identifier = uuid.uuid4()
    pois = _on_backend({"lat": [0.0], "lng": [0.0], "id": ["p1"], "name_poi": ["here"]}, backend)
    traj = _on_backend({"lat": [0.0, float("nan")], "lng": [0.0, 0.0]}, backend)
    result = nw.from_native(join_with_pois(traj, pois), eager_only=True)
    assert result["id_poi"].is_null().to_list() == [False, True]
    assert result["id_poi"][0] == "p1"

    if backend == "pandas":
        pois = pd.DataFrame({"lat": [0.0], "lng": [0.0], "id": [identifier], "name_poi": ["here"]})
        result = join_with_pois(traj, pois)
        assert result["id_poi"].iloc[0] == identifier
        assert result["id_poi"].isna().tolist() == [False, True]


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize(("identifier", "dtype"), [(622236750694711295, "int64"), (2**64 - 3, "uint64")])
def test_join_with_pois_keeps_every_digit_of_an_integer_id_next_to_a_missing_point(backend, identifier, dtype):
    """A point without coordinates must not turn the other ids into floats, which round them."""
    pois = pd.DataFrame({"lat": [0.0], "lng": [0.0], "id": pd.Series([identifier], dtype=dtype), "name_poi": ["here"]})
    if backend != "pandas":
        pois = _from_pandas(pois, backend)
    traj = _on_backend({"lat": [0.0, float("nan")], "lng": [0.0, 0.0]}, backend)

    result = nw.from_native(join_with_pois(traj, pois), eager_only=True)

    assert result["id_poi"].is_null().to_list() == [False, True]
    assert int(result["id_poi"][0]) == identifier  # a NumPy float would compare equal after rounding


def _from_pandas(data: pd.DataFrame, backend: str):
    if backend == "polars":
        return pytest.importorskip("polars").from_pandas(data)
    return pa.Table.from_pandas(data, preserve_index=False)


def test_join_with_pois_without_pois_gives_null_distance_only_to_points_without_coordinates():
    traj = pd.DataFrame({"lat": [0.0, float("nan")], "lng": [0.0, 0.0]})
    result = join_with_pois(traj, _POIS.iloc[:0])
    assert result["id_poi"].isna().all()
    assert result["dist_poi"].iloc[0] == float("inf")
    assert result["dist_poi"].isna().tolist() == [False, True]


def _on_backend(data: dict, backend: str):
    if backend == "polars":
        return pytest.importorskip("polars").DataFrame(data)
    if backend == "pyarrow":
        return pa.table(data)
    return pd.DataFrame(data)
