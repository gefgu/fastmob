"""Wrappers with their own column names, and coordinates that are not float64."""

from __future__ import annotations

import warnings

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.core import Locations, Staypoints, TrajDataFrame
from fastmob.measures.fitting import fit_visitation_law
from fastmob.preprocessing import identify_locations

from tests.golden import snapshot

BACKENDS = ["pandas", "polars", "pyarrow"]
CUSTOM = {"uid": "who", "datetime": "when", "lat": "y", "lng": "x"}


def _to_backend(df: pd.DataFrame, backend: str):
    if backend == "polars":
        return pl.from_pandas(df)
    if backend == "pyarrow":
        return pa.Table.from_pandas(df, preserve_index=False)
    return df


def _values(result):
    """Sorted rows of a result, with the custom column names read back as the default ones."""
    back = {custom: default for default, custom in CUSTOM.items()}

    def normalise(value):
        if isinstance(value, dict) and "rows" in value:
            names = [back.get(column, column) for column in value["columns"]]
            order = sorted(range(len(names)), key=names.__getitem__)
            rows = [[normalise(row[i]) for i in order] for row in value["rows"]]
            return {"columns": [names[i] for i in order], "rows": sorted(rows, key=repr)}
        if isinstance(value, dict):
            return {back.get(key, key): normalise(item) for key, item in value.items() if key != "arrow"}
        if isinstance(value, list):
            return [normalise(item) for item in value]
        return back.get(value, value) if isinstance(value, str) else value

    return normalise(snapshot._plain(result))


# Calls that name "lat" or "uid" themselves, so they cannot work on other names.
NAMED_IN_THE_CALL = {"segment_by_value_change_lat", "segment_by_value_change_uid", "cluster_shapes_from_segments"}
TRAJECTORY_CALLS = [name for name in snapshot._traj_calls() if name not in NAMED_IN_THE_CALL]


def _call(fn, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _values(fn(data))


def _wrapper(df: pd.DataFrame, backend: str) -> TrajDataFrame:
    native = _to_backend(df.rename(columns=CUSTOM), backend)
    return TrajDataFrame(native, datetime_col="when", lat_col="y", lng_col="x", uid_col="who")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", TRAJECTORY_CALLS)
def test_call_reads_the_column_names_of_the_wrapper(name, backend):
    fn = snapshot._traj_calls()[name]
    df = snapshot._dwell()
    try:
        expected = _call(fn, _to_backend(df, backend))
    except Exception:  # noqa: BLE001 - what the default names cannot do either is not about names
        pytest.skip("fails with the default names too")

    assert _call(fn, _wrapper(df, backend)) == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "method",
    [
        name
        for name in dir(TrajDataFrame)
        if not name.startswith(("_", "plot_", "to_", "compare", "match", "join")) and name not in {"columns", "shape"}
    ],
)
def test_wrapper_method_uses_its_column_names(method, backend):
    df = snapshot._dwell()
    plain = TrajDataFrame(_to_backend(df, backend))
    try:
        expected = _call(lambda t: getattr(t, method)(), plain)
    except Exception:  # noqa: BLE001 - as above, or the method needs arguments
        pytest.skip("cannot be called without arguments")

    assert _call(lambda t: getattr(t, method)(), _wrapper(df, backend)) == expected


def _coordinates_as(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    if kind == "string":
        return df.assign(lat=df["lat"].astype(str), lng=df["lng"].astype(str))
    if kind == "float32":
        return df.assign(lat=df["lat"].astype(np.float32), lng=df["lng"].astype(np.float32))
    return df.assign(lat=df["lat"].round().astype(np.int64), lng=df["lng"].round().astype(np.int64))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["int", "float32", "string"])
@pytest.mark.parametrize("name", snapshot._traj_calls())
def test_call_accepts_coordinate_type(name, kind, backend):
    fn = snapshot._traj_calls()[name]
    typed = _coordinates_as(snapshot._dwell(), kind)
    as_floats = typed.assign(lat=typed["lat"].astype(np.float64), lng=typed["lng"].astype(np.float64))
    try:
        _call(fn, _to_backend(as_floats, backend))
    except Exception:  # noqa: BLE001 - as above
        pytest.skip("fails with float coordinates too")

    _call(fn, _to_backend(typed, backend))


def _staypoints(backend: str, names: dict[str, str] | None = None, **change) -> Staypoints:
    visits = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
    frame = visits[["uid", "lat", "lng", "started_at", "finished_at"]].assign(**change)
    if names is None:
        return Staypoints(_to_backend(frame, backend))
    columns = {f"{'user_id' if key == 'uid' else key}_col": value for key, value in names.items()}
    columns["uid_col"] = columns.pop("user_id_col")
    return Staypoints(_to_backend(frame.rename(columns=names), backend), **columns)


@pytest.mark.parametrize("backend", BACKENDS)
def test_visitation_law_on_staypoints_with_their_own_column_names(backend):
    names = {"uid": "who", "lat": "y", "lng": "x", "started_at": "begin", "finished_at": "stop"}
    expected = fit_visitation_law(_staypoints(backend), h3_resolution=8)

    result = fit_visitation_law(_staypoints(backend, names), h3_resolution=8)

    assert (result.eta, result.mu) == pytest.approx((expected.eta, expected.mu))


@pytest.mark.parametrize("backend", BACKENDS)
def test_visitation_law_reads_a_started_at_column(backend):
    expected = fit_visitation_law(_staypoints(backend), h3_resolution=8)

    result = fit_visitation_law(_staypoints(backend).df, h3_resolution=8)

    assert (result.eta, result.mu) == pytest.approx((expected.eta, expected.mu))


@pytest.mark.parametrize("backend", BACKENDS)
def test_visitation_law_with_global_locations(backend):
    locations, assigned = _staypoints(backend).generate_global_locations(h3_resolution=8)
    expected = fit_visitation_law(_staypoints(backend), h3_resolution=8)

    result = fit_visitation_law(assigned, h3_resolution=8, locations=locations)

    assert result.eta == pytest.approx(expected.eta, rel=0.2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_visitation_law_accepts_integer_coordinates(backend):
    visits = snapshot._visits()
    # Whole degrees that still keep the places apart.
    lat, lng = (visits["lat"] * 100).round(), (visits["lng"] * 100).round()

    as_int = fit_visitation_law(
        _staypoints(backend, lat=lat.astype(np.int64) % 80, lng=lng.astype(np.int64)), h3_resolution=3
    )
    as_float = fit_visitation_law(_staypoints(backend, lat=lat % 80, lng=lng), h3_resolution=3)

    assert (as_int.eta, as_int.mu) == pytest.approx((as_float.eta, as_float.mu))


@pytest.mark.parametrize("backend", BACKENDS)
def test_identify_locations_keeps_the_column_names_of_the_catalogue(backend):
    catalogue, assigned = _staypoints(backend).generate_user_locations()
    names = {"uid": "who", "location_id": "place", "center_lat": "cy", "center_lng": "cx"}
    renamed = nw.from_native(catalogue.df, eager_only=True).rename(names).to_native()
    custom = Locations(renamed, uid_col="who", location_id_col="place", center_lat_col="cy", center_lng_col="cx")

    result = identify_locations(custom, assigned)

    assert (result.location_id_col, result.center_lat_col, result.center_lng_col) == ("place", "cy", "cx")

    def purposes(table, uid, location):
        frame = nw.from_native(table.df, eager_only=True)
        return sorted(zip(*(frame.get_column(column).to_list() for column in (uid, location, "purpose"))))

    assert purposes(result, "who", "place") == purposes(identify_locations(catalogue, assigned), "uid", "location_id")
