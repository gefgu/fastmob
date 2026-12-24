"""Data with nothing to drop is not filtered or copied, and the shortcuts give the results of the general path."""

from __future__ import annotations

import warnings

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.integration import join_with_pois
from fastmob.measures.individual import daily_activity_distribution, diversity, work_location
from fastmob.preprocessing import _transport_mode, predict_transport_mode, trajectory_to_trips
from fastmob.utils._common import _hour_of_day, _skip_missing_coordinates


def _backend(df: pd.DataFrame, backend: str):
    if backend == "polars":
        return pl.from_pandas(df)
    if backend == "pyarrow":
        return pa.Table.from_pandas(df, preserve_index=False)
    return df


def _frame(result) -> pd.DataFrame:
    result = result.df if hasattr(result, "df") else result
    return nw.from_native(result, eager_only=True).to_pandas()


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_coordinates_with_nothing_missing_are_returned_as_they_are(backend):
    df = nw.from_native(_backend(pd.DataFrame({"lat": [1.0, 2.0], "lng": [3.0, 4.0]}), backend), eager_only=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _skip_missing_coordinates(df, "lat", "lng") is df


def test_an_infinite_coordinate_is_not_a_missing_one():
    df = nw.from_native(pd.DataFrame({"lat": [float("inf")], "lng": [0.0]}), eager_only=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _skip_missing_coordinates(df, "lat", "lng").get_column("lat").to_list() == [float("inf")]


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_speeds_with_nothing_missing_are_not_masked(backend, monkeypatch):
    def fail(*args):
        raise AssertionError("no speed is missing")

    monkeypatch.setattr(_transport_mode, "_present_mask", fail)

    result = predict_transport_mode(_backend(pd.DataFrame({"mean_speed_kmh": [3.0, 90.0]}), backend))

    assert _frame(result)["mode"].notna().all()


@pytest.mark.parametrize(
    "backend, dtype",
    [("pandas", "datetime64[ns]"), ("pandas", "timestamp[ns][pyarrow]"), ("polars", None), ("pyarrow", None)],
)
def test_hour_of_day_before_and_after_the_epoch(backend, dtype):
    times = pd.Series(pd.to_datetime(["1969-12-31 23:59:59", "1969-12-31 00:00:00", "2024-01-08 13:30:00", None]))
    frame = pd.DataFrame({"datetime": times.astype(dtype) if dtype else times})

    hours = _hour_of_day(nw.from_native(_backend(frame, backend), eager_only=True), "datetime")

    assert [None if hour is None or pd.isna(hour) else hour for hour in hours.to_list()] == [23, 0, 13, None]


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_diversity_keeps_the_input_order_of_visits_at_the_same_time(backend):
    # Two users, rows interleaved, every visit of a user at one time: the sequence is the row order.
    rows = [(uid, place) for place in "abcabcab" for uid in (2, 1)]
    visits = pd.DataFrame(rows, columns=["uid", "location_id"]).assign(datetime=pd.Timestamp("2024-01-01"))
    in_rows = visits.drop(columns="datetime").sort_values("uid", kind="stable")

    result = _frame(diversity(_backend(visits, backend)))

    pd.testing.assert_frame_equal(result, _frame(diversity(_backend(in_rows, backend))))


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("uid_type", ["str", "category", "int64"])
def test_trips_keep_the_user_of_their_first_point(backend, uid_type):
    # A shuffled index, which the user column must not be aligned on.
    uid = pd.Series(["2", "1", "2", "1", "2"], index=[9, 3, 7, 1, 5]).astype(uid_type)
    traj = pd.DataFrame(
        {"uid": uid, "datetime": pd.date_range("2024-01-01", periods=5, freq="1h"), "lat": [0.0, 1.0, 2.0, 3.0, 4.0]}
    )
    traj["lng"] = 0.0

    trips = _frame(trajectory_to_trips(_backend(traj, backend)))

    assert [str(value) for value in trips["uid"]] == ["1", "2", "2"]
    assert trips["started_at"].tolist() == [pd.Timestamp(f"2024-01-01 0{hour}:00") for hour in (1, 0, 2)]


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_work_location_and_daily_activity_add_no_column_to_the_input(backend):
    visits = pd.DataFrame(
        {
            "uid": ["a"],
            "datetime": pd.to_datetime(["2024-01-08 09:00"]),
            "end_timestamp": pd.to_datetime(["2024-01-08 10:00"]),
            "activity": ["work"],
            "lat": [0.0],
            "lng": [0.0],
        }
    )
    native = _backend(visits, backend)

    assert list(_frame(work_location(native)).columns) == ["uid", "lat", "lng"]
    daily_activity_distribution(native, start_time_col="datetime", end_time_col="end_timestamp")
    assert list(_frame(native).columns) == list(visits.columns)


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_points_all_have_coordinates_or_some_have_none(backend):
    pois = pd.DataFrame({"id": [1, 2], "lat": [0.0, 1.0], "lng": [0.0, 0.0], "name_poi": ["a", "b"]})
    clean = pd.DataFrame({"lat": [0.0, 1.0], "lng": [0.0, 0.0]})
    holed = pd.DataFrame({"lat": [0.0, float("nan")], "lng": [0.0, 0.0]})

    assert _frame(join_with_pois(_backend(clean, backend), pois))["id_poi"].tolist() == [1, 2]
    result = _frame(join_with_pois(_backend(holed, backend), pois))
    assert result["id_poi"].isna().tolist() == [False, True]
    assert result["dist_poi"].isna().tolist() == [False, True]
