"""The joins hand back ids, names, types and categories exactly as they are held, whatever their type."""

from __future__ import annotations

import datetime as dt
import uuid

import numpy as np
import pandas as pd
import pytest
from fastmob.integration import join_with_events, join_with_pois, join_with_pois_by_category

_T = dt.datetime(2020, 1, 1)  # noqa: DTZ001
_TRAJ = {"datetime": [_T, _T], "lat": [0.0, 1.0], "lng": [0.0, 0.0]}
_PLACES = {"lat": [0.0, 1.0], "lng": [0.0, 0.0]}
_UUIDS = [uuid.UUID(int=1), uuid.UUID(int=2)]


def _frame(backend: str, data: dict):
    if backend == "pandas":
        return pd.DataFrame(data)
    if backend == "polars":
        pl = pytest.importorskip("polars", reason="Polars not installed")
        return pl.DataFrame(data, strict=False)
    pa = pytest.importorskip("pyarrow")
    return pa.table(data)


def _column(result, name: str) -> list:
    return result[name].to_pylist() if hasattr(result, "column_names") else result[name].to_list()


@pytest.mark.parametrize(
    "ids", [[1, "a"], _UUIDS, [[1], [2, 3]], [(1, 2), (3, 4)]], ids=["mixed", "uuid", "list", "tuple"]
)
def test_pandas_ids_names_and_types_come_back_unchanged(ids):
    traj = _frame("pandas", _TRAJ)
    pois = _frame("pandas", {**_PLACES, "id": ids, "name_poi": ids})
    events = _frame("pandas", {**_PLACES, "datetime": [_T, _T], "event_id": ids, "event_type": ids})

    by_poi = join_with_pois(traj, pois)
    by_event = join_with_events(traj, events)

    for column in (by_poi["id_poi"], by_poi["name_poi"], by_event["event_id"], by_event["event_type"]):
        assert column.to_list() == ids
        assert [type(value) for value in column] == [type(value) for value in ids]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_uuid_ids_stay_uuids(backend):
    traj = _frame(backend, _TRAJ)
    pois = _frame(backend, {**_PLACES, "id": _UUIDS, "name_poi": ["a", "b"]})
    events = _frame(backend, {**_PLACES, "datetime": [_T, _T], "event_id": _UUIDS, "event_type": _UUIDS})

    assert _column(join_with_pois(traj, pois), "id_poi") == _UUIDS
    assert _column(join_with_events(traj, events), "event_id") == _UUIDS


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("categories", [[1.0, np.nan], [1, None]], ids=["nan", "null"])
def test_missing_category_gets_an_empty_column_pair(backend, categories):
    pois = _frame(backend, {**_PLACES, "id": [10, 11], "type_poi": categories})

    result = join_with_pois_by_category(_frame(backend, _TRAJ), pois)

    columns = result.column_names if backend == "pyarrow" else list(result.columns)
    assert columns[3:] == ["id_1.0", "dist_1.0", "id_nan", "dist_nan"]
    assert _column(result, "id_1.0") == [10, 10]
    assert _column(result, "id_nan") == [None, None]
    assert _column(result, "dist_nan") == [np.inf, np.inf]


def test_nullable_integer_category():
    pois = pd.DataFrame({**_PLACES, "id": [10, 11], "type_poi": pd.array([1, None], dtype="Int64")})

    result = join_with_pois_by_category(pd.DataFrame(_TRAJ), pois)

    assert result["id_nan"].to_list() == [None, None]
    assert result["dist_nan"].to_list() == [np.inf, np.inf]


def test_datetime_categories_keep_numpy_column_names_and_nat_is_empty():
    pois = pd.DataFrame({**_PLACES, "id": [10, 11], "type_poi": pd.to_datetime(["2020-01-01", None])})

    result = join_with_pois_by_category(pd.DataFrame(_TRAJ), pois)

    assert list(result.columns)[3:] == [
        "id_2020-01-01T00:00:00.000000000",
        "dist_2020-01-01T00:00:00.000000000",
        "id_NaT",
        "dist_NaT",
    ]
    assert result["id_NaT"].to_list() == [None, None]


def test_uuid_categories():
    pois = pd.DataFrame({**_PLACES, "id": [10, 11], "type_poi": _UUIDS})

    result = join_with_pois_by_category(pd.DataFrame(_TRAJ), pois)

    assert result[f"id_{_UUIDS[0]}"].to_list() == [10, 10]
    assert result[f"id_{_UUIDS[1]}"].to_list() == [11, 11]


def test_list_categories_match_nothing_on_pandas():
    pois = pd.DataFrame({**_PLACES, "id": [10, 11], "type_poi": [[1], [2, 3]]})

    result = join_with_pois_by_category(pd.DataFrame(_TRAJ), pois)

    assert result["id_[1]"].to_list() == [None, None]
    assert result["dist_[2, 3]"].to_list() == [np.inf, np.inf]


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize(
    "event_hours", [[0, 5], [1, 5], [30, 31], []], ids=["first-matches", "first-misses", "none-match", "no-events"]
)
@pytest.mark.parametrize("values", [["e0", "e1"], [7, 8], [None, "e1"]], ids=["str", "int", "null-first"])
def test_event_columns_have_the_type_of_the_events(backend, event_hours, values):
    hour = dt.timedelta(hours=1)
    traj = _frame(backend, {"datetime": [_T, _T + 5 * hour], "lat": [0.0, 0.0], "lng": [0.0, 0.0]})
    events = _frame(
        backend,
        {"lat": [0.0, 0.0], "lng": [0.0, 0.0], "datetime": [_T, _T], "event_id": values, "event_type": values},
    )
    hours = [_T + offset * hour for offset in event_hours]
    if backend == "polars":
        pl = pytest.importorskip("polars", reason="Polars not installed")
        expected_type = events.schema["event_id"]
        events = events.head(len(hours)).with_columns(pl.Series("datetime", hours, dtype=events.schema["datetime"]))
    else:
        pa = pytest.importorskip("pyarrow")
        expected_type = events.schema.field("event_id").type
        events = events.slice(0, len(hours)).set_column(2, "datetime", pa.array(hours, events.schema.field(2).type))

    result = join_with_events(traj, events, time_window_s=60)

    for column in ("event_id", "event_type"):
        found = result.schema[column] if backend == "polars" else result.schema.field(column).type
        assert found == expected_type
    matched = {hour_: value for hour_, value in zip(event_hours, values)}
    assert _column(result, "event_id") == [matched.get(0), matched.get(5)]
