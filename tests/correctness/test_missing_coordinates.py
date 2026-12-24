"""One rule for missing coordinates in number_of_visits and the location measures: the row is skipped, with one
warning that counts the skipped rows.

A missing coordinate is a null or a NaN; Polars and PyArrow keep the two apart, and both must be skipped.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import network, preprocessing
from fastmob.core import Staypoints
from fastmob.measures import collective, individual
from fastmob.measures.fitting import fit_visitation_law

from tests.golden import snapshot

MISSING_ROWS = [0, 3, 25, 26]
BACKENDS = ["pandas", "polars", "pyarrow"]

CALLS = {
    "number_of_visits": individual.number_of_visits,
    "number_of_locations": individual.number_of_locations,
    "location_frequency": individual.location_frequency,
    "frequency_rank": individual.frequency_rank,
    "recency_rank": individual.recency_rank,
    "random_entropy": individual.random_entropy,
    "uncorrelated_entropy": individual.uncorrelated_entropy,
    "individual_mobility_network": individual.individual_mobility_network,
    "home_location": individual.home_location,
    "work_location": individual.work_location,
    "max_distance_from_home": individual.max_distance_from_home,
    "homes_per_location": collective.homes_per_location,
    "visits_per_time_unit": collective.visits_per_time_unit,
    "random_location_entropy": collective.random_location_entropy,
    "uncorrelated_location_entropy": collective.uncorrelated_location_entropy,
    "cluster": preprocessing.cluster,
}


def _to_backend(columns: dict[str, list], backend: str):
    if backend == "polars":
        return pl.DataFrame(columns)
    if backend == "pyarrow":
        return pa.table(columns)
    return pd.DataFrame(columns)


def _run(fn, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(data)
    return result, [str(w.message) for w in caught if "missing coordinate" in str(w.message)]


def _plain(result):
    """Comparable form of a result, with rows sorted because row order is not under test here."""
    plain = snapshot._plain(result)
    if isinstance(plain, dict) and "rows" in plain:
        return {"columns": plain["columns"], "rows": sorted(plain["rows"], key=repr)}
    return plain


@pytest.mark.parametrize("missing", [None, np.nan], ids=["null", "nan"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", sorted(CALLS))
def test_skips_rows_without_coordinates(name, backend, missing):
    base = snapshot._dwell()[["uid", "datetime", "lat", "lng"]]
    dirty = {column: base[column].tolist() for column in base.columns}
    for position, row in enumerate(MISSING_ROWS):
        dirty["lat" if position % 2 else "lng"][row] = missing
    clean = {column: [v for i, v in enumerate(values) if i not in MISSING_ROWS] for column, values in dirty.items()}
    fn = CALLS[name]

    expected, _ = _run(fn, _to_backend(clean, backend))
    result, messages = _run(fn, _to_backend(dirty, backend))

    assert _plain(result) == _plain(expected)
    assert messages == [f"Skipped {len(MISSING_ROWS)} row(s) with a missing coordinate."]


def test_no_warning_with_every_coordinate_present():
    _, messages = _run(individual.number_of_visits, snapshot._dwell())
    assert messages == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_homes_per_location_counts_no_home_for_a_user_without_coordinates(backend):
    visits = {
        "uid": ["a", "z"],
        "datetime": [pd.Timestamp("2020-01-01 01:00")] * 2,
        "lat": [1.0, np.nan],
        "lng": [2.0, np.nan],
    }

    result, _ = _run(collective.homes_per_location, _to_backend(visits, backend))

    assert _plain(result)["rows"] == [[1.0, 2.0, 1]]


def _column(result, name: str) -> list:
    """The values of a column in any backend, None for the missing ones."""
    values = result[name].to_pylist() if isinstance(result, pa.Table) else result[name].to_list()
    return [None if pd.isna(value) else value for value in values]


# A NaN in a Polars or PyArrow column is not a null there; both are missing.
def _with_missing(columns: dict[str, list], backend: str, missing):
    if backend == "polars":
        return pl.DataFrame(columns, strict=False, nan_to_null=False)
    if backend == "pyarrow":
        return pa.table({name: pa.array(values) for name, values in columns.items()})
    return pd.DataFrame(columns)


@pytest.mark.parametrize("missing", [None, np.nan], ids=["null", "nan"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_point_without_a_cell_has_a_null_one(backend, missing):
    points = {"lat": [0.0, missing, float("inf"), 0.5], "lng": [0.0, 0.0, 0.0, 0.0]}
    clean = preprocessing.latlng_to_h3(pd.DataFrame({"lat": [0.0, 0.5], "lng": [0.0, 0.0]}))
    first, last = clean["h3_cell"].to_list()

    result = preprocessing.latlng_to_h3(_with_missing(points, backend, missing))

    assert _column(result, "h3_cell") == [first, None, None, last]


@pytest.mark.parametrize("missing", [None, np.nan], ids=["null", "nan"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_one_missing_coordinate_leaves_the_other_cells_exact(backend, missing):
    visits = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
    visits = visits[["uid", "lat", "lng", "started_at", "finished_at"]]
    dirty = {column: visits[column].tolist() for column in visits.columns}
    dirty["lat"][3] = missing
    clean = visits.drop(index=3)
    expected_locations, expected = Staypoints(clean).generate_global_locations(9)

    locations, assigned = Staypoints(_with_missing(dirty, backend, missing)).generate_global_locations(9)

    cells = _column(assigned.df, "location_id")
    assert cells[:3] + cells[4:] == expected.df["location_id"].to_list()
    assert cells[3] is None
    assert sorted(_column(locations.df, "location_id")) == sorted(expected_locations.df["location_id"].to_list())
    for measure in (collective.interest_network, collective.build_stvd):
        assert len(measure(assigned, locations)) == len(measure(expected, expected_locations))
    fitted = fit_visitation_law(assigned, locations=locations)
    reference = fit_visitation_law(expected, locations=expected_locations)
    assert (fitted.eta, fitted.mu) == (reference.eta, reference.mu)


@pytest.mark.parametrize("missing", [None, np.nan], ids=["null", "nan"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_snapping_a_point_without_coordinates_finds_no_node(backend, missing):
    points = {"lat": [0.0, missing, 0.5], "lng": [0.0, 0.0, 0.0]}
    nodes = {"node_idx": [0, 1, 2], "lat": [missing, 0.0, 0.5], "lng": [0.0, 0.0, 0.0]}

    result = network.snap_locations_to_graph(
        _with_missing(points, backend, missing), _with_missing(nodes, backend, missing), max_distance_m=1000.0
    )

    assert result.to_pylist() == [1, -1, 2]


@pytest.mark.parametrize("missing", [None, np.nan], ids=["null", "nan"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_cdr_tables_skip_rows_without_coordinates(backend, missing):
    records = {
        "user_id": ["a"] * 6,
        "timestamp": [pd.Timestamp(f"2020-01-01 0{hour}:00") for hour in range(6)],
        "venue_id": ["v", "v", "w", "w", "x", "x"],
        "lat": [0.0, 0.0, missing, 0.1, 0.2, 0.2],
        "lon": [0.0] * 6,
    }

    def visitation(data):
        return preprocessing.cdr_to_visitation_df(data, venue_column="venue_id", lon_column="lon")

    result, messages = _run(visitation, _with_missing(records, backend, missing))

    assert _column(result, "area") == ["v", "w", "x"]
    assert messages == ["Skipped 1 row(s) with a missing coordinate."]

    stays = visitation(pd.DataFrame(records).dropna())
    stays.loc[1, "lat"] = np.nan
    if backend == "polars":
        holed = pl.from_pandas(stays, nan_to_null=missing is None)
    elif backend == "pyarrow":
        holed = pa.Table.from_pandas(stays, preserve_index=False)
        column = pa.array(stays["lat"].to_numpy(), from_pandas=missing is None)
        holed = holed.set_column(holed.column_names.index("lat"), "lat", column)
    else:
        holed = stays
    trips, messages = _run(preprocessing.cdr_to_trips_df, holed)

    assert _column(trips, "origin_area") == ["v"]
    assert _column(trips, "destination_area") == ["x"]
    assert messages == ["Skipped 1 row(s) with a missing coordinate."]
