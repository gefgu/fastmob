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
from fastmob import preprocessing
from fastmob.measures import collective, individual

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
