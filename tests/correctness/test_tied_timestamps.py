"""Visits with the same timestamp keep their input order, on every dataframe library.

The reference is each function's own result on the same rows already sorted by a stable sort: ties are
then in input order, and there is nothing left for the function to move.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.core import TrajDataFrame
from fastmob.measures.individual import (
    activity_transition_matrix,
    compute_profiles,
    trajectory_entropy,
    trajectory_predictability,
)

LIBRARIES = {"pandas": lambda df: df, "polars": pl.from_pandas, "pyarrow": pa.Table.from_pandas}


def _visits(n: int = 6000) -> pd.DataFrame:
    """Return visits of three users on so few days that nearly every row ties with many others."""
    rng = np.random.default_rng(0)
    start = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 40, n), unit="D")
    return pd.DataFrame(
        {
            "uid": rng.choice(["a", "b", "c"], n),
            "start_timestamp": start,
            "end_timestamp": start + dt.timedelta(hours=5),
            "location_id": rng.integers(0, 12, n),
            "activity": rng.choice(["home", "work", "shop", "park"], n),
        }
    )


def _records(result: object) -> pd.DataFrame:
    """Return a result of any library as a pandas frame."""
    return (
        result
        if isinstance(result, pd.DataFrame)
        else pd.DataFrame(result.to_dict(as_series=False) if isinstance(result, pl.DataFrame) else result.to_pydict())
    )


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.parametrize(
    "measure",
    [
        pytest.param(lambda v: trajectory_entropy(v, timestamp_col="start_timestamp"), id="entropy"),
        pytest.param(lambda v: trajectory_predictability(v, timestamp_col="start_timestamp"), id="predictability"),
        pytest.param(lambda v: activity_transition_matrix(v, timestamp_col="start_timestamp"), id="transitions"),
        pytest.param(lambda v: compute_profiles(v), id="profiles"),
    ],
)
def test_tied_visits_keep_their_input_order(measure, library):
    visits = _visits()
    in_order = visits.sort_values(["uid", "start_timestamp"], kind="stable").reset_index(drop=True)

    result = _records(measure(LIBRARIES[library](visits)))

    pd.testing.assert_frame_equal(result, _records(measure(in_order)), check_dtype=False)


@pytest.mark.parametrize("library", LIBRARIES)
def test_sorting_a_trajectory_keeps_tied_rows_in_input_order(library):
    rows = _visits()
    points = pd.DataFrame(
        {"uid": rows["uid"], "datetime": rows["start_timestamp"], "lat": np.arange(len(rows)) / 1e4, "lng": 0.0}
    )

    result = TrajDataFrame(LIBRARIES[library](points)).sort_by_uid_and_datetime()

    expected = points.sort_values(["uid", "datetime"], kind="stable")["lat"].tolist()
    assert _records(result.df)["lat"].tolist() == expected
