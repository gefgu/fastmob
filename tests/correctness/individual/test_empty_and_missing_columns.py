"""The profiling measures on visits without a user column, and on no visits at all."""

from __future__ import annotations

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.measures.individual import (
    compute_profiles,
    daily_motifs,
    exploration_profiling,
    intermittance_and_degree_of_return,
)

VISITS = pd.DataFrame(
    {
        "uid": ["a", "a"],
        "location_id": [1, 2],
        "purpose": ["HOME", "WORK"],
        "start_timestamp": pd.date_range("2020-01-01", periods=2),
        "end_timestamp": pd.date_range("2020-01-01 05:00", periods=2),
    }
)

EMPTY = {
    "pandas": VISITS.iloc[:0],
    "pandas object": VISITS.iloc[:0].astype({"uid": object, "purpose": object}),
    "polars": pl.from_pandas(VISITS).head(0),
    "pyarrow": pa.Table.from_pandas(VISITS, preserve_index=False).slice(0, 0),
}


def _columns(result) -> list[str]:
    return result.column_names if isinstance(result, pa.Table) else list(result.columns)


@pytest.mark.parametrize("measure", [intermittance_and_degree_of_return, exploration_profiling, compute_profiles])
def test_a_missing_user_column_is_named_in_a_value_error(measure):
    with pytest.raises(ValueError, match="user_id"):
        measure(VISITS.drop(columns="uid"))


@pytest.mark.parametrize("frame", EMPTY.values(), ids=EMPTY)
@pytest.mark.parametrize(
    ("measure", "columns"),
    [
        (
            intermittance_and_degree_of_return,
            ["uid", "intermittency", "degree_of_return", "mean_return", "mean_exploration"],
        ),
        (daily_motifs, ["uid", "date", "motif_id"]),
    ],
)
def test_no_visits_give_an_empty_result(measure, columns, frame):
    result = measure(frame)

    assert len(result) == 0
    assert _columns(result) == columns


@pytest.mark.parametrize("frame", EMPTY.values(), ids=EMPTY)
@pytest.mark.parametrize("measure", [exploration_profiling, compute_profiles])
def test_no_visits_are_too_few_users_to_cluster(measure, frame):
    with pytest.raises(ValueError, match="3 (users|clusters).*got 0|got 0"):
        measure(frame)
