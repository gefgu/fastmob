"""Explicit column names that do not exist, and coordinates written as padded strings."""

from __future__ import annotations

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.core import TrajDataFrame
from fastmob.integration import join_with_pois
from fastmob.measures.individual import jump_lengths
from fastmob.preprocessing import compress


def _trajectory() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "uid": ["a", "a"],
            "datetime": pd.date_range("2020-01-01", periods=2, freq="h"),
            "lat": [0.0, 1.0],
            "lng": [0.0, 1.0],
        }
    )


@pytest.mark.parametrize(
    ("function", "argument"),
    [(compress, "lat_col"), (compress, "lng_col"), (jump_lengths, "lat_col"), (jump_lengths, "datetime_col")],
)
def test_unknown_column_name_is_named_in_a_value_error(function, argument):
    with pytest.raises(ValueError, match="'nope' not found"):
        function(_trajectory(), **{argument: "nope"})


def test_join_accepts_coordinate_strings_with_surrounding_spaces():
    pois = pd.DataFrame({"lat": ["1 "], "lng": [" 1"], "id": [7], "name_poi": ["x"]})

    result = join_with_pois(_trajectory(), pois)

    assert result["id_poi"].tolist() == [7, 7]


@pytest.mark.parametrize("library", [pd.DataFrame, pl.DataFrame, pa.table], ids=["pandas", "polars", "pyarrow"])
def test_renaming_onto_a_column_the_data_already_has_is_an_error(library):
    columns = {"lat": [1.0], "lat2": [2.0], "lng": [0.0], "datetime": ["2020-01-01"]}
    with pytest.raises(ValueError, match="already has a column 'lat'"):
        TrajDataFrame(library(columns), latitude="lat2")


def test_two_columns_given_the_same_role_are_an_error():
    rows = pd.DataFrame({"a": [1.0], "lng": [0.0], "datetime": ["2020-01-01"]})
    with pytest.raises(ValueError, match="more than one column"):
        TrajDataFrame(rows, latitude="a", longitude="a")


@pytest.mark.parametrize("library", [pd.DataFrame, pl.DataFrame, pa.table], ids=["pandas", "polars", "pyarrow"])
def test_column_names_can_be_swapped(library):
    swapped = library({"lat": [5.0], "lng": [50.0], "datetime": ["2020-01-01"]})

    result = TrajDataFrame(swapped, latitude="lng", longitude="lat")

    assert (result.df["lat"][0], result.df["lng"][0]) in [(50.0, 5.0), (pa.scalar(50.0), pa.scalar(5.0))]
