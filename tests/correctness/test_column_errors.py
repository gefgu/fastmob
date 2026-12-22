"""Explicit column names that do not exist, and coordinates written as padded strings."""

from __future__ import annotations

import pandas as pd
import pytest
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
