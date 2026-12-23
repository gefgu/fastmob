"""A dictionary id column may list one value twice. The two entropies of locations keep its type, as they always have."""

import pandas as pd
import pyarrow as pa
import pytest
from fastmob.measures import individual


@pytest.mark.parametrize("name", ["random_entropy", "uncorrelated_entropy"])
def test_the_entropy_of_ids_from_a_dictionary_with_a_repeated_value_keeps_the_type(name):
    uid = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 2], pa.int32()), pa.array(["a", "a", "b"]))
    table = pa.table(
        {
            "uid": uid,
            "datetime": pd.date_range("2020-01-01", periods=4, freq="h"),
            "lat": [0.0, 1.0, 2.0, 3.0],
            "lng": [0.0] * 4,
        }
    )

    result = getattr(individual, name)(table)

    assert result.column("uid").type == uid.type
    assert result.column("uid").to_pylist() == ["a", "b"]
    assert result.column(name).to_pylist() == [1.0, 1.0]
