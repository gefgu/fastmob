"""Ids may be categorical (dictionary-encoded) or of mixed Python types.

Every public call must give the same values for such ids as for plain strings, on every backend.
"""

from __future__ import annotations

import uuid
import warnings
from functools import cached_property

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import preprocessing
from fastmob.core import Staypoints, TrajDataFrame
from fastmob.measures import individual

from tests.golden import snapshot

BACKENDS = ["pandas", "polars", "pyarrow"]
ID_COLUMNS = ("uid", "user_id", "location_id", "purpose")


def _to_backend(df: pd.DataFrame, backend: str, *, categorical: bool):
    ids = [column for column in ID_COLUMNS if column in df.columns]
    if backend == "polars":
        frame = pl.from_pandas(df)
        strings = [column for column in ids if frame.schema[column] == pl.String]
        return frame.with_columns(pl.col(strings).cast(pl.Categorical)) if categorical and strings else frame
    if backend == "pyarrow":
        table = pa.Table.from_pandas(df, preserve_index=False)
        for column in ids if categorical else []:
            table = table.set_column(
                table.column_names.index(column), column, table.column(column).combine_chunks().dictionary_encode()
            )
        return table
    return df.astype({column: "category" for column in ids}) if categorical else df


class _Frames(snapshot._Context):
    """The golden fixtures with plain or categorical ids."""

    def __init__(self, backend: str, *, categorical: bool):
        super().__init__("presorted")
        self.backend, self.categorical = backend, categorical

    def _frame(self, df):
        return _to_backend(df, self.backend, categorical=self.categorical)

    @cached_property
    def staypoints(self):
        frame = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
        return Staypoints(self._frame(frame[["uid", "lat", "lng", "started_at", "finished_at"]]))


CONTEXT_CALLS = {
    name: call
    for name, call in snapshot._context_calls().items()
    if not name.startswith(("common_part", "compare", "wasser"))
}


def _to_enum(df: pd.DataFrame) -> pl.DataFrame:
    frame = pl.from_pandas(df)
    ids = [column for column in ID_COLUMNS if column in frame.columns and frame.schema[column] == pl.String]
    return frame.with_columns(
        frame.get_column(column).cast(pl.Enum(sorted(frame.get_column(column).drop_nulls().unique()))) for column in ids
    )


class _EnumFrames(_Frames):
    """The golden fixtures as Polars frames with `polars.Enum` ids."""

    def __init__(self):
        super().__init__("polars", categorical=False)

    def _frame(self, df):
        return _to_enum(df)


def _values(result):
    """Column names and sorted rows of a result: the column types are expected to differ."""

    def normalise(value):
        if isinstance(value, dict) and "rows" in value:
            return {"columns": value["columns"], "rows": sorted(map(normalise, value["rows"]), key=repr)}
        if isinstance(value, dict):
            return {key: normalise(item) for key, item in value.items() if key != "arrow"}
        if isinstance(value, list):
            return [normalise(item) for item in value]
        return value

    return normalise(snapshot._plain(result))


def _call(fn, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _values(fn(data))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", snapshot._traj_calls())
def test_trajectory_call_accepts_categorical_ids(name, backend):
    fn = snapshot._traj_calls()[name]
    try:
        expected = _call(fn, _Frames(backend, categorical=False).dwell)
    except Exception:  # noqa: BLE001 - what plain strings cannot do either is not about id types
        pytest.skip("fails with plain string ids too")

    assert _call(fn, _Frames(backend, categorical=True).dwell) == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", CONTEXT_CALLS)
def test_other_call_accepts_categorical_ids(name, backend):
    fn = CONTEXT_CALLS[name]
    try:
        expected = _call(fn, _Frames(backend, categorical=False))
    except Exception:  # noqa: BLE001 - as above
        pytest.skip("fails with plain string ids too")

    assert _call(fn, _Frames(backend, categorical=True)) == expected


@pytest.mark.parametrize("name", snapshot._traj_calls())
def test_trajectory_call_accepts_enum_ids(name):
    fn = snapshot._traj_calls()[name]
    try:
        expected = _call(fn, _Frames("polars", categorical=False).dwell)
    except Exception:  # noqa: BLE001 - what plain strings cannot do either is not about id types
        pytest.skip("fails with plain string ids too")

    assert _call(fn, _EnumFrames().dwell) == expected


@pytest.mark.parametrize("name", CONTEXT_CALLS)
def test_other_call_accepts_enum_ids(name):
    fn = CONTEXT_CALLS[name]
    try:
        expected = _call(fn, _Frames("polars", categorical=False))
    except Exception:  # noqa: BLE001 - as above
        pytest.skip("fails with plain string ids too")

    assert _call(fn, _EnumFrames()) == expected


def test_compute_profiles_keeps_an_enum_user_column():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = individual.compute_profiles(_to_enum(snapshot._visits()))

    assert result.schema["uid"] == pl.Enum(sorted(snapshot._visits()["uid"].unique()))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "call",
    [individual.jump_lengths, individual.radius_of_gyration, individual.home_location, preprocessing.stay_locations],
)
def test_output_uid_stays_categorical(call, backend):
    result = call(_to_backend(snapshot._dwell(), backend, categorical=True))

    if backend == "pyarrow":
        assert pa.types.is_dictionary(result.schema.field("uid").type)
    elif backend == "polars":
        assert result.schema["uid"] == pl.Categorical
    else:
        assert isinstance(result["uid"].dtype, pd.CategoricalDtype)


def _mixed(df: pd.DataFrame, ids: dict) -> pd.DataFrame:
    return df.assign(uid=pd.Series([ids[uid] for uid in df["uid"]], dtype=object))


@pytest.mark.parametrize(
    "ids",
    [
        {f"u{i}": value for i, value in enumerate([1, "a", 2, "b", 3.5, "c"])},
        {f"u{i}": uuid.UUID(int=i) for i in range(6)},
    ],
    ids=["mixed", "uuid"],
)
@pytest.mark.parametrize(
    "call",
    [
        individual.jump_lengths,
        individual.radius_of_gyration,
        individual.home_location,
        individual.number_of_visits,
        individual.recency_rank,
        preprocessing.stay_locations,
        preprocessing.trajectory_to_od,
        preprocessing.cluster,
    ],
)
def test_mixed_type_ids_are_told_apart(call, ids):
    df = snapshot._dwell().sample(frac=1.0, random_state=2).reset_index(drop=True)
    expected = _call(call, _mixed(df, {uid: str(value) for uid, value in ids.items()}))

    assert _call(call, _mixed(df, ids)) == expected


def test_ids_with_the_same_text_are_rejected():
    df = _mixed(snapshot._dwell(), {f"u{i}": value for i, value in enumerate([1, "1", 2, "b", 3, "c"])})

    with pytest.raises(ValueError, match="mixes types"):
        individual.jump_lengths(df)


def test_wrapper_accepts_categorical_uid():
    df = _to_backend(snapshot._dwell(), "pandas", categorical=True)

    assert len(TrajDataFrame(df).jump_lengths()) == df["uid"].nunique()


def test_categorical_uid_with_unused_and_unordered_categories():
    df = snapshot._dwell().sample(frac=1.0, random_state=1).reset_index(drop=True)
    expected = individual.radius_of_gyration(df).sort_values("uid")
    categories = ["unused", "u5", "u1", "u3", "u0", "u4", "u2"]
    result = individual.radius_of_gyration(df.assign(uid=pd.Categorical(df["uid"], categories=categories)))
    result = result.assign(uid=result["uid"].astype(str)).sort_values("uid")

    np.testing.assert_allclose(result["radius_of_gyration"].to_numpy(), expected["radius_of_gyration"].to_numpy())
    assert result["uid"].tolist() == expected["uid"].tolist()
