"""Ids may be categorical (dictionary-encoded) or of mixed Python types.

Every public call must give the same values for such ids as for plain strings, on every backend.
"""

from __future__ import annotations

import dataclasses
import sys
import uuid
import warnings
from decimal import Decimal
from functools import cached_property, partial
from typing import get_args

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import preprocessing, privacy, social
from fastmob.core import Staypoints, TrajDataFrame
from fastmob.core.base import BaseDataFrame
from fastmob.measures import individual
from fastmob.measures.evaluation import compare_to
from fastmob.measures.individual.mobility_profiling import COLD_START_STRATEGIES
from fastmob.models import NextLocationPredictor
from fastmob.network import RoadNetwork
from fastmob.trajectory import cluster_trajectory_shapes_from_segments
from fastmob.utils._common import _grouping_array, _nested_keys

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


def _map_tables(result: object, change) -> object:
    """Return a result with ``change`` applied to every table and Arrow array it holds.

    Looks inside tuples, lists, dicts, dataclasses and dataframe wrappers, which `_values` reads poorly or not at all.
    """
    if isinstance(result, (tuple, list)):
        items = [_map_tables(item, change) for item in result]
        return type(result)(*items) if hasattr(result, "_fields") else type(result)(items)
    if isinstance(result, dict):
        return {key: _map_tables(value, change) for key, value in result.items()}
    if dataclasses.is_dataclass(result):
        fields = {f.name: _map_tables(getattr(result, f.name), change) for f in dataclasses.fields(result)}
        return dataclasses.replace(result, **fields)
    if isinstance(result, BaseDataFrame):
        return change(result.df)
    if isinstance(result, pa.Array):
        return change(pa.table({"ids": result})).column("ids")
    return change(result) if isinstance(result, (pl.DataFrame, pa.Table)) else result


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
        return _values(_map_tables(fn(data), lambda table: table))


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


@pytest.mark.parametrize("backend", [*BACKENDS, "enum"])
@pytest.mark.parametrize("strategy", get_args(COLD_START_STRATEGIES))
@pytest.mark.parametrize("measure", [individual.intermittance_and_degree_of_return, individual.exploration_profiling])
def test_cold_start_strategies_accept_categorical_ids(measure, strategy, backend):
    fn = partial(measure, cold_start_strategy=strategy)
    visits = snapshot._visits()
    if backend == "enum":
        plain, categorical = pl.from_pandas(visits), _to_enum(visits)
    else:
        plain = _to_backend(visits, backend, categorical=False)
        categorical = _to_backend(visits, backend, categorical=True)

    assert _call(fn, categorical) == _call(fn, plain)


class _UuidFrames(_Frames):
    """The golden fixtures as PyArrow tables whose user ids are UUIDs, or their 16 bytes."""

    def __init__(self, ids: str):
        super().__init__("pyarrow", categorical=False)
        self.ids = ids

    def _frame(self, df):
        table = pa.Table.from_pandas(df, preserve_index=False)
        for column in {"uid", "user_id"} & set(table.column_names):
            values = [uuid.uuid5(uuid.NAMESPACE_OID, str(value)).bytes for value in table.column(column).to_pylist()]
            ids = pa.array(values, pa.binary() if self.ids == "binary" else pa.binary(16))
            ids = pa.ExtensionArray.from_storage(pa.uuid(), ids) if self.ids == "uuid" else ids
            table = table.set_column(table.column_names.index(column), column, ids)
        return table


def _hex_ids(result: object, ids_type: pa.DataType) -> object:
    """Return a result with every id column of type ``ids_type`` written as hex, so that two types compare.

    Fails on an id column of the other type: a result has to give the ids back as it got them.
    """
    return _map_tables(result, partial(_hex_table, ids_type=ids_type))


def _hex_table(table: object, ids_type: pa.DataType) -> object:
    if not isinstance(table, pa.Table):
        return table
    for position, field in enumerate(table.schema):
        if field.type == pa.uuid() or pa.types.is_fixed_size_binary(field.type) or pa.types.is_binary(field.type):
            # The bytes reference may come back as variable-length binary; a UUID result has to stay a UUID.
            assert ids_type != pa.uuid() or field.type == ids_type, field.name
            values = table.column(position).combine_chunks()
            values = values.storage if field.type == pa.uuid() else values
            text = [None if value is None else value.hex() for value in values.to_pylist()]
            table = table.set_column(position, field.name, pa.array(text, pa.string()))
    return table


def _check_uuid_call(fn, dwell: bool) -> None:
    """Compare ``fn`` on UUID ids, and on their 16 bytes, with ``fn`` on the same bytes as variable-length binary.

    The three sort alike, and every call reads variable-length binary.
    """
    reference = _UuidFrames("binary")
    expected = _call(lambda data: _hex_ids(fn(data), pa.binary()), reference.dwell if dwell else reference)

    for kind, ids_type in (("fixed", pa.binary(16)), ("uuid", pa.uuid())):
        typed = _UuidFrames(kind)
        actual = _call(lambda data, kept=ids_type: _hex_ids(fn(data), kept), typed.dwell if dwell else typed)

        assert _without_types(actual) == _without_types(expected), kind


@pytest.mark.parametrize("name", snapshot._traj_calls())
def test_trajectory_call_accepts_uuid_ids(name):
    _check_uuid_call(snapshot._traj_calls()[name], dwell=True)


@pytest.mark.parametrize("name", CONTEXT_CALLS)
def test_other_call_accepts_uuid_ids(name):
    _check_uuid_call(CONTEXT_CALLS[name], dwell=False)


@pytest.mark.parametrize(
    "call",
    [individual.jump_lengths, individual.radius_of_gyration, individual.home_location, preprocessing.stay_locations],
)
def test_output_uid_stays_a_uuid(call):
    result = call(_UuidFrames("uuid").dwell)

    assert result.schema.field("uid").type == pa.uuid()


NESTED = ["struct", "list"]


class _NestedFrames(_Frames):
    """The golden fixtures whose user ids are one-field structs or one-element lists."""

    def __init__(self, backend: str, kind: str):
        super().__init__(backend, categorical=False)
        self.kind_of_id = kind

    def _frame(self, df):
        names = sorted({"uid", "user_id"} & set(df.columns))
        table = pa.Table.from_pandas(df, preserve_index=False)
        for name in names:
            values = table.column(name).combine_chunks()
            if self.kind_of_id == "struct":
                ids = pa.StructArray.from_arrays([values], ["a"])
            else:
                ids = pa.ListArray.from_arrays(pa.array(range(len(values) + 1), pa.int32()), values)
            table = table.set_column(table.column_names.index(name), name, ids)
        return pl.from_arrow(table) if self.backend == "polars" else table


def _unnested(result: object) -> object:
    """Return a result with its struct and list id columns reduced to the value inside.

    Fails on a user column that lost its type: a result has to give the ids back as it got them.
    """
    return _map_tables(result, _unnested_table)


def _unnested_table(table: object) -> object:
    if isinstance(table, pl.DataFrame):
        for name, dtype in table.schema.items():
            # An empty result has no id to give back.
            assert name not in ("uid", "user_id") or dtype in (pl.Struct, pl.List) or table.is_empty(), (name, dtype)
            if dtype == pl.Struct and [field.name for field in dtype.fields] == ["a"]:
                table = table.with_columns(pl.col(name).struct.field("a").alias(name))
            elif dtype == pl.List(pl.String):
                table = table.with_columns(pl.col(name).list.first())
        return table
    for position, field in enumerate(table.schema):
        nested = pa.types.is_struct(field.type) or pa.types.is_list(field.type) or pa.types.is_large_list(field.type)
        assert field.name not in ("uid", "user_id") or nested or len(table) == 0, (field.name, field.type)
        if not nested or len(table) == 0:
            continue
        values = table.column(position).to_pylist()
        if pa.types.is_struct(field.type) and [child.name for child in field.type] == ["a"]:
            values = [None if value is None else value["a"] for value in values]
        elif pa.types.is_string(field.type.value_type) or pa.types.is_large_string(field.type.value_type):
            values = [None if value is None else value[0] for value in values]
        else:
            continue
        table = table.set_column(position, field.name, pa.array(values, pa.string()))
    return table


def _check_nested_call(fn, dwell: bool, backend: str, kind: str) -> None:
    """Compare ``fn`` on struct or list ids with ``fn`` on the plain ids they hold."""
    plain, nested = _Frames(backend, categorical=False), _NestedFrames(backend, kind)
    expected = _call(fn, plain.dwell if dwell else plain)
    actual = _call(lambda data: _unnested(fn(data)), nested.dwell if dwell else nested)

    assert _without_types(actual) == _without_types(expected)


def _without_types(result):
    """`_values` output without column types: the string columns of the two sides differ in width."""
    if isinstance(result, dict):
        return {key: _without_types(value) for key, value in result.items() if key != "dtypes"}
    if isinstance(result, list):
        return [_without_types(value) for value in result]
    return result


@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize("name", snapshot._traj_calls())
def test_trajectory_call_accepts_nested_ids(name, backend, kind):
    _check_nested_call(snapshot._traj_calls()[name], True, backend, kind)


@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize("name", CONTEXT_CALLS)
def test_other_call_accepts_nested_ids(name, backend, kind):
    _check_nested_call(CONTEXT_CALLS[name], False, backend, kind)


@pytest.mark.parametrize("kind", NESTED)
def test_nested_ids_stay_with_their_rows_when_earlier_users_are_dropped(kind):
    """The first user has no usable row: the others have to keep their own ids, not move up by one."""
    ids = [{"a": value} for value in "abc"] if kind == "struct" else [[value] for value in "abc"]
    visits = pa.table(
        {
            "user_id": ids,
            "venueId": [1, 2, 3],
            "timestamp": pd.to_datetime([None, "2020-01-01 09:00", "2020-01-01 10:00"]),
            "lat": [0.0, 1.0, 2.0],
            "long": [0.0, 1.0, 2.0],
        }
    )

    result = preprocessing.cdr_to_visitation_df(visits)

    assert result.column("user_id").to_pylist() == ids[1:]


@pytest.mark.parametrize("given", ["list", "frame"])
@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_privacy_targets_can_be_nested_ids(backend, kind, given):
    data = _NestedFrames(backend, kind).dwell
    ids = data["uid"].to_list() if backend == "polars" else data.column("uid").to_pylist()
    # Not `Series.unique`: an older Polars has none for lists.
    wanted = [value for row, value in enumerate(ids) if value not in ids[:row]][: 2 if backend == "polars" else 1]
    if given == "frame":
        targets = data[[ids.index(value) for value in wanted]] if backend == "polars" else data.slice(0, 1)
    else:
        targets = wanted

    result = _unnested(privacy.location_risk(data, knowledge_length=2, targets=targets))

    expected = sorted({value["a"] if kind == "struct" else value[0] for value in wanted})
    assert sorted(_values(result)["columns"]) == ["risk", "uid"]
    assert sorted(row[_values(result)["columns"].index("uid")] for row in _values(result)["rows"]) == expected


@pytest.mark.parametrize("uid", [[None, None], [{"a": None}, {"a": None}], [{"a": 1}, {"a": 1}], [[1], [1]]])
def test_road_jumps_join_rows_of_the_same_nested_or_missing_user(uid):
    nodes = pa.table({"node_idx": [0, 1], "lat": [0.0, 0.0], "lng": [0.0, 0.001]})
    edges = pa.table({"from_node": [0], "to_node": [1], "weight_ds": [100], "length_m": [500.0]})
    kind = pl.Struct({"a": pl.Int64}) if uid[0] is None else None
    traj = pl.DataFrame(
        {
            "uid": pl.Series(uid, dtype=kind),
            "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00"]),
            "lat": [0.0, 0.0],
            "lng": [0.0, 0.001],
        }
    )

    jumps = individual.jump_lengths_road(traj, network=RoadNetwork.build(edges, nodes))

    assert jumps.tolist() == [0.5]


@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_next_location_predictor_accepts_nested_ids(backend, kind):
    ids = [{"a": name} for name in "aaaabbbb"] if kind == "struct" else [[name] for name in "aaaabbbb"]
    table = pa.table({"uid": ids, "location_id": [1, 2, 1, 2, 7, 8, 7, 8]})
    plain = pa.table({"uid": list("aaaabbbb"), "location_id": table.column("location_id")})
    frames = [pl.from_arrow(data) if backend == "polars" else data for data in (table, plain)]

    fitted, expected = (NextLocationPredictor(order=1).fit(frame) for frame in frames)

    assert fitted.evaluate() == expected.evaluate() == 1.0
    assert _values(_unnested(fitted.predict_proba(top_k=2))) == _values(expected.predict_proba(top_k=2))


@pytest.mark.parametrize("with_polars", [True, False])
@pytest.mark.parametrize(
    "ids",
    [
        [{"a": "b", "n": 2}, {"a": "a", "n": 9}, None, {"a": "a", "n": None}, {"a": "b", "n": 2}],
        [["b"], ["a", "z"], None, [], ["b"]],
        [[{"a": 1}], [{"a": 0}], None, [], [{"a": 1}]],
    ],
)
def test_nested_ids_are_coded_with_and_without_polars(ids, with_polars, monkeypatch):
    """Polars codes the ids when it is installed; the fallback without it has to tell the same users apart."""
    if not with_polars:
        monkeypatch.setitem(sys.modules, "polars", None)

    codes = _grouping_array(pa.array(ids)).to_pylist()
    keys = _nested_keys(pa.array(ids)).to_pylist()

    for values in (codes, keys):
        assert [value is None for value in values] == [value is None for value in ids]
        assert values[0] == values[4]
        assert len({values[0], values[1], values[3]}) == 3
    assert _grouping_array(pa.array(ids).slice(0, 0)).to_pylist() == []
    assert _nested_keys(pa.array(ids).slice(0, 0)).to_pylist() == []


# Public functions taking user ids that the golden calls leave out.
PRIVACY_CALLS = {
    "home_work_risk": privacy.home_work_risk,
    "home_work_risk_instances": partial(privacy.home_work_risk, force_instances=True),
    **{
        name: partial(getattr(privacy, name), knowledge_length=2)
        for name in (
            "location_frequency_risk",
            "location_probability_risk",
            "location_proportion_risk",
            "location_time_risk",
            "unique_location_risk",
        )
    },
}
SOCIAL_CALLS = {
    name: lambda c, name=name: getattr(social, name)(c.global_locations[1], c.global_locations[0])
    for name in (
        "co_presence_graph_from_staypoints",
        "temporal_graph_from_staypoints",
        "validate_recast_from_staypoints",
    )
}


@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize("name", PRIVACY_CALLS)
def test_privacy_call_accepts_nested_ids(name, backend, kind):
    _check_nested_call(PRIVACY_CALLS[name], True, backend, kind)


@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize("name", SOCIAL_CALLS)
def test_social_call_accepts_nested_ids(name, backend, kind):
    _check_nested_call(SOCIAL_CALLS[name], False, backend, kind)


@pytest.mark.parametrize("name", PRIVACY_CALLS)
def test_privacy_call_accepts_uuid_ids(name):
    _check_uuid_call(PRIVACY_CALLS[name], dwell=True)


@pytest.mark.parametrize("name", SOCIAL_CALLS)
def test_social_call_accepts_uuid_ids(name):
    _check_uuid_call(SOCIAL_CALLS[name], dwell=False)


class _NumberedFrames(_Frames):
    """The golden fixtures whose user ids are numbers, held as ``int64`` or as decimals."""

    def __init__(self, backend: str, type_: pa.DataType):
        super().__init__(backend, categorical=False)
        self.type = type_

    def _frame(self, df):
        table = pa.Table.from_pandas(df, preserve_index=False)
        for name in {"uid", "user_id"} & set(table.column_names):
            numbers = [int.from_bytes(value.encode(), "big") for value in table.column(name).to_pylist()]
            table = table.set_column(table.column_names.index(name), name, pa.array(numbers).cast(self.type))
        return pl.from_arrow(table) if self.backend == "polars" else table


def _as_integers(table: object) -> object:
    """Cast the decimal user column of a result to ``int64``, failing if it lost its type."""
    if isinstance(table, pl.DataFrame):
        for name in {"uid", "user_id"} & set(table.columns):
            assert isinstance(table.schema[name], pl.Decimal) or table.is_empty(), (name, table.schema[name])
        return table.with_columns(pl.col(pl.Decimal).cast(pl.Int64))
    if not isinstance(table, pa.Table):
        return table
    for position, field in enumerate(table.schema):
        assert field.name not in ("uid", "user_id") or pa.types.is_decimal(field.type) or len(table) == 0, field
        if pa.types.is_decimal(field.type):
            table = table.set_column(position, field.name, table.column(position).cast(pa.int64()))
    return table


ALL_CALLS = {
    **{name: (call, True) for name, call in snapshot._traj_calls().items()},
    **{name: (call, False) for name, call in CONTEXT_CALLS.items()},
    **{name: (call, True) for name, call in PRIVACY_CALLS.items()},
    **{name: (call, False) for name, call in SOCIAL_CALLS.items()},
}


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize("name", ALL_CALLS)
def test_call_accepts_decimal_ids(name, backend):
    fn, dwell = ALL_CALLS[name]
    plain, decimal = _NumberedFrames(backend, pa.int64()), _NumberedFrames(backend, pa.decimal128(20, 0))
    expected = _call(fn, plain.dwell if dwell else plain)

    actual = _call(lambda data: _map_tables(fn(data), _as_integers), decimal.dwell if dwell else decimal)

    assert _without_types(actual) == _without_types(expected)


# Floats inside a struct or list id: NaN names one user, and so do the two signed zeros.
def _float_id_table(kind: str, values: list[float]) -> pa.Table:
    ids = [{"x": value} for value in values] if kind == "struct" else [[value] for value in values]
    positions = [float(row) for row in range(len(ids))]
    return pa.table(
        {"uid": ids, "datetime": _hours(0), "lat": positions, "lng": positions, "location_id": [1, 1, 2, 3, 4, 5]}
    )


def _hours(minute: int) -> pd.DatetimeIndex:
    """Six rows' times, the first one missing."""
    return pd.to_datetime([None, *(f"2020-01-01 {hour:02}:{minute:02}" for hour in (9, 10, 12, 13, 14))])


ODD_FLOATS = {"nan": [float("nan")] * 4 + [1.0] * 2, "signed zeros": [-0.0, 0.0, 0.0, 0.0, 1.0, 1.0]}


def _frame_of(table: pa.Table, backend: str):
    return pl.from_arrow(table) if backend == "polars" else table


def _column_list(result, name: str) -> list:
    result = getattr(result, "df", result)
    return result.column(name).to_pylist() if isinstance(result, pa.Table) else result.get_column(name).to_list()


@pytest.mark.parametrize("zone", ODD_FLOATS)
@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_float_inside_a_nested_id_names_one_user(backend, kind, zone):
    data = _frame_of(_float_id_table(kind, ODD_FLOATS[zone]), backend)

    assert len(_column_list(privacy.location_risk(data, knowledge_length=1), "uid")) == 2
    for measure in (individual.intermittance_and_degree_of_return, individual.trajectory_entropy):
        ids = _column_list(measure(data), "uid")
        assert len(ids) == 2
        assert None not in ids


@pytest.mark.parametrize("zone", ODD_FLOATS)
@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_cdr_tables_keep_a_nested_float_id(backend, kind, zone):
    table = _float_id_table(kind, ODD_FLOATS[zone])
    stays = pa.table(
        {
            "user_id": table["uid"],
            "area": [1, 2, 3, 4, 5, 6],
            "lat": table["lat"],
            "lon": table["lng"],
            "start_timestamp": table["datetime"],
            "end_timestamp": _hours(10),
            "purpose": ["a"] * 6,
        }
    )
    records = pa.table(
        {
            "user_id": table["uid"],
            "venueId": [1, 2, 3, 4, 5, 6],
            "timestamp": table["datetime"],
            "lat": table["lat"],
            "long": table["lng"],
        }
    )

    trips = preprocessing.cdr_to_trips_df(_frame_of(stays, backend))
    visits = preprocessing.cdr_to_visitation_df(_frame_of(records, backend))

    # The first row has no time: the first user has three rows left, so two trips, and the second user one.
    assert sorted(_column_list(trips, "trip_number")) == [1, 1, 2]
    assert None not in _column_list(trips, "user_id")
    assert None not in _column_list(visits, "user_id")


@pytest.mark.parametrize("target", [0.0, -0.0])
@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_privacy_target_matches_either_signed_zero(backend, kind, target):
    data = _frame_of(_float_id_table(kind, ODD_FLOATS["signed zeros"]), backend)
    wanted = {"x": target} if kind == "struct" else [target]

    result = privacy.location_risk(data, knowledge_length=1, targets=[wanted])

    assert len(_column_list(result, "uid")) == 1


@pytest.mark.parametrize("with_polars", [True, False])
@pytest.mark.parametrize("kind", NESTED)
def test_nested_float_ids_are_coded_with_and_without_polars(kind, with_polars, monkeypatch):
    values = [float("nan"), -0.0, 2.0, None, float("nan"), 0.0]
    ids = pa.array([{"x": value} for value in values] if kind == "struct" else [[value] for value in values])
    if not with_polars:
        monkeypatch.setitem(sys.modules, "polars", None)

    codes = _grouping_array(ids).to_pylist()
    keys = _nested_keys(ids).to_pylist()

    for coded in (codes, keys):
        assert coded[0] == coded[4]
        assert coded[1] == coded[5]
        assert len(set(coded)) == 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_privacy_assesses_a_nan_user_as_other_measures_count_it(backend):
    nan = float("nan")
    columns = {
        "uid": [nan] * 3 + [1.0] * 3,
        "datetime": pd.date_range("2020-01-01", periods=6, freq="h"),
        "lat": [float(row) for row in range(6)],
        "lng": [1.0] * 6,
    }
    makers = {"pandas": pd.DataFrame, "polars": partial(pl.DataFrame, nan_to_null=False), "pyarrow": pa.table}
    data = makers[backend](columns)

    risk = privacy.location_risk(data, knowledge_length=1)
    visits = individual.number_of_visits(data)

    assert len(risk) == len(visits) == 2


@pytest.mark.parametrize("version", ["1.0.0", "1.12.0"])
def test_nested_ids_are_coded_in_python_with_an_old_polars(version, monkeypatch):
    """Polars panics when it ranks lists before 1.17, and 1.0 gives a null struct a code."""

    def panic(*args, **kwargs):
        raise AssertionError("an old Polars must not be asked")

    monkeypatch.setattr(pl, "__version__", version)
    monkeypatch.setattr(pl, "from_arrow", panic)

    assert _grouping_array(pa.array([["b"], None, ["a"]])).to_pylist() == [1, None, 0]


@pytest.mark.parametrize("ids", [[[], ["a"]], [[{"a": 1}], [{"a": 2}]], [{"a": []}, {"a": ["b"]}]])
def test_shape_clusters_of_segments_accept_any_nested_id(ids):
    traj = pl.DataFrame(
        {
            "uid": pl.Series([ids[0]] * 3 + [ids[1]] * 3, strict=False),
            "segment_id": [0, 0, 0, 1, 1, 1],
            "lat": [0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
            "lng": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            "datetime": pd.date_range("2020-01-01", periods=6, freq="h"),
        }
    )

    result = cluster_trajectory_shapes_from_segments(
        traj, uid_col="uid", segment_col="segment_id", depth=2, epsilon=0.1
    )

    assert result.columns == ["uid", "segment_id", "shape_cluster"]
    assert result["uid"].to_list() == ids
    assert result["shape_cluster"].to_list() == [0, 0]


@pytest.mark.parametrize("kind", NESTED)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_compare_to_groups_by_a_nested_id(backend, kind):
    ids = [{"x": name} if kind == "struct" else [name] for name in "aabb"]
    left = _frame_of(pa.table({"uid": ids, "minutes": [1.0, 2.0, 3.0, 4.0]}), backend)
    right = _frame_of(pa.table({"uid": ids, "minutes": [2.0, 3.0, 3.0, 4.0]}), backend)

    result = compare_to(left, right, "minutes", group_col="uid")

    assert result.groups == [(ids[0], 1.0), (ids[2], 0.0)]


@pytest.mark.parametrize(
    "values",
    [
        pa.array([Decimal(1), Decimal(2)], pa.decimal128(10, 0)),
        pa.array([b"a" * 16, b"b" * 16], pa.binary(16)),
        pa.array([[1], [2]]),
    ],
    ids=["decimal", "fixed binary", "list"],
)
def test_unsorted_dictionary_ids(values):
    ids = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0, 1]), values)
    times = pd.date_range("2020-01-01", periods=4, freq="h")
    traj = pa.table({"uid": ids, "datetime": times, "lat": [0.0, 1.0, 2.0, 3.0], "lng": [0.0, 1.0, 2.0, 3.0]})

    result = individual.number_of_visits(traj)

    assert result.column("uid").to_pylist() == values.to_pylist()
    assert result.column("number_of_visits").to_pylist() == [2, 2]


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_fixed_size_lists_of_structs_name_one_user_each(backend):
    """Polars ranks equal fixed-size lists of structs differently."""
    kind = pa.list_(pa.struct([("q", pa.string())]), 2)
    ids = pa.array([[{"q": name}, {"q": None}] for name in "aabbab"], kind)
    data = _frame_of(pa.table({"uid": ids, "lat": [0.0] * 6, "lng": [0.0] * 6, "datetime": _hours(0)}), backend)

    result = individual.number_of_visits(data)

    assert _column_list(result, "number_of_visits") == [3, 3]


def test_shape_clusters_of_segments_accept_fixed_size_list_ids():
    ids = [[{"a": "a"}], [{"a": "b"}]]
    traj = pl.DataFrame(
        {
            "uid": pl.Series([ids[0]] * 3 + [ids[1]] * 3, dtype=pl.Array(pl.Struct({"a": pl.String}), 1)),
            "segment_id": [0, 0, 0, 1, 1, 1],
            "lat": [0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
            "lng": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            "datetime": pd.date_range("2020-01-01", periods=6, freq="h"),
        }
    )

    result = cluster_trajectory_shapes_from_segments(
        traj, uid_col="uid", segment_col="segment_id", depth=2, epsilon=0.1
    )

    assert result["uid"].to_list() == ids


@pytest.mark.parametrize("with_polars", [True, False])
def test_a_null_map_id_is_not_an_empty_map(with_polars, monkeypatch):
    ids = pa.array([None, [], [("k", "a")], None, []], pa.map_(pa.string(), pa.string()))
    if not with_polars:
        monkeypatch.setitem(sys.modules, "polars", None)

    codes = _grouping_array(ids).to_pylist()

    assert codes[0] is None and codes[3] is None
    assert codes[1] == codes[4] != codes[2]


@pytest.mark.parametrize(
    "kind", [pa.list_(pa.string(), 1), pa.list_(pa.string()), pa.map_(pa.string(), pa.string())], ids=str
)
@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_compare_to_groups_by_any_nested_type(backend, kind):
    values = [[("k", name)] if pa.types.is_map(kind) else [name] for name in "aabb"]
    ids = pa.array(values, kind)
    left = _frame_of(pa.table({"uid": ids, "minutes": [1.0, 2.0, 3.0, 4.0]}), backend)
    right = _frame_of(pa.table({"uid": ids, "minutes": [2.0, 3.0, 3.0, 4.0]}), backend)

    result = compare_to(left, right, "minutes", group_col="uid")

    assert [value for _, value in result.groups] == [1.0, 0.0]


# Polars exports a sliced Struct or Array column with nulls as an invalid Arrow array.
def _sliced_ids(kind: str) -> pl.DataFrame:
    """Rows 3 to 11 of a frame whose ids hold nulls: users a, b and c, and a null."""
    names = ["a", "a", "b", None, "b", "a", "c", None, "c", "a", "b", "a"]
    values, dtype = {
        "struct": ([None if n is None else {"x": n} for n in names], pl.Struct({"x": pl.String})),
        "array": ([None if n is None else [n] for n in names], pl.Array(pl.String, 1)),
    }[kind]
    positions = [float(row % 5) for row in range(12)]
    times = pd.date_range("2020-01-01", periods=12, freq="h")
    columns = {"uid": pl.Series(values, dtype=dtype), "datetime": times, "lat": positions, "lng": positions}
    return pl.DataFrame({**columns, "location_id": [row % 3 for row in range(12)]}).slice(3)


@pytest.mark.parametrize("kind", ["struct", "array"])
def test_sliced_polars_ids_with_nulls(kind):
    data = _sliced_ids(kind)

    visits = individual.number_of_visits(data)
    entropy = individual.trajectory_entropy(data)
    risk = privacy.location_risk(data, knowledge_length=2)
    groups = compare_to(data, data, "lat", group_col="uid").groups

    simplified = preprocessing.simplify(data, tolerance_m=10.0)

    assert simplified["uid"].n_unique() == 4
    assert visits.height == 4
    assert risk.height == entropy["uid"].n_unique() >= 3
    assert len(groups) == 3
