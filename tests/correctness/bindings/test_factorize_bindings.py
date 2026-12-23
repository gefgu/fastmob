"""`factorize_arrow` against a plain Python factorization, for every Arrow type it takes.

The large size takes the parallel paths (100,000 rows and more).
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pyarrow as pa
import pytest
from fastmob import _core

SIZES = [200, 250_000]


def _order(value):
    """The sort key of a value: floats follow the total order, where NaN is largest."""
    if isinstance(value, float):
        return (math.isnan(value), 0.0 if math.isnan(value) else value)
    return value


def _expected(values: list, sort: bool) -> tuple[list, list]:
    """``(codes, representatives)`` worked out one row at a time."""
    first: dict = {}
    keys = []
    for row, value in enumerate(values):
        key = "NaN" if isinstance(value, float) and math.isnan(value) else value
        keys.append(key)
        first.setdefault(key, (row, value))
    ordered = list(first)
    if sort:
        ordered.sort(key=lambda key: (True, 0) if key is None else (False, _order(first[key][1])))
    code_of = {key: code for code, key in enumerate(ordered)}
    return [code_of[key] for key in keys], [first[key][0] for key in ordered]


def _check(array: pa.Array, sort: bool) -> None:
    codes, representatives = _core.factorize_arrow(array, sort)

    expected_codes, expected_representatives = _expected(_plain(array), sort)

    assert pa.array(codes).to_numpy().tolist() == expected_codes
    assert pa.array(representatives).to_numpy().tolist() == expected_representatives


def _plain(array: pa.Array) -> list:
    """The values as Python objects that compare like the column does."""
    if pa.types.is_temporal(array.type):
        array = array.cast(pa.int32() if pa.types.is_date32(array.type) else pa.int64())
    return array.to_pylist()


def _integers(size: int, distinct: int, *, nulls: bool, step: int = 1, lowest: int = 0) -> list:
    picks = np.random.default_rng(0).integers(0, distinct, size)
    values = [lowest + int(pick) * step for pick in picks]
    if nulls:
        values[1::7] = [None] * len(values[1::7])
    return values


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("nulls", [False, True])
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    ("arrow_type", "distinct", "step"),
    [
        (pa.int8(), 100, 1),
        (pa.int16(), 3000, 1),
        (pa.uint8(), 200, 1),
        (pa.uint16(), 60_000, 1),
        (pa.int32(), 50, 1),  # a narrow range: indexed by value
        (pa.int32(), 150_000, 2),  # a wide table with many values
        (pa.int32(), 40_000, 50_000),  # too wide: hashed
        (pa.uint32(), 50, 1),
        (pa.int64(), 50, 1),
        (pa.int64(), 30_000, 10**12),
        (pa.uint64(), 50, 10**15),
    ],
)
def test_integers(arrow_type, distinct, step, nulls, size, sort) -> None:
    lowest = -(distinct * step // 2) if pa.types.is_signed_integer(arrow_type) else 0

    _check(pa.array(_integers(size, distinct, nulls=nulls, step=step, lowest=lowest), arrow_type), sort)


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize(
    "arrow_type",
    [pa.date32(), pa.date64(), *(pa.timestamp(unit) for unit in ["s", "ms", "us", "ns"])],
)
def test_dates_and_timestamps(arrow_type, sort) -> None:
    days = _integers(300, 40, nulls=True)
    if pa.types.is_date(arrow_type):
        values = [None if day is None else dt.date(2020, 1, 1) + dt.timedelta(days=day) for day in days]
    else:
        start = dt.datetime.fromisoformat("2020-01-01")
        values = [None if day is None else start + dt.timedelta(days=day) for day in days]

    _check(pa.array(values, arrow_type), sort)


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("arrow_type", [pa.float32(), pa.float64()])
def test_floats(arrow_type, size, sort) -> None:
    values = [None if pick is None else pick / 4 for pick in _integers(size, 30_000, nulls=True, lowest=-15_000)]
    values[:4] = [0.0, -0.0, float("nan"), float("-inf")]

    _check(pa.array(values, arrow_type), sort)


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    "arrow_type",
    [pa.string(), pa.large_string(), pa.string_view(), pa.binary(), pa.large_binary(), pa.binary_view()],
)
def test_text_and_bytes(arrow_type, size, sort) -> None:
    names = [None if pick is None else f"place-{pick:06d}" for pick in _integers(size, 30_000, nulls=True)]
    if "binary" in str(arrow_type):
        names = [None if name is None else name.encode() for name in names]

    _check(pa.array(names, arrow_type), sort)


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        [True, False, True, None, False],
        [False, False, True],
        [True, True],
        [None, None],
        [],
    ],
)
def test_booleans(values, sort) -> None:
    _check(pa.array(values, pa.bool_()), sort)


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("value_type", [pa.string(), pa.large_string()])
@pytest.mark.parametrize(
    "key_type",
    [pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64()],
)
def test_dictionaries(key_type, value_type, sort) -> None:
    # The dictionary repeats a value, holds a null and one value no row uses.
    words = pa.array(["pear", "apple", "pear", None, "unused", "fig"], value_type)
    keys = pa.array([2, 0, None, 3, 5, 1, 1, 2], key_type)
    array = pa.DictionaryArray.from_arrays(keys, words)

    codes, representatives = _core.factorize_arrow(array, sort)

    plain = [None if key is None else words[key].as_py() for key in keys.to_pylist()]
    assert (pa.array(codes).to_pylist(), pa.array(representatives).to_pylist()) == _expected(plain, sort)


@pytest.mark.parametrize("arrow_type", [pa.int32(), pa.float64(), pa.string(), pa.uint8()])
def test_only_nulls_and_nothing(arrow_type) -> None:
    for values in ([None, None, None], []):
        _check(pa.array(values, arrow_type), False)


@pytest.mark.parametrize(
    "array",
    [
        pa.array([[1]]),
        pa.DictionaryArray.from_arrays(pa.array([0]), pa.array([1.5])),
    ],
)
def test_other_types_are_refused(array) -> None:
    with pytest.raises(ValueError, match="unsupported"):
        _core.factorize_arrow(array)
