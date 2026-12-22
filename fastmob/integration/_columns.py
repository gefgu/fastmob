"""Arrow column helpers shared by the integration joins."""

from __future__ import annotations

from typing import Any

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.utils._common import _as_arrow


def _coordinate_arrow(df: nw.DataFrame, column: str) -> pa.Array:
    """Return a latitude or longitude column as ``float64`` Arrow, with NaN for missing values.

    1. Casts the column to ``float64``.
    2. Replaces nulls by NaN, which the kernels skip; they refuse Arrow nulls.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    column : str
        Name of the coordinate column.

    Returns
    -------
    pyarrow.Array
        One ``float64`` value per row, without nulls.

    Examples
    --------
    >>> import narwhals as nw, pyarrow as pa
    >>> df = nw.from_native(pa.table({"lat": [1, None]}), eager_only=True)
    >>> _coordinate_arrow(df, "lat").to_pylist()
    [1.0, nan]
    """
    return pc.fill_null(pc.cast(_as_arrow(df.get_column(column)), pa.float64()), float("nan"))


def _values_arrow(df: nw.DataFrame, column: str) -> pa.Array:
    """Return a column as plain Arrow values, decoding a categorical (dictionary) column."""
    values = _as_arrow(df.get_column(column))
    if pa.types.is_dictionary(values.type):
        return values.cast(values.type.value_type)
    return values


def _result_series(df: nw.DataFrame, name: str, values: pa.Array | pa.ChunkedArray) -> nw.Series:
    """Wrap an Arrow array as a series of ``df``'s backend, ready for ``df.with_columns``.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe the series will be added to.
    name : str
        Name of the new column.
    values : pyarrow.Array or pyarrow.ChunkedArray
        One value per row of ``df``.

    Returns
    -------
    narwhals.Series
        The values in ``df``'s backend.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd, pyarrow as pa
    >>> df = nw.from_native(pd.DataFrame({"a": [1, 2]}), eager_only=True)
    >>> _result_series(df, "id", pa.array(["x", None])).to_list()
    ['x', None]
    """
    return nw.from_arrow(pa.table({name: values}), backend=df.implementation).get_column(name)


def _object_series(df: nw.DataFrame, name: str, values: pa.Array | pa.ChunkedArray) -> nw.Series:
    """Like `_result_series`, but keep a pandas column as ``object`` so that unmatched rows stay ``None``.

    Without this pandas would turn an integer column with unmatched rows into floats.
    """
    if df.implementation.is_pandas_like():
        series: Any = values.to_pylist()
        return nw.new_series(name, series, dtype=nw.Object, backend=df.implementation)
    return _result_series(df, name, values)
