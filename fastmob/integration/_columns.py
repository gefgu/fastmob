"""Arrow column helpers shared by the integration joins."""

from __future__ import annotations

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.utils._common import _arrow_series, _as_arrow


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
    values = _as_arrow(df.get_column(column))
    if pa.types.is_string(values.type) or pa.types.is_large_string(values.type):
        values = pc.utf8_trim_whitespace(values)  # "1 " is a valid coordinate, but Arrow will not parse it
    return pc.fill_null(pc.cast(values, pa.float64()), float("nan"))


def _numpy_series(df: nw.DataFrame, name: str, values: pa.Array | np.ndarray) -> nw.Series:
    """Wrap values as a series of ``df``'s backend, ready for ``df.with_columns``.

    The joins pick ids, names and types with NumPy, not Arrow: an Arrow array cannot hold every value (mixed
    types, for example) and hands others back changed (UUIDs as bytes, nullable integers as integers).

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe the series will be added to.
    name : str
        Name of the new column.
    values : pyarrow.Array or numpy.ndarray
        One value per row of ``df``.

    Returns
    -------
    narwhals.Series
        The values in ``df``'s backend.

    Examples
    --------
    >>> import narwhals as nw, numpy as np, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"a": [1, 2]}), eager_only=True)
    >>> _numpy_series(df, "id", np.array([1, "x"], dtype=object)).to_list()
    [1, 'x']
    """
    if isinstance(values, pa.Array):
        values = values.to_numpy(zero_copy_only=False, writable=True)
    return nw.new_series(name, values, backend=df.implementation)


def _matched_series(df: nw.DataFrame, name: str, source: nw.Series, rows: pa.Array) -> nw.Series:
    """Return the ``source`` value of each point's matched row, as a series of ``df``'s backend.

    1. Between two Polars or two PyArrow inputs, takes the rows in the backend, so the values keep the column's type
       even when the first row, or every row, has no match.
    2. Otherwise picks the values with NumPy, which keeps their type (see `_numpy_series`), and nulls the unmatched
       rows in the backend, so that no other value changes type.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe the series will be added to.
    name : str
        Name of the new column.
    source : narwhals.Series
        One value per row that can be matched.
    rows : pyarrow.Array
        ``int64`` row of ``source`` matched to each point, null where there is none.

    Returns
    -------
    narwhals.Series
        One value per point.

    Examples
    --------
    >>> import narwhals as nw, polars as pl, pyarrow as pa
    >>> df = nw.from_native(pl.DataFrame({"a": [1, 2]}), eager_only=True)
    >>> source = nw.from_native(pl.Series("id", ["x", "y"]), series_only=True)
    >>> _matched_series(df, "event_id", source, pa.array([None, 1])).to_list()
    [None, 'y']
    """
    if source.implementation is df.implementation and df.implementation is nw.Implementation.POLARS:
        taken = source.to_native().gather(_arrow_series(df, name, rows).to_native())
        return nw.from_native(taken, series_only=True).alias(name)
    if source.implementation is df.implementation and df.implementation is nw.Implementation.PYARROW:
        return nw.from_native(pc.take(source.to_native(), rows), series_only=True).alias(name)

    values = source.to_numpy()
    if not len(values):
        return _numpy_series(df, name, np.full(len(rows), None, dtype=object))
    positions = pc.fill_null(rows, 0) if rows.null_count else rows
    matched = _numpy_series(df, name, values[positions.to_numpy(zero_copy_only=False)])
    if not rows.null_count:
        return matched
    found = rows.is_valid()
    if df.implementation is nw.Implementation.PYARROW:
        # PyArrow has no if-else for extension types (UUIDs), but it can take a null row.
        positions = pa.array(np.arange(len(rows)), mask=~found.to_numpy(zero_copy_only=False))
        return _arrow_series(df, name, pc.take(matched.to_native(), positions))
    keep = _arrow_series(df, "keep", found)
    return matched.to_frame().with_columns(keep).select(nw.when(nw.col("keep")).then(nw.col(name))).get_column(name)
