"""Arrow column helpers shared by the integration joins."""

from __future__ import annotations

import narwhals as nw
import numpy as np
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
