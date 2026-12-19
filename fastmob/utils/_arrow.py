"""Arrow coercion and list-materialization helpers for Rust kernel boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def _as_arrow(values: Any) -> pa.Array | pa.ChunkedArray:
    """Return a concrete Arrow array from a Narwhals, pyo3-arrow, or Arrow value.

    This is the only conversion used at Python/Rust boundaries.  It deliberately
    accepts pandas-backed Narwhals series too: the project uses Arrow buffers
    consistently for kernel inputs, regardless of the caller's dataframe
    backend.
    """
    if hasattr(values, "to_arrow"):
        values = values.to_arrow()
    if hasattr(values, "to_pyarrow"):
        values = values.to_pyarrow()
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return values
    return pa.array(values)


def _float_arrow(series: nw.Series) -> pa.Array | pa.ChunkedArray:
    """Return a float column as Arrow, sharing the buffer of NumPy-backed pandas instead of copying it.

    `Series.to_arrow()` goes through ``pa.Array.from_pandas``, which scans every value and turns NaN into null
    (about 40 ms per 24M rows). Here NaN stays a plain value, so callers must run a finiteness check, such as
    ``coordinates_all_finite`` inside `_build_user_ranges_auto`, before handing the result to a kernel that
    assumes finite input. Every other backend keeps the regular conversion.

    TODO: merge this into `_as_arrow` once every caller can handle NaN arriving as a value instead of a null.
    """
    if series.implementation is nw.Implementation.PANDAS:
        native = series.to_native()
        if native.dtype == np.float64:
            # Read-only sharing of pandas' buffer: the kernels run without the GIL, so another thread must not
            # mutate the column while a segmentation is running.
            return pa.array(native.to_numpy())
    array = series.to_arrow()
    return array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array


def _to_arrow_columns(df: nw.DataFrame, columns: Iterable[str | None]) -> dict[str, Any]:
    """Materialize several dataframe columns through one Arrow table conversion."""
    names = list(dict.fromkeys(name for name in columns if name is not None))
    if not names:
        return {}
    table = df.select(names).to_arrow()
    return {name: table.column(name).combine_chunks() for name in names}


def _finite_arrow_array(values: Any) -> pa.Array | pa.ChunkedArray:
    """Cast to a float64 Arrow array and drop non-finite entries."""
    arr = pc.cast(_as_arrow(values), pa.float64())
    return pc.filter(arr, pc.is_finite(arr))


def _values_to_list(values: Any) -> list[Any]:
    """Materialize Arrow/NumPy/pandas-like values as a Python list."""
    values = _as_arrow(values)
    if hasattr(values, "to_pylist"):
        return values.to_pylist()
    if hasattr(values, "to_list"):
        return values.to_list()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def _null_sentinel_to_none(values: list[Any], sentinel: Any) -> list[Any]:
    """Convert sentinel values back to None in a materialized Python list."""
    return [None if value == sentinel else value for value in values]


def _list_column_from_offsets(flat_values: Any, offsets: Any) -> list[list[Any]]:
    """Build list-column values from a flat values buffer and offset buffer."""
    flat_list = _values_to_list(flat_values)
    offset_list = _values_to_list(offsets)
    return [flat_list[start:end] for start, end in zip(offset_list, offset_list[1:])]


def _filter_result_values(values: Any, keep: Any, *, dtype: Any = None) -> Any:
    """Filter NumPy or Arrow-like result values with a boolean keep mask."""
    values = _as_arrow(values)
    if hasattr(values, "__arrow_c_array__"):
        import pyarrow as pa
        import pyarrow.compute as pc

        return pc.filter(pa.array(values), pa.array(keep))
    return np.asarray(values, dtype=dtype)[keep]


def _result_scalar(values: Any) -> float:
    """Extract a single Python float from a length-1 NumPy/Arrow result."""
    if hasattr(values, "to_numpy"):
        return float(values.to_numpy()[0])
    return float(np.asarray(values)[0])
