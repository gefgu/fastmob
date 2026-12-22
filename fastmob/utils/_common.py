from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module
from typing import Any

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

_ROW_ORDER_COL = "__fastmob_row_order__"


def require_optional(module_name: str, extra: str):
    """Import an optional dependency or give its fastmob installation hint."""
    try:
        return import_module(module_name)
    except ImportError as exc:
        raise ImportError(f"{module_name} is required: pip install fastmob[{extra}]") from exc


# ---------------------------------------------------------------------------
# Authoritative candidate lists for column auto-detection.
# All measure files should import from here rather than defining their own.
# ---------------------------------------------------------------------------

DATETIME_CANDIDATES: list[str] = ["datetime", "check-in_time", "timestamp", "time"]
LAT_CANDIDATES: list[str] = ["lat", "latitude"]
LNG_CANDIDATES: list[str] = ["lng", "lon", "longitude", "long"]
UID_CANDIDATES: list[str] = ["uid", "user", "user_id"]

# Bucket length for `dt.truncate`, keyed by the calendar unit callers name ("hour", "day", ...).
TEMPORAL_TRUNCATE_UNITS: dict[str, str] = {"hour": "1h", "day": "1d", "week": "1w", "month": "1mo", "year": "1y"}

ACTIVITY_CANDIDATES: list[str] = ["purpose", "activity", "act", "location_type"]
TIMESTAMP_CANDIDATES: list[str] = ["start_timestamp", "timestamp", "datetime"]
DAY_CANDIDATES: list[str] = ["day_of_week", "day", "weekday"]
USER_ID_CANDIDATES: list[str] = ["user_id", "uid", "agent_id", "user"]
LOCATION_CANDIDATES: list[str] = ["location_id", "area", "venueId", "location"]
DURATION_CANDIDATES: list[str] = ["duration_steps", "duration_minutes", "duration"]
PURPOSE_CANDIDATES: list[str] = ["purpose", "activity", "location_type"]
LOCATION_TYPE_CANDIDATES: list[str] = ["location_type", "purpose", "activity"]
ORIGIN_CANDIDATES: list[str] = ["origin_area", "Origin_Area", "area_o", "ORIGIN_AREA"]
DEST_CANDIDATES: list[str] = [
    "destination_area",
    "Dest_Area",
    "area_d",
    "DESTINATION_AREA",
]
FLOW_CANDIDATES: list[str] = ["count", "flows", "weight", "trips"]


def _pick_existing_column(columns: Iterable[str], candidates: list[str]) -> str | None:
    """Return the first candidate that exists in ``columns``, or None."""
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def _detect_required_column(
    df: nw.DataFrame,
    explicit: str | None,
    candidates: list[str],
) -> str:
    """Return an explicit or auto-detected column, raising when none is available."""
    column = explicit or _pick_existing_column(df.columns, candidates)
    if column is None:
        raise ValueError(
            f"Could not detect a required column. Tried: {candidates}. "
            f"Available columns: {df.columns}. Pass the column name explicitly."
        )
    if column not in df.columns:
        raise ValueError(f"Column {column!r} not found. Available columns: {df.columns}.")
    return column


def _empty_like(nw_df: nw.DataFrame, columns: list[str]) -> Any:
    """Build an empty native DataFrame using the same backend as ``nw_df``."""
    return nw.from_dict({col: [] for col in columns}, backend=nw_df.implementation).to_native()


def _with_datetime_column(df: nw.DataFrame, column: str) -> nw.DataFrame:
    """Ensure a datetime column has a backend-native datetime dtype.

    Some pandas-backed inputs arrive as object/string columns even though all
    values are datetime-like.  Narwhals' datetime namespace rejects those
    columns, so normalize them once at the dataframe boundary before any
    caller uses ``.dt`` or exports the column to Arrow.
    """
    try:
        return df.with_columns(nw.col(column).cast(nw.Datetime).alias(column))
    except Exception:  # noqa: BLE001
        return df.with_columns(nw.col(column).str.to_datetime().alias(column))


def _strip_time_zone(df: nw.DataFrame, column: str) -> nw.DataFrame:
    """Drop timezone metadata while preserving each timestamp's local clock time."""
    dtype = df.schema[column]
    if isinstance(dtype, nw.Datetime) and dtype.time_zone is not None:
        return df.with_columns(nw.col(column).dt.replace_time_zone(None))
    return df


def _is_arrow_backed(data: nw.DataFrame | nw.Series) -> bool:
    """True when the data lives in Arrow buffers (Polars or PyArrow), False for pandas-like backends."""
    return data.implementation.value in ("polars", "pyarrow")


def _backend_values(series: nw.Series) -> Any:
    """Return a column in its backend's own buffers: Arrow for Polars/PyArrow, NumPy for pandas-like."""
    return series.to_arrow() if _is_arrow_backed(series) else series.to_numpy()


def _as_arrow(values: Any) -> pa.Array | pa.ChunkedArray:
    """Return a concrete Arrow array from a Narwhals, pandas, pyo3-arrow, NumPy or Arrow value.

    This is the one conversion used at Python/Rust boundaries. NaN stays a NaN value: it is never turned into an
    Arrow null, so a consumer that treats NaN as missing has to test for it itself. Steps:

    1. A NumPy-backed pandas float series (Narwhals or native) is wrapped around its own buffer, without a copy.
       ``Series.to_arrow()`` would go through ``pa.Array.from_pandas``, which scans every value and turns NaN into
       null (about 40 ms per 24M rows).
    2. Any other value goes through its ``to_arrow``/``to_pyarrow`` method, or through `pa.array`.
    3. A chunked series is combined into one chunk, since kernels read one contiguous buffer.

    Parameters
    ----------
    values : Any
        A series of any Narwhals backend, a native pandas series, a kernel result, or anything `pa.array` accepts.

    Returns
    -------
    pyarrow.Array or pyarrow.ChunkedArray
        The values in Arrow form. Only a ``ChunkedArray`` passed in as such stays chunked.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> series = nw.from_native(pd.Series([1.0, float("nan")]), series_only=True)
    >>> _as_arrow(series).null_count
    0
    """
    if not isinstance(values, nw.Series) and nw.dependencies.is_pandas_series(values):
        values = nw.from_native(values, series_only=True)
    if isinstance(values, nw.Series):
        if values.implementation is nw.Implementation.PANDAS:
            native = values.to_native()
            if isinstance(native.dtype, np.dtype) and native.dtype.kind == "f":
                # The buffer is shared with pandas and kernels run without the GIL, so another thread must not
                # mutate the column while one is running.
                return pa.array(native.to_numpy())
        array = values.to_arrow()
        return array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array
    if hasattr(values, "to_arrow"):
        values = values.to_arrow()
    if hasattr(values, "to_pyarrow"):
        values = values.to_pyarrow()
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return values
    return pa.array(values)


def _present_mask(array: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """True where a value is neither null nor NaN, for consumers that treat both as missing."""
    valid = pc.is_valid(array)
    return pc.and_kleene(valid, pc.invert(pc.is_nan(array))) if pa.types.is_floating(array.type) else valid


def _to_arrow_columns(df: nw.DataFrame, columns: Iterable[str | None]) -> dict[str, Any]:
    """Return several columns as Arrow arrays, keeping NaN a value as `_as_arrow` does."""
    names = list(dict.fromkeys(name for name in columns if name is not None))
    if not names:
        return {}
    if not _is_arrow_backed(df):
        # A table conversion of a pandas frame would turn NaN into null.
        return {name: _as_arrow(df.get_column(name)) for name in names}
    # One table conversion, so polars rechunks the columns concurrently.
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


def _narwhals_safe_value(values: Any) -> Any:
    """Downgrade a raw (non-list) Arrow array to NumPy so narwhals can build any backend from it.

    ``nw.from_dict`` doesn't accept a bare ``pyarrow.Array`` as a column value for every
    backend (e.g. pandas) -- only list-typed Arrow arrays (grouped per-user results) are passed
    through untouched, since those are already handled as list columns downstream.
    """
    try:
        is_list_array = str(values.type).startswith("list<")
    except Exception:  # noqa: BLE001
        is_list_array = False
    if hasattr(values, "__arrow_c_array__") and hasattr(values, "to_numpy") and not is_list_array:
        try:
            return values.to_numpy(zero_copy_only=False)
        except TypeError:
            return values.to_numpy()
    return values


def _to_native(values_dict: dict[str, Any], df: nw.DataFrame) -> Any:
    """Build a backend-matching result dataframe from a column dict."""
    arrays = {name: _as_arrow(values) for name, values in values_dict.items()}
    return nw.from_arrow(pa.table(arrays), backend=df.implementation).to_native()


def _take_uid_values(uid_values: Any | None, user_indices: Any) -> Any:
    """Return one UID label per flat output row using vectorized positional take."""
    if uid_values is None:
        return None
    return pc.take(_as_arrow(uid_values), _as_arrow(user_indices))


def _uint32_series(df: nw.DataFrame, values: Any, name: str) -> nw.Series:
    """Wrap an integer array as a ``UInt32`` series of ``df``'s backend, ready for ``df.with_columns``."""
    table = pa.table({name: pa.array(_as_arrow(values), type=pa.uint32())})
    return nw.from_arrow(table, backend=df.implementation).get_column(name)


def _factorize_arrow_values(values: Any, *, sort: bool, labels: bool = True) -> tuple[pa.Array, pa.Array | None]:
    """Replace each value of one column by a dense code, and return the value each code stands for.

    1. Converts the input to a single Arrow array.
    2. Calls the Rust kernel (``fastmob-py/src/measures/individual/factorization.rs``), which switches to its
       parallel implementation by itself above a row-count threshold.
    3. With ``labels``, takes the value of each code from the input.

    A null is a value like any other here: all nulls share one code.

    Parameters
    ----------
    values : Any
        A column as accepted by `_as_arrow`: a series or an Arrow array.
    sort : bool
        Whether codes follow the values' sort order; otherwise they follow order of first appearance.
    labels : bool, optional
        Pass False when only the codes are needed. Building the labels copies one value per distinct code, which is
        a fifth of the run time on a column with no repeated values.

    Returns
    -------
    codes : pyarrow.Array
        One ``uint32`` code per row.
    labels : pyarrow.Array or None
        The distinct values, indexed by code, so ``len(labels)`` is the number of codes. None with ``labels=False``.

    Examples
    --------
    >>> import pyarrow as pa
    >>> codes, distinct = _factorize_arrow_values(pa.array(["b", "a", "b"]), sort=False)
    >>> codes.to_pylist(), distinct.to_pylist()
    ([0, 1, 0], ['b', 'a'])
    >>> _factorize_arrow_values(pa.array(["b", "a", "b"]), sort=True, labels=False)[1] is None
    True
    """
    from fastmob._core import factorize_arrow

    values = _as_arrow(values)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    # An empty or all-missing object column arrives as Arrow `null`, which the kernel rejects; as int64 it keeps its
    # meaning (zero rows, or one missing group).
    encodable = values.cast(pa.int64()) if pa.types.is_null(values.type) else values
    raw_codes, raw_representatives = factorize_arrow(encodable, sort)
    distinct = pc.take(values, _as_arrow(raw_representatives)) if labels else None
    return _as_arrow(raw_codes), distinct


def _joint_factorize_arrow_values(*values: Any, mask_missing: bool = True) -> tuple[pa.Array, ...]:
    """Factorize several columns with one codebook, so equal values get equal codes across them.

    1. Converts each column to a single Arrow array; their types must match.
    2. Factorizes their concatenation with `_factorize_arrow_values`.
    3. Splits the codes back, one array per column.
    4. With ``mask_missing``, gives a null or NaN value a null code, which kernels skip.

    Parameters
    ----------
    *values : Any
        Columns as accepted by `_as_arrow`.
    mask_missing : bool, optional
        When False, missing values keep the code of their group.

    Returns
    -------
    tuple of pyarrow.Array
        ``uint32`` codes, in the order the columns were given.

    Raises
    ------
    ValueError
        When the columns have different Arrow types.

    Examples
    --------
    >>> import pyarrow as pa
    >>> left, right = _joint_factorize_arrow_values(pa.array(["a", "b"]), pa.array(["b", None]))
    >>> left.to_pylist(), right.to_pylist()
    ([0, 1], [1, None])
    """
    arrays = []
    for value in values:
        array = _as_arrow(value)
        arrays.append(array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array)
    if len({array.type for array in arrays}) != 1:
        raise ValueError("jointly factorized columns must use the same Arrow data type")
    codes, _ = _factorize_arrow_values(pa.concat_arrays(arrays), sort=False, labels=False)
    offset = 0
    results = []
    for array in arrays:
        encoded = codes.slice(offset, len(array))
        if mask_missing:
            encoded = pc.if_else(_present_mask(array), encoded, pa.scalar(None, type=pa.uint32()))
        results.append(encoded)
        offset += len(array)
    return tuple(results)


def _all_unsigned_integer_arrow(*values: Any) -> bool:
    """True when every Arrow-compatible value already has an unsigned integer type.

    Lets a caller skip `_joint_factorize_arrow_values`: equality among
    already-numeric ids (e.g. H3 cell ids) is well-defined without building a
    shared dense codebook, so factorization there is pure overhead. Signed
    integer columns still go through factorization -- narrower, but avoids
    sign/range edge cases for a first cut.
    """
    return all(pa.types.is_unsigned_integer(_as_arrow(value).type) for value in values)


_NULL_TIMESTAMP_SENTINEL_MS = -(2**63)  # i64::MIN; never a real Unix-ms timestamp


def _timestamp_arrow(df: nw.DataFrame, datetime_col: str, *, as_ms: bool = False) -> pa.Array | pa.ChunkedArray:
    """Return a datetime column as an Arrow array, ready for a Rust kernel.

    1. Parses the column first when it does not have a datetime dtype (for example strings).
    2. With ``as_ms=False``, returns the Arrow timestamps as they are, keeping their unit and time zone.
    3. With ``as_ms=True``, returns ``Int64`` Unix milliseconds. A null datetime becomes
       ``_NULL_TIMESTAMP_SENTINEL_MS`` rather than a null: a NumPy-backed pandas int64 column cannot hold one. The
       kernels read the sentinel back as NaN.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    datetime_col : str
        Name of the datetime column.
    as_ms : bool, optional
        Whether to convert to milliseconds since the epoch.

    Returns
    -------
    pyarrow.Array or pyarrow.ChunkedArray
        A ``timestamp`` array, or an ``int64`` one with ``as_ms=True``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"datetime": ["1970-01-01 00:00:01", None]}), eager_only=True)
    >>> str(_timestamp_arrow(df, "datetime").type).startswith("timestamp[")
    True
    >>> _timestamp_arrow(df, "datetime", as_ms=True).to_pylist()
    [1000, -9223372036854775808]
    """
    if not isinstance(df.schema[datetime_col], nw.Datetime):
        df = _with_datetime_column(df, datetime_col)
    if not as_ms:
        return _as_arrow(df.get_column(datetime_col))
    milliseconds = nw.col(datetime_col).dt.timestamp("ms").fill_null(_NULL_TIMESTAMP_SENTINEL_MS).cast(nw.Int64)
    return _as_arrow(df.select(milliseconds).get_column(datetime_col))


def _timestamps_ms_to_datetime_ns(values: Any) -> np.ndarray:
    """Convert flat milliseconds-since-epoch values (NumPy or Arrow) to a naive ``datetime64[ns]`` NumPy array.

    Inverse of ``_timestamp_arrow(..., as_ms=True)``, shared by every measure that reconstructs a
    datetime column from Rust kernel output (e.g. ``fastmob/preprocessing/_stay_locations.py``,
    ``fastmob/trajectory/_interpolate.py``).
    """
    values = _as_arrow(values)
    if hasattr(values, "to_numpy"):
        try:
            values = values.to_numpy(zero_copy_only=False)
        except TypeError:
            values = values.to_numpy()
    return (np.asarray(values, dtype="int64") * 1_000_000).astype("int64").view("datetime64[ns]")


def _hour_of_day(df: nw.DataFrame, datetime_col: str) -> nw.Series:
    """Return the local clock hour (0-23) of each datetime, for time-of-day filters.

    1. Parses the column when needed and drops its time zone, keeping the clock time.
    2. Computes ``(ms // 3_600_000) % 24`` from the millisecond epoch.

    ``.dt.hour()`` is avoided because pandas localizes a time-zone-aware column value by value there, which measured
    about twice as slow on 4M rows. The time zone has to be dropped first: ``.dt.timestamp()`` reports the UTC
    instant of an aware value, so every hour would be shifted by the zone's offset.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    datetime_col : str
        Name of the datetime column.

    Returns
    -------
    narwhals.Series
        ``Float64`` hours, null where the datetime is null.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"datetime": ["2020-01-01 23:30:00"]}), eager_only=True)
    >>> _hour_of_day(df, "datetime").to_list()
    [23.0]
    """
    local = _strip_time_zone(_with_datetime_column(df, datetime_col), datetime_col)
    hour = (nw.col(datetime_col).dt.timestamp("ms") // 3_600_000 % 24).cast(nw.Float64).alias("__hour__")
    return local.select(hour).get_column("__hour__")


def _rechunk_kernel_columns(nw_df: nw.DataFrame, columns: Iterable[str | None]) -> nw.DataFrame:
    """Consolidate the columns a Rust kernel will read into one chunk each.

    Polars parses and sorts in parallel and leaves one chunk per split -- 641
    straight out of `read_csv`, 40 after a `sort` -- because rechunking is a
    copy most polars pipelines never need.  The kernels do need it: they take a
    single contiguous slice, so `.to_arrow()` consolidates the column on every
    call.  Doing it here instead, once, is worth roughly 2x: four separate
    `.to_arrow()` calls measured 17.7ms on a 4M-row frame against 8.9ms for one
    `rechunk` of the same four columns, because polars rechunks columns
    concurrently while four Series calls run one after another.  Extraction
    afterwards is a zero-copy view (0.07ms for all four).

    Only the columns the kernels read are touched, so a wide frame does not pay
    to consolidate columns nobody looks at, and a frame that is already
    contiguous returns untouched.

    This is the one place in `fastmob/` that reaches past Narwhals to a specific
    backend, because Narwhals has no `rechunk` and chunking is not part of its
    model.  It is a memory-layout normalization, not a computation: no result
    depends on which branch runs.
    """
    if nw_df.implementation.value != "polars":
        return nw_df
    native = nw_df.to_native()
    wanted = [name for name in dict.fromkeys(columns) if name is not None and name in native.columns]
    chunked = [name for name in wanted if native[name].n_chunks() > 1]
    if not chunked:
        return nw_df
    # One frame-level `rechunk`, not one per column: polars consolidates the
    # columns of a frame concurrently, whereas `Series.rechunk()` in a Python
    # loop is serial and costs exactly what the serial `.to_arrow()` calls it
    # replaces (17.8ms either way on four 4M-row columns, against 8.8ms here).
    # Selecting first keeps a wide frame from consolidating columns no kernel
    # reads; splicing the results back is metadata only.
    consolidated = native.select(chunked).rechunk()
    return nw.from_native(
        native.with_columns([consolidated[name] for name in chunked]),
        eager_only=True,
    )


def _detect_trajectory_columns(
    nw_df: nw.DataFrame,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    *,
    cast_float_coordinates: bool = False,
    require_datetime: bool = True,
) -> Any:
    """Auto-detect trajectory column names from a Narwhals DataFrame.

    Accepts explicit overrides for any column; auto-detects the rest from the
    authoritative candidate lists defined in this module.

    Parameters
    ----------
    nw_df:
        A Narwhals DataFrame (already wrapped via ``nw.from_native``).
    datetime_col:
        Explicit datetime column name; auto-detected when None.
    lat_col:
        Explicit latitude column name; auto-detected when None.
    lng_col:
        Explicit longitude column name; auto-detected when None.
    uid_col:
        Explicit user-ID column name; auto-detected when None. When no
        user-ID column is found the whole frame is treated as one user.
    cast_float_coordinates:
        When True, cast latitude and longitude columns to Float64 and return
        the possibly updated DataFrame before the column names.
    require_datetime:
        When False, datetime is resolved when present but is not required.

    Returns
    -------
    tuple
        By default, ``(datetime_col, lat_col, lng_col, uid_col)`` where
        ``uid_col`` may be None if no user-ID column exists. With
        ``cast_float_coordinates=True``, returns
        ``(nw_df, datetime_col, lat_col, lng_col, uid_col)``.

    Raises
    ------
    ValueError
        When a required column (datetime, lat, or lng) cannot be found.

    Examples
    --------
    >>> import pandas as pd, narwhals as nw
    >>> df = pd.DataFrame({"datetime": [], "lat": [], "lng": [], "uid": []})
    >>> nw_df = nw.from_native(df, eager_only=True)
    >>> _detect_trajectory_columns(nw_df)
    ('datetime', 'lat', 'lng', 'uid')
    """
    columns = nw_df.columns

    if datetime_col is None:
        datetime_col = _pick_existing_column(columns, DATETIME_CANDIDATES)
    if lat_col is None:
        lat_col = _pick_existing_column(columns, LAT_CANDIDATES)
    if lng_col is None:
        lng_col = _pick_existing_column(columns, LNG_CANDIDATES)
    if uid_col is None:
        uid_col = _pick_existing_column(columns, UID_CANDIDATES)

    missing = [
        name
        for name, col in zip(
            ["datetime", "latitude", "longitude"],
            [datetime_col if require_datetime else "", lat_col, lng_col],
        )
        if col is None
    ]
    if missing:
        hints = {
            "datetime": DATETIME_CANDIDATES,
            "latitude": LAT_CANDIDATES,
            "longitude": LNG_CANDIDATES,
        }
        details = "; ".join(f"'{m}' (looked for: {hints[m]})" for m in missing)
        raise ValueError(
            f"Could not find required column(s): {details}. "
            f"Available columns: {columns}. "
            f"Pass the column name(s) explicitly."
        )

    if cast_float_coordinates:
        schema = nw_df.schema
        if schema[lat_col] != nw.Float64 or schema[lng_col] != nw.Float64:
            nw_df = nw_df.with_columns(
                nw.col(lat_col).cast(nw.Float64),
                nw.col(lng_col).cast(nw.Float64),
            )
        # Returning the frame means a kernel is about to read these columns.
        nw_df = _rechunk_kernel_columns(nw_df, (lat_col, lng_col, uid_col))
        return nw_df, datetime_col, lat_col, lng_col, uid_col

    return datetime_col, lat_col, lng_col, uid_col


def _prepare_trajectory(
    traj: Any,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    sort: bool = True,
) -> tuple[nw.DataFrame, str, str, str, str | None]:
    """Turn a trajectory input into a clean, optionally sorted, Narwhals dataframe.

    1. Unwraps a fastmob dataframe wrapper such as ``TrajDataFrame``, taking its column names as defaults.
    2. Resolves the columns not named with `_detect_trajectory_columns`.
    3. Ensures the datetime column has a datetime dtype.
    4. Drops rows with a null datetime, latitude or longitude.
    5. Optionally sorts by ``[uid, datetime]``; rows with equal keys keep their input order.
    6. Casts latitude and longitude to ``Float64``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, wrapped or not.
    datetime_col : str, optional
        Datetime column; taken from the wrapper or auto-detected when None.
    lat_col : str, optional
        Latitude column; taken from the wrapper or auto-detected when None.
    lng_col : str, optional
        Longitude column; taken from the wrapper or auto-detected when None.
    uid_col : str, optional
        User-ID column; taken from the wrapper or auto-detected when None. A frame without one is a single user.
    sort : bool, optional
        Whether to sort. When False, rows keep their input order.

    Returns
    -------
    df : narwhals.DataFrame
        The cleaned rows.
    datetime_col : str
        Resolved datetime column.
    lat_col : str
        Resolved latitude column.
    lng_col : str
        Resolved longitude column.
    uid_col : str or None
        Resolved user-ID column, or None.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({
    ...     "datetime": pd.to_datetime(["2020-01-02", "2020-01-01"]),
    ...     "lat": [1, 0],
    ...     "lng": [0, 0],
    ... })
    >>> df, datetime_col, lat_col, lng_col, uid_col = _prepare_trajectory(traj)
    >>> df.get_column(lat_col).to_list(), uid_col
    ([0.0, 1.0], None)
    """
    from fastmob.core.base import unwrap_native

    native = unwrap_native(traj)
    if native is not traj:
        datetime_col = datetime_col or getattr(traj, "datetime_col", None)
        lat_col = lat_col or getattr(traj, "lat_col", None)
        lng_col = lng_col or getattr(traj, "lng_col", None)
        uid_col = uid_col or getattr(traj, "uid_col", None)
    df = nw.from_native(native, eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col
    )

    if sort:
        df = df.with_row_index(_ROW_ORDER_COL)
    df = _with_datetime_column(df, datetime_col)
    df = df.drop_nulls(subset=[datetime_col, lat_col, lng_col])
    if sort:
        sort_cols = [uid_col, datetime_col, _ROW_ORDER_COL] if uid_col else [datetime_col, _ROW_ORDER_COL]
        df = df.sort(*sort_cols)
    df = df.with_columns(nw.col(lat_col).cast(nw.Float64), nw.col(lng_col).cast(nw.Float64))
    if sort:
        df = df.drop(_ROW_ORDER_COL)

    return df, datetime_col, lat_col, lng_col, uid_col


def _value_offsets_from_index_ranges(
    index_starts: Any,
    index_ends: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert row-index ranges to value-array offsets for non-ordered results.

    For a group of n rows, the kernel produces n-1 jump values.  This converts
    the per-user row-index spans into half-open slices into the flat output array.
    """
    starts = np.asarray(index_starts, dtype=np.uint64)
    ends = np.asarray(index_ends, dtype=np.uint64)
    lengths = np.maximum(ends - starts, 1) - 1
    value_ends = np.cumsum(lengths, dtype=np.uint64)
    value_starts = value_ends - lengths
    return value_starts, value_ends


def _grouped_arrow_values(
    starts: Any,
    ends: Any,
    values: Any,
    *,
    value_offsets: bool = False,
) -> Any:
    """Group a flat Arrow values array into a ``pa.ListArray`` of per-user sub-arrays."""
    import pyarrow as pa

    if value_offsets:
        starts = np.asarray(starts, dtype=np.uint64)
        ends = np.asarray(ends, dtype=np.uint64)
    else:
        starts, ends = _value_offsets_from_index_ranges(starts, ends)
    # PyArrow's ListArray constructor accepts int64 offsets; semantic row and
    # value offsets remain UInt64 throughout this path.
    offsets = np.empty(len(starts) + 1, dtype=np.int64)
    offsets[:-1] = starts
    offsets[-1] = ends[-1] if len(ends) else 0
    return pa.ListArray.from_arrays(offsets, _as_arrow(values))
