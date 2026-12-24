"""Helpers shared across fastmob: column detection, trajectory preparation and Arrow conversion.

A measure usually goes through this module in the same order:

1. `_prepare_trajectory` (or `_detect_trajectory_columns`) resolves the column names and cleans the rows.
2. `_as_arrow` and `_timestamp_arrow` turn columns into the Arrow arrays the Rust kernels read.
3. `_to_native` builds the result in the caller's dataframe backend.
"""

from __future__ import annotations

import math
import os
import re
import sys
import warnings
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, overload

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.constants import (
    DATETIME_CANDIDATES,
    END_TIMESTAMP_CANDIDATES,
    LAT_CANDIDATES,
    LNG_CANDIDATES,
    LOCATION_CANDIDATES,
    MS_PER_DAY,
    NULL_I64,
    ROW_ORDER_COL,
    TIMESTAMP_CANDIDATES,
    UID_CANDIDATES,
    USER_ID_CANDIDATES,
)

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Protocol, Union

    from narwhals.typing import IntoDataFrame, IntoSeries

    from fastmob.core.base import BaseDataFrame

    class _ArrowExportable(Protocol):
        def __arrow_c_array__(self, requested_schema: object = None) -> tuple[object, object]: ...

    # One column of values, as accepted by `_as_arrow`: a series of any backend, an array, a kernel result or a list.
    ColumnLike = Union[nw.Series, IntoSeries, np.ndarray, pa.Array, pa.ChunkedArray, _ArrowExportable, Sequence[Any]]


def _read_every_pandas_time_zone() -> None:
    """Make Narwhals read the dtype of a pandas datetime whatever its time zone is called.

    Narwhals (2.19 at least) takes the zone from the dtype's name and only allows letters and ``/`` there, so
    ``America/New_York``, ``Etc/GMT+3`` or a fixed offset gave the dtype ``Unknown``, and every ``.dt`` step raised
    ``TypeError``. This widens that one pattern to any name. It runs when fastmob is imported, because every
    function reads dtypes through Narwhals; `tests/correctness/test_time_zones.py` covers all zones.

    A Narwhals that no longer has the pattern, or already allows any name, is left alone.
    """
    try:
        from narwhals._pandas_like import utils as pandas_like

        pattern = pandas_like.PATTERN_PD_DATETIME
        widened = pattern.pattern.replace(r"[a-zA-Z\/]+", r"[^\]]+")
        if widened != pattern.pattern:
            pandas_like.PATTERN_PD_DATETIME = re.compile(widened, pattern.flags)
            pandas_like.non_object_native_to_narwhals_dtype.cache_clear()
    except (ImportError, AttributeError):  # pragma: no cover - a later Narwhals reorganised its internals
        pass


_read_every_pandas_time_zone()


# PyArrow (24.0 at least) segfaults when it exports a view array whose values all fit inline, as
# ``cast(pa.string_view())`` builds them, and has no ``take``, ``filter``, ``sort`` or join for either view type.
# Casting to the offset types is safe, so fastmob does that before anything else touches a view column.
_PLAIN_FOR_VIEW = {
    getattr(pa, view)(): getattr(pa, plain)()
    for view, plain in (("string_view", "large_string"), ("binary_view", "large_binary"))
    if hasattr(pa, view)
}


def _is_nested(kind: pa.DataType) -> bool:
    """Whether ``kind`` holds other values; before PyArrow 15, `pyarrow.types.is_nested` missed fixed-size lists.

    >>> _is_nested(pa.list_(pa.int8(), 2)), _is_nested(pa.string())
    (True, False)
    """
    return pa.types.is_nested(kind) or pa.types.is_fixed_size_list(kind)


def _plain_type(dtype: pa.DataType) -> pa.DataType:
    """Return ``dtype`` with every view type in it replaced by the offset type, also inside nested types.

    >>> import pyarrow as pa
    >>> _plain_type(pa.list_(pa.string_view()))
    ListType(list<item: large_string>)
    >>> _plain_type(pa.int64())
    DataType(int64)
    """
    if dtype in _PLAIN_FOR_VIEW:
        return _PLAIN_FOR_VIEW[dtype]
    if pa.types.is_dictionary(dtype):
        return pa.dictionary(dtype.index_type, _plain_type(dtype.value_type), dtype.ordered)
    if not _is_nested(dtype):
        return dtype

    def plain(field: pa.Field) -> pa.Field:
        return field.with_type(_plain_type(field.type))

    if pa.types.is_list(dtype):
        return pa.list_(plain(dtype.value_field))
    if pa.types.is_large_list(dtype):
        return pa.large_list(plain(dtype.value_field))
    if pa.types.is_fixed_size_list(dtype):
        return pa.list_(plain(dtype.value_field), dtype.list_size)
    if pa.types.is_struct(dtype):
        return pa.struct([plain(dtype.field(i)) for i in range(dtype.num_fields)])
    if pa.types.is_map(dtype):
        return pa.map_(plain(dtype.key_field), plain(dtype.item_field), keys_sorted=dtype.keys_sorted)
    return dtype


def _plain_arrow(values: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Cast away the view types of an array; any other array is returned as it is.

    >>> import pyarrow as pa
    >>> _plain_arrow(pa.array(["a"]).cast(pa.string_view())).type
    DataType(large_string)
    """
    target = _plain_type(values.type)
    return values if target == values.type else values.cast(target)


def _without_views(data: Any) -> Any:
    """Return a PyArrow or pandas table with its view columns cast; any other object is returned as it is.

    Polars frames are left alone: Narwhals reads them into offset types.

    >>> import pyarrow as pa
    >>> table = pa.table({"uid": pa.array(["a"]).cast(pa.string_view())})
    >>> _without_views(table).schema.field("uid").type
    DataType(large_string)
    """
    if isinstance(data, pa.Table):
        for position, field in enumerate(data.schema):
            target = _plain_type(field.type)
            if target != field.type:
                data = data.set_column(position, field.with_type(target), data.column(position).cast(target))
        return data
    if not nw.dependencies.is_pandas_dataframe(data):
        return data
    plain = data
    for position, dtype in enumerate(data.dtypes):
        arrow_type = getattr(dtype, "pyarrow_dtype", None)
        if arrow_type is None or _plain_type(arrow_type) == arrow_type:
            continue
        pandas = sys.modules["pandas"]
        if plain is data:
            plain = data.copy(deep=False)
        values = _plain_arrow(pa.array(data.iloc[:, position].array))
        plain.isetitem(position, pandas.arrays.ArrowExtensionArray(values))
    return plain


def _with_own_rows(data: Any) -> Any:
    """Give the struct and fixed-size list columns of a Polars frame rows of their own; return anything else as is.

    Polars exports a sliced column of these types that holds nulls as an invalid Arrow array, which raises or aborts
    the process. Gathering every row builds a valid one.

    >>> import polars as pl
    >>> sliced = pl.DataFrame({"uid": [{"a": 1}, None, {"a": 2}]}).slice(1)
    >>> _with_own_rows(sliced)["uid"].to_arrow().to_pylist()
    [None, {'a': 2}]
    """
    pl = sys.modules.get("polars")
    if pl is None or not isinstance(data, pl.DataFrame):
        return data
    nested = [name for name, dtype in data.schema.items() if isinstance(dtype, (pl.Struct, pl.Array))]
    if not nested:
        return data
    rows = pl.arange(0, data.height, eager=True)
    return data.with_columns([data.get_column(name).gather(rows) for name in nested])


def _from_native(data: Any, *, eager_only: bool = True) -> nw.DataFrame:
    """Wrap a caller's dataframe in Narwhals, with its view columns cast to offset types (see `_without_views`).

    Every dataframe fastmob is given goes through here, so nothing downstream meets a view array.

    >>> import pyarrow as pa
    >>> table = pa.table({"uid": pa.array(["a"]).cast(pa.string_view())})
    >>> _from_native(table).to_native().schema.field("uid").type
    DataType(large_string)
    """
    if isinstance(data, nw.DataFrame):
        native = data.to_native()
        plain = _without_views(_with_own_rows(native))
        return data if plain is native else nw.from_native(plain, eager_only=eager_only)
    return nw.from_native(_without_views(_with_own_rows(data)), eager_only=eager_only)


def require_optional(module_name: str, extra: str) -> ModuleType:
    """Import an optional dependency or give its fastmob installation hint."""
    try:
        return import_module(module_name)
    except ImportError as exc:
        raise ImportError(f"{module_name} is required: pip install fastmob[{extra}]") from exc


def _pick_existing_column(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    """Return the first candidate that exists in ``columns``, or None."""
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def _detect_required_column(
    df: nw.DataFrame,
    explicit: str | None,
    candidates: Sequence[str],
) -> str:
    """Return an explicit or auto-detected column, raising when none is available."""
    column = explicit or _pick_existing_column(df.columns, candidates)
    if column is None:
        raise ValueError(
            f"Could not detect a required column. Tried: {candidates}. "
            f"Available columns: {df.columns}. Pass the column name explicitly."
        )
    _require_column(df.columns, column)
    return column


def _require_column(columns: Sequence[str], column: str) -> None:
    """Raise a ``ValueError`` when an explicitly named column does not exist."""
    if column not in columns:
        raise ValueError(f"Column {column!r} not found. Available columns: {list(columns)}.")


class _VisitColumns(NamedTuple):
    """Column names of a table of visits (stays), None where there is none."""

    uid: str | None
    location: str | None
    purpose: str | None
    start: str | None
    end: str | None


def _detect_visit_columns(
    columns: Sequence[str],
    *,
    uid_col: str | None,
    location_col: str | None,
    start_col: str | None,
    end_col: str | None,
    purpose_col: str | None = None,
    purpose_candidates: Sequence[str] = (),
) -> _VisitColumns:
    """Resolve the columns of a table of visits that are not named explicitly.

    Nothing is required here: each caller says which columns it needs.

    Parameters
    ----------
    columns : sequence of str
        Column names of the table.
    uid_col : str or None
        User-ID column.
    location_col : str or None
        Location-ID (or area) column.
    start_col : str or None
        Visit start column.
    end_col : str or None
        Visit end column.
    purpose_col : str or None, optional
        Purpose column.
    purpose_candidates : sequence of str, optional
        Names to try for the purpose column; callers differ. None are tried by default.

    Returns
    -------
    _VisitColumns
        The resolved names.

    Examples
    --------
    >>> names = _detect_visit_columns(
    ...     ["uid", "area", "timestamp"], uid_col=None, location_col=None, start_col=None, end_col=None
    ... )
    >>> names.uid, names.location, names.start, names.end
    ('uid', 'area', 'timestamp', None)
    """
    return _VisitColumns(
        uid_col or _pick_existing_column(columns, USER_ID_CANDIDATES),
        location_col or _pick_existing_column(columns, LOCATION_CANDIDATES),
        purpose_col or _pick_existing_column(columns, purpose_candidates),
        start_col or _pick_existing_column(columns, TIMESTAMP_CANDIDATES),
        end_col or _pick_existing_column(columns, END_TIMESTAMP_CANDIDATES),
    )


def _require_columns(df: nw.DataFrame, required: Sequence[str], level: str | None = None) -> None:
    """Raise a ValueError naming the ``required`` columns that ``df`` lacks.

    ``level`` names a fastmob table (e.g. ``"Trips"``) in the message; without it the message lists the columns
    that are there.
    """
    missing = [col for col in required if col not in df.columns]
    if not missing:
        return
    if level is None:
        raise ValueError(f"Missing required column(s): {missing}. Available columns: {df.columns}.")
    raise ValueError(f"{level} is missing required columns: {missing}")


def _in_backend_of(frame: nw.DataFrame, like: nw.DataFrame) -> nw.DataFrame:
    """Return ``frame`` in the backend of ``like``, so that the two can be joined.

    A pandas index is dropped: PyArrow would turn a non-default one into an ``__index_level_0__`` column.

    >>> import narwhals as nw, pandas as pd, polars as pl
    >>> catalogue = nw.from_native(pd.DataFrame({"location_id": [1]}), eager_only=True)
    >>> _in_backend_of(catalogue, nw.from_native(pl.DataFrame({"a": [1]}), eager_only=True)).to_native().columns
    ['location_id']
    """
    if frame.implementation == like.implementation:
        return frame
    table = nw.maybe_reset_index(frame).to_arrow()
    if like.implementation.is_pyarrow():  # which refuses to join ``string`` keys to ``large_string`` ones
        types = like.to_native().schema
        texts = (pa.string(), pa.large_string())
        for position, field in enumerate(table.schema):
            if field.type in texts and field.name in types.names and types.field(field.name).type in texts:
                table = table.set_column(
                    position, field.name, table.column(position).cast(types.field(field.name).type)
                )
    return nw.from_arrow(table, backend=like.implementation)


def _own_data(result: IntoDataFrame, *computed: str) -> IntoDataFrame:
    """Give a pandas result its own values, so that writing into it cannot change the caller's input.

    Narwhals adds columns to a pandas frame without copying the others. Unless pandas copies on write (always from
    pandas 3), a write into such a result would go into the input too. The columns the function did not compute are
    copied, on several threads; other backends never share mutable values and are returned as they are.

    Parameters
    ----------
    result : dataframe
        A native dataframe about to be returned to the caller.
    *computed : str
        Columns of ``result`` that the caller of this helper made itself, which nothing else holds.

    Returns
    -------
    dataframe
        ``result``, or a copy of it.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"a": [1.0]})
    >>> owned = _own_data(frame)
    >>> owned.loc[0, "a"] = 2.0
    >>> frame.loc[0, "a"]
    1.0
    """
    if not nw.dependencies.is_pandas_dataframe(result):
        return result
    pandas = sys.modules["pandas"]
    if int(pandas.__version__.split(".")[0]) >= 3 or pandas.options.mode.copy_on_write is True:
        return result
    with ThreadPoolExecutor() as pool:
        columns = list(
            pool.map(
                lambda name, values: values if name in computed else values.copy(),
                result.columns,
                [result.iloc[:, position].array for position in range(result.shape[1])],
            )
        )
    owned = pandas.DataFrame(dict(enumerate(columns)), index=result.index, copy=False)
    owned.columns = result.columns
    owned.attrs = dict(result.attrs)
    return owned


def _empty_like(nw_df: nw.DataFrame, columns: list[str]) -> IntoDataFrame:
    """Build an empty native DataFrame using the same backend as ``nw_df``."""
    return nw.from_dict({col: [] for col in columns}, backend=nw_df.implementation).to_native()


def _with_datetime_column(df: nw.DataFrame, column: str) -> nw.DataFrame:
    """Ensure a datetime column has a backend-native datetime dtype.

    1. Leave a time-zone-aware column as it is: casting it would turn Polars and PyArrow values into naive UTC, while
       pandas keeps the zone, and local clock times must be the same on every backend.
    2. Cast any other column to ``Datetime``.
    3. If the backend refuses the cast, parse the column as strings.

    This is done once at the dataframe boundary: some pandas inputs hold datetimes as object or string columns, which
    Narwhals' ``.dt`` namespace and the Arrow export reject.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    column : str
        Name of the datetime column.

    Returns
    -------
    narwhals.DataFrame
        ``df`` with that column typed as a datetime.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"datetime": ["2020-01-01"]}), eager_only=True)
    >>> isinstance(_with_datetime_column(df, "datetime").schema["datetime"], nw.Datetime)
    True
    """
    if getattr(df.schema[column], "time_zone", None) is not None:
        return df
    try:
        return df.with_columns(nw.col(column).cast(nw.Datetime).alias(column))
    except Exception:  # noqa: BLE001
        return df.with_columns(nw.col(column).str.to_datetime().alias(column))


_PACKAGE_DIR = os.path.dirname(os.path.dirname(__file__)) + os.sep


def _warn_user(message: str) -> None:
    """Emit a ``UserWarning`` that points at the first caller outside fastmob."""
    level = 2
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back
        level += 1
    warnings.warn(message, UserWarning, stacklevel=level)


def _drop_null_datetimes(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Drop the rows with a null datetime, and warn once with the number of rows dropped.

    This is the one rule for null datetimes: every function that reads them calls this on its input, before it picks a
    presorted or indexed kernel, so no backend or row order treats such a row differently.

    1. Parse a column that does not have a datetime dtype, to find the values that only become null when parsed.
    2. Return ``df`` unchanged when no column has a null, which on Polars and PyArrow only reads the null count.
    3. Otherwise drop the rows that are null in any of the columns. The columns themselves are not converted.

    Parameters
    ----------
    df : narwhals.DataFrame
        Input of a public function.
    *columns : str or None
        Datetime columns a row needs. None and names that are not columns are ignored.

    Returns
    -------
    narwhals.DataFrame
        The rows where every one of those columns holds a value.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd, warnings
    >>> df = nw.from_native(pd.DataFrame({"datetime": ["2020-01-01", None]}), eager_only=True)
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     len(_drop_null_datetimes(df, "datetime"))
    1
    """
    missing = None
    for column in dict.fromkeys(columns):
        if column is None or column not in df.columns:
            continue
        series = df.get_column(column)
        if not isinstance(series.dtype, (nw.Datetime, nw.Date)):
            series = _with_datetime_column(df.select(column), column).get_column(column)
        if series.null_count():
            nulls = series.is_null()
            missing = nulls if missing is None else missing | nulls
    if missing is None:
        return df
    kept = df.filter(~missing)
    _warn_user(f"Dropped {len(df) - len(kept)} row(s) with a null datetime.")
    return kept


def _skip_missing_coordinates(df: nw.DataFrame, lat_col: str, lng_col: str) -> nw.DataFrame:
    """Null every missing coordinate, and warn once with the number of rows that lack one.

    This is the one rule for missing coordinates in the location measures: a NaN counts as missing like a null, so
    that Polars and PyArrow, which keep the two apart, skip the same rows as pandas. The rows stay, so that a user
    without any position is still reported; the callers and their kernels skip a null coordinate.

    Parameters
    ----------
    df : narwhals.DataFrame
        Input of a public function.
    lat_col : str
        Latitude column.
    lng_col : str
        Longitude column.

    Returns
    -------
    narwhals.DataFrame
        ``df`` with NaN coordinates replaced by null.

    Examples
    --------
    >>> import narwhals as nw, polars as pl, warnings
    >>> df = nw.from_native(pl.DataFrame({"lat": [float("nan"), 1.0], "lng": [0.0, 1.0]}), eager_only=True)
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     _skip_missing_coordinates(df, "lat", "lng").get_column("lat").to_list()
    [None, 1.0]
    """
    from fastmob._core import coordinates_all_finite

    # On pandas, one scan in Rust of both columns replaces a boolean series per column and per test.
    plain_floats = df.schema[lat_col] == nw.Float64 and df.schema[lng_col] == nw.Float64
    if (
        df.implementation.is_pandas_like()
        and plain_floats
        and coordinates_all_finite(_as_arrow(df.get_column(lat_col)), _as_arrow(df.get_column(lng_col)))
    ):
        return df
    nulled = [
        nw.when(~nw.col(column).is_nan()).then(nw.col(column)).alias(column)
        for column in (lat_col, lng_col)
        if df.schema[column].is_float() and df.get_column(column).is_nan().any()
    ]
    df = df.with_columns(*nulled) if nulled else df
    missing = int((df.get_column(lat_col).is_null() | df.get_column(lng_col).is_null()).sum())
    if missing:
        _warn_user(f"Skipped {missing} row(s) with a missing coordinate.")
    return df


def _sort_keeping_ties(df: nw.DataFrame, columns: list[str]) -> nw.DataFrame:
    """Sort by ``columns``; rows that tie keep their input order.

    Polars needs to be asked for a stable sort. pandas is asked too (it matters with one column: with several it is
    stable anyway) and PyArrow's sort is documented as stable. Any other backend gets a row number as last key.
    Rows with a null come first.

    Parameters
    ----------
    df : narwhals.DataFrame
        Rows to sort.
    columns : list of str
        Sort columns, the first one most significant.

    Returns
    -------
    narwhals.DataFrame
        The sorted rows.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"t": [2, 1, 2], "v": [0, 1, 2]}), eager_only=True)
    >>> _sort_keeping_ties(df, ["t"]).get_column("v").to_list()
    [1, 0, 2]
    """
    if df.implementation is nw.Implementation.POLARS:
        return _from_native(df.to_native().sort(columns, maintain_order=True))
    if df.implementation is nw.Implementation.PANDAS:
        return _from_native(df.to_native().sort_values(columns, kind="stable", na_position="first"))
    if df.implementation is nw.Implementation.PYARROW:
        encoded = _encode_nested(df, *columns)
        if encoded is df:
            return df.sort(columns)
        # PyArrow cannot sort structs or lists: find the order with their codes, then take the rows themselves.
        order = encoded.with_row_index(ROW_ORDER_COL).sort([*columns, ROW_ORDER_COL]).get_column(ROW_ORDER_COL)
        return _from_native(df.to_native().take(order.to_arrow()))
    return df.with_row_index(ROW_ORDER_COL).sort([*columns, ROW_ORDER_COL]).drop(ROW_ORDER_COL)


def _parsed_datetimes(df: nw.DataFrame, *columns: str) -> nw.DataFrame:
    """Parse the ``columns`` that are not datetimes yet (strings, objects); datetime columns are left untouched.

    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"t": ["2020-01-01 10:00"]}), eager_only=True)
    >>> isinstance(_parsed_datetimes(df, "t").schema["t"], nw.Datetime)
    True
    """
    for column in columns:
        if not isinstance(df.schema[column], (nw.Datetime, nw.Date)):
            df = _with_datetime_column(df, column)
    return df


def _as_local_time(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Parse the ``columns`` and drop the time zone of aware ones, keeping the local clock time.

    For computations on calendar days and times of day, which must be the ones where the user is. None is ignored.

    >>> import narwhals as nw, pandas as pd
    >>> aware = pd.to_datetime(["2020-01-01 09:00"]).tz_localize("Asia/Tokyo")
    >>> df = nw.from_native(pd.DataFrame({"t": aware}), eager_only=True)
    >>> str(_as_local_time(df, "t").to_native()["t"].iloc[0])
    '2020-01-01 09:00:00'
    """
    for column in columns:
        if column is not None:
            df = _strip_time_zone(_parsed_datetimes(df, column), column)
    return df


def _as_naive_utc(df: nw.DataFrame, *columns: str) -> nw.DataFrame:
    """Parse the ``columns`` and turn time-zone-aware ones into naive UTC, which is what `stay_locations` returns.

    Naive datetime columns are left untouched.

    >>> import narwhals as nw, pandas as pd
    >>> aware = pd.to_datetime(["2020-01-01 09:00"]).tz_localize("Asia/Tokyo")
    >>> df = nw.from_native(pd.DataFrame({"t": aware}), eager_only=True)
    >>> str(_as_naive_utc(df, "t").to_native()["t"].iloc[0])
    '2020-01-01 00:00:00'
    """
    df = _parsed_datetimes(df, *columns)
    for column in columns:
        if getattr(df.schema[column], "time_zone", None) is not None:
            df = df.with_columns(nw.col(column).dt.convert_time_zone("UTC").dt.replace_time_zone(None))
    return df


def _strip_time_zone(df: nw.DataFrame, column: str) -> nw.DataFrame:
    """Drop timezone metadata while preserving each timestamp's local clock time.

    pandas turns an Arrow-backed timestamp into its UTC reading when the zone is removed, so those are converted with
    PyArrow.

    >>> import narwhals as nw, pandas as pd, pyarrow as pa
    >>> times = pd.Series(pd.to_datetime(["2020-01-01 09:00"]).tz_localize("Asia/Tokyo"))
    >>> df = nw.from_native(times.astype(pd.ArrowDtype(pa.timestamp("ns", "Asia/Tokyo"))).to_frame("t"), eager_only=True)
    >>> str(_strip_time_zone(df, "t").to_native()["t"].iloc[0])
    '2020-01-01 09:00:00'
    """
    dtype = df.schema[column]
    if not isinstance(dtype, nw.Datetime) or dtype.time_zone is None:
        return df
    if df.implementation.is_pandas_like():
        native = df.get_column(column).to_native()
        if hasattr(native.dtype, "pyarrow_dtype"):
            local = type(native.array)(pc.local_timestamp(pa.array(native)))
            series = type(native)(local, index=native.index, name=native.name)
            return df.with_columns(nw.from_native(series, series_only=True))
    return df.with_columns(nw.col(column).dt.replace_time_zone(None))


def _as_naive_microseconds(df: nw.DataFrame, *columns: str) -> nw.DataFrame:
    """Drop time zones, keeping the local clock time, and cast datetime columns to the kernels' ``datetime[us]``."""
    df = _parsed_datetimes(df, *columns)
    for column in columns:
        df = _strip_time_zone(df, column)
    return df.with_columns(nw.col(column).cast(nw.Datetime("us")) for column in columns)


def _is_arrow_backed(data: nw.DataFrame | nw.Series) -> bool:
    """True when the data lives in Arrow buffers (Polars or PyArrow), False for pandas-like backends."""
    return data.implementation.value in ("polars", "pyarrow")


def _backend_values(series: nw.Series) -> pa.Array | pa.ChunkedArray | np.ndarray:
    """Return a column in its backend's own buffers: Arrow for Polars/PyArrow, NumPy for pandas-like."""
    return series.to_arrow() if _is_arrow_backed(series) else series.to_numpy()


@overload
def _as_arrow(values: pa.ChunkedArray) -> pa.ChunkedArray: ...


@overload
def _as_arrow(values: ColumnLike) -> pa.Array: ...


def _as_arrow(values: ColumnLike) -> pa.Array | pa.ChunkedArray:
    """Return a concrete Arrow array from a Narwhals, pandas, pyo3-arrow, NumPy or Arrow value.

    This is the one conversion used at Python/Rust boundaries. NaN stays a NaN value: it is never turned into an
    Arrow null, so a consumer that treats NaN as missing has to test for it itself. Arrays of a view type come back
    as the matching offset type (see `_plain_type`). Steps:

    1. A NumPy-backed pandas float series (Narwhals or native) is wrapped around its own buffer, without a copy.
       ``Series.to_arrow()`` would go through ``pa.Array.from_pandas``, which scans every value and turns NaN into
       null (about 40 ms per 24M rows).
    2. Any other value goes through its ``to_arrow``/``to_pyarrow`` method, or through `pa.array`.
    3. A chunked series is combined into one chunk, since kernels read one contiguous buffer.

    Parameters
    ----------
    values : ColumnLike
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
        try:
            array = values.to_arrow()
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            if values.dtype != nw.Object:
                raise
            return _objects_as_strings(values)
        if values.dtype == nw.Object and isinstance(array.type, pa.BaseExtensionType):
            return _objects_as_strings(values)
        array = _plain_arrow(array)  # before combining chunks, which also crashes on views
        return _single_chunk(array) if isinstance(array, pa.ChunkedArray) else array
    if hasattr(values, "to_arrow"):
        values = values.to_arrow()
    if hasattr(values, "to_pyarrow"):
        values = values.to_pyarrow()
    if not isinstance(values, (pa.Array, pa.ChunkedArray)):
        values = pa.array(values)
    return _plain_arrow(values)


def _objects_as_strings(series: nw.Series) -> pa.Array:
    """Return a column of Python objects Arrow has no type for (mixed types, UUIDs) as strings.

    Ids only have to be told apart, so their text is enough, as long as two different values never read the same.

    Raises
    ------
    ValueError
        When two different values have the same text, such as ``1`` and ``"1"``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> series = nw.from_native(pd.Series([1, "a", None], name="uid", dtype=object), series_only=True)
    >>> _objects_as_strings(series).to_pylist()
    ['1', 'a', None]
    """
    values = series.to_list()
    texts = [None if missing else str(value) for value, missing in zip(values, series.is_null().to_list())]
    distinct_values = {(type(value), value) for value, text in zip(values, texts) if text is not None}
    if len(set(texts) - {None}) < len(distinct_values):
        raise ValueError(
            f"Column {series.name!r} mixes types in a way that makes different values look the same, "
            "such as 1 and '1'. Convert it to a single type first."
        )
    return pa.array(texts, type=pa.string())


def _decode_categoricals(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Replace categorical ``columns`` by their plain values, on any backend.

    For values of different columns that are compared or stacked: two categoricals only compare when they have the
    same categories.

    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"a": pd.Categorical(["x"])}), eager_only=True)
    >>> _decode_categoricals(df, "a").to_native()["a"].tolist()
    ['x']
    """
    plain = [
        _arrow_series(df, column, _decoded_arrow(df.get_column(column))).alias(column)
        for column in dict.fromkeys(columns)
        if column in df.columns and isinstance(df.schema[column], (nw.Categorical, nw.Enum))
    ]
    return df.with_columns(*plain) if plain else df


def _merge_signed_zeros(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Turn ``-0.0`` into ``0.0`` in the float ``columns``, so that no backend takes them for two ids.

    pandas, Polars and fastmob's kernels already treat them as one id; PyArrow's ``group_by`` and a cast to strings
    do not. None and names that are not float columns are ignored.

    >>> import narwhals as nw, pyarrow as pa
    >>> df = nw.from_native(pa.table({"uid": [-0.0]}), eager_only=True)
    >>> str(_merge_signed_zeros(df, "uid").to_native()["uid"][0])
    '0.0'
    """
    floats = [column for column in dict.fromkeys(columns) if column in df.columns and df.schema[column].is_float()]
    # Not ``column + 0.0``: Polars drops that addition.
    positive = [
        nw.when(nw.col(column) == 0).then(nw.lit(0.0, dtype=df.schema[column])).otherwise(nw.col(column)).alias(column)
        for column in floats
    ]
    return df.with_columns(*positive) if positive else df


def _plain_ids(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Make id columns something every backend can sort, group and join.

    1. A column of mixed Python objects becomes strings (see `_objects_as_strings`).
    2. A dictionary column of a PyArrow table is decoded: PyArrow cannot sort or group it. Give the result's column
       its type back with `_restore_ids`.
    3. ``-0.0`` in a float column of a PyArrow table becomes ``0.0``: PyArrow groups the two apart, while pandas,
       Polars and fastmob's kernels take them for one id.
    4. An extension column of a PyArrow table, such as a UUID one, becomes its storage array: PyArrow cannot group
       or join it. `_restore_ids` gives the type back.
    5. A struct or list column of a PyArrow table, which PyArrow cannot sort, group or join, becomes the text of each
       value (see `_nested_keys`), and sorts by that text, as pandas sorts them. `_restore_ids` gives the values back.

    Columns that are fine already are not touched.

    Parameters
    ----------
    df : narwhals.DataFrame
        Input of a public function.
    *columns : str or None
        Id columns. None and names that are not columns are ignored.

    Returns
    -------
    narwhals.DataFrame
        ``df`` with those columns made plain.

    Examples
    --------
    >>> import narwhals as nw, pyarrow as pa
    >>> table = pa.table({"uid": pa.array(["b", "a"]).dictionary_encode()})
    >>> _plain_ids(nw.from_native(table, eager_only=True), "uid").schema["uid"]
    String
    """
    objects = [
        _arrow_series(df, column, df.get_column(column)).alias(column)
        for column in dict.fromkeys(columns)
        if column in df.columns and df.schema[column] == nw.Object
    ]
    df = df.with_columns(*objects) if objects else df
    if df.implementation is not nw.Implementation.PYARROW:
        return df
    df = _encode_nested(_unwrap_extensions(df, *columns), *columns)
    return _decode_categoricals(_merge_signed_zeros(df, *columns), *columns)


def _unwrap_extensions(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Replace each of the ``columns`` of a PyArrow table that has an extension type by its storage array.

    >>> import narwhals as nw, pyarrow as pa
    >>> table = pa.table({"uid": pa.ExtensionArray.from_storage(pa.uuid(), pa.array([bytes(16)], pa.binary(16)))})
    >>> str(_unwrap_extensions(nw.from_native(table, eager_only=True), "uid").to_native().schema.field("uid").type)
    'fixed_size_binary[16]'
    """
    table = df.to_native()
    for column in dict.fromkeys(columns):
        if column not in df.columns:
            continue
        if isinstance(table.schema.field(column).type, pa.BaseExtensionType):
            table = table.set_column(table.column_names.index(column), column, _storage_array(table.column(column)))
    return df if table is df.to_native() else _from_native(table)


def _nested_keys(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Write each struct or list as text, so that equal values give equal text; a null stays null.

    The text of a value depends on that value only, so it names the same user after rows are filtered out.

    1. Codes the rows with `_grouping_array`.
    2. Writes the text of one row per code, so the cost in Python grows with the users and not with the rows.
    3. Gives every row the text of its code.

    >>> import pyarrow as pa
    >>> _nested_keys(pa.array([["b"], None, ["a"]])).to_pylist()
    ["('b',)", None, "('a',)"]
    """
    values = _storage_array(values)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    codes = _grouping_array(values)
    if isinstance(codes, pa.ChunkedArray):
        codes = codes.combine_chunks()
    present = codes.is_valid().to_numpy(zero_copy_only=False)
    rows = np.flatnonzero(present)
    _, first, inverse = np.unique(codes.drop_null().to_numpy(), return_index=True, return_inverse=True)
    texts = [repr(_hashable(value)) for value in values.take(pa.array(rows[first], pa.int64())).to_pylist()]
    of_row = np.zeros(len(values), dtype=np.int64)
    of_row[rows] = inverse
    return pa.array(texts, pa.large_string()).take(pa.array(of_row, mask=~present))


def _encode_nested(df: nw.DataFrame, *columns: str | None) -> nw.DataFrame:
    """Replace each of the ``columns`` of a PyArrow table that holds structs or lists by its `_nested_keys`.

    >>> import narwhals as nw, pyarrow as pa
    >>> frame = nw.from_native(pa.table({"uid": [["b"], ["a"]]}), eager_only=True)
    >>> _encode_nested(frame, "uid").to_native().column("uid").to_pylist()
    ["('b',)", "('a',)"]
    """
    table = df.to_native()
    for column in dict.fromkeys(columns):
        if column in df.columns and _is_nested(_storage_array(table.column(column)).type):
            table = table.set_column(table.column_names.index(column), column, _nested_keys(table.column(column)))
    return df if table is df.to_native() else _from_native(table)


def _decode_nested(keys: pa.ChunkedArray, values: pa.ChunkedArray) -> pa.Array:
    """Return the struct or list of ``values`` that each of the ``keys`` of `_nested_keys` was written from.

    >>> import pyarrow as pa
    >>> _decode_nested(pa.chunked_array([["('b',)", "('a',)"]]), pa.chunked_array([[["a"], ["b"]]])).to_pylist()
    [['b'], ['a']]
    """
    values = values.combine_chunks()
    return values.take(pc.index_in(keys.combine_chunks(), value_set=_nested_keys(values)))


def _restore_ids(result: IntoDataFrame, source: nw.DataFrame, *columns: str | None) -> IntoDataFrame:
    """Give the id columns of a result the type they have in ``source``, where computing them lost it.

    A PyArrow dictionary or extension column is made plain by `_plain_ids`, and a Polars enum comes back from the kernels as a
    categorical, which Polars does not join or concatenate with the enum. Other columns are returned unchanged.

    >>> import narwhals as nw, pyarrow as pa
    >>> source = nw.from_native(pa.table({"uid": pa.array(["a"]).dictionary_encode()}), eager_only=True)
    >>> str(_restore_ids(pa.table({"uid": ["a"]}), source, "uid").schema.field("uid").type)
    'dictionary<values=string, indices=int32, ordered=0>'
    """
    if source.implementation is nw.Implementation.POLARS:
        enums = [
            column
            for column in dict.fromkeys(columns)
            if column is not None and isinstance(source.schema.get(column), nw.Enum) and column in result.columns
        ]
        if not enums:
            return result
        frame = nw.from_native(result, eager_only=True)
        return frame.with_columns(nw.col(column).cast(source.schema[column]) for column in enums).to_native()
    if source.implementation is not nw.Implementation.PYARROW:
        return result
    for column in dict.fromkeys(columns):
        if column is None or column not in source.columns or column not in result.column_names:
            continue
        kind = source.to_native().schema.field(column).type
        position = result.column_names.index(column)
        out = result.schema.field(column).type
        if _is_nested(kind) and (pa.types.is_string(out) or pa.types.is_large_string(out)):
            values = _decode_nested(result.column(column), source.to_native().column(column))
            result = result.set_column(position, column, values)
        elif isinstance(source.schema[column], (nw.Categorical, nw.Enum)):
            result = result.set_column(position, column, result.column(column).combine_chunks().dictionary_encode())
        elif isinstance(kind, pa.BaseExtensionType) and result.schema.field(column).type != kind:
            storage = result.column(column).combine_chunks().cast(kind.storage_type)
            result = result.set_column(position, column, pa.ExtensionArray.from_storage(kind, storage))
    return result


def _present_mask(array: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """True where a value is neither null nor NaN, for consumers that treat both as missing."""
    valid = pc.is_valid(array)
    return pc.and_kleene(valid, pc.invert(pc.is_nan(array))) if pa.types.is_floating(array.type) else valid


def _single_chunk(values: pa.ChunkedArray) -> pa.Array:
    """Return the values of a chunked array as one array, without copying an only chunk.

    ``ChunkedArray.combine_chunks`` copies even then: about 50 ms for a column of 25M values.

    >>> import pyarrow as pa
    >>> _single_chunk(pa.chunked_array([[1, 2]])).to_pylist(), _single_chunk(pa.chunked_array([[1], [2]])).to_pylist()
    ([1, 2], [1, 2])
    """
    return values.chunk(0) if values.num_chunks == 1 else values.combine_chunks()


def _to_arrow_columns(df: nw.DataFrame, columns: Iterable[str | None]) -> dict[str, pa.Array]:
    """Return several columns as Arrow arrays keyed by name (None names skipped), keeping NaN as `_as_arrow` does."""
    names = list(dict.fromkeys(name for name in columns if name is not None))
    if not names:
        return {}
    if not _is_arrow_backed(df):
        # A table conversion of a pandas frame would turn NaN into null.
        return {name: _as_arrow(df.get_column(name)) for name in names}
    # One table conversion, so polars rechunks the columns concurrently.
    table = df.select(names).to_arrow()
    return {name: _single_chunk(table.column(name)) for name in names}


def _storage_array(values: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Return the storage of an extension array, such as the bytes of a UUID column; other arrays unchanged.

    PyArrow cannot group, sort or join extension types, and the kernels do not read them.

    >>> import pyarrow as pa
    >>> ids = pa.ExtensionArray.from_storage(pa.uuid(), pa.array([bytes(16)], pa.binary(16)))
    >>> str(_storage_array(ids).type)
    'fixed_size_binary[16]'
    """
    if not isinstance(values.type, pa.BaseExtensionType):
        return values
    if isinstance(values, pa.ChunkedArray):
        return pa.chunked_array([chunk.storage for chunk in values.chunks], values.type.storage_type)
    return values.storage


def _holds(kind: pa.DataType, test: Callable[[pa.DataType], bool]) -> bool:
    """Whether ``kind``, or a type nested in it, passes ``test``."""
    return test(kind) or any(_holds(kind.field(index).type, test) for index in range(kind.num_fields))


def _polars_miscodes(kind: pa.DataType) -> bool:
    """Whether Polars codes values of ``kind`` wrongly.

    Polars reads a null map as an empty one, and ranks equal fixed-size lists that hold structs differently.

    >>> _polars_miscodes(pa.list_(pa.struct([("a", pa.int8())]), 2)), _polars_miscodes(pa.list_(pa.int8(), 2))
    (True, False)
    """
    return _holds(kind, pa.types.is_map) or _holds(
        kind, lambda part: pa.types.is_fixed_size_list(part) and _holds(part.value_type, pa.types.is_struct)
    )


def _grouping_array(values: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Return an array the kernels can group and sort that tells apart the same values as ``values``.

    An extension array gives its storage (see `_storage_array`), and the kernels read the fixed-size binary storage of
    a UUID as variable-length binary. They cannot read decimals, and neither they nor PyArrow can group structs or
    lists: these give one integer code per row, so that equal values share a code, codes follow the values' order and
    a null stays null. Polars 1.17 or newer computes the codes of structs and lists when it is installed; otherwise
    they are computed in Python, about ten times slower.

    >>> import pyarrow as pa
    >>> codes = _grouping_array(pa.array([[2], [1], None, [2]])).to_pylist()
    >>> codes[1] < codes[0] == codes[3], codes[2]
    (True, None)
    """
    values = _storage_array(values)
    if pa.types.is_fixed_size_binary(values.type):
        return values.cast(pa.binary())
    if pa.types.is_decimal(values.type):
        ranks = pc.rank(values, sort_keys="ascending", null_placement="at_end", tiebreaker="dense")
        return pc.if_else(values.is_valid(), ranks, None)
    if not _is_nested(values.type):
        return values
    try:
        import polars as pl
    except ImportError:
        return _nested_codes(values)
    # Before 1.17 Polars panics when it ranks lists, and 1.0 gives a null struct a code.
    if tuple(int(part) for part in pl.__version__.split(".")[:2]) < (1, 17) or _polars_miscodes(values.type):
        return _nested_codes(values)
    # Through a table: given the array itself, Polars corrupts a list of strings (see `_from_dict`).
    ids = pl.from_arrow(pa.table({"ids": values})).get_column("ids")
    return ids.rank("dense").cast(pl.UInt32).to_arrow()


def _nested_codes(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """`_grouping_array` of structs or lists without Polars.

    >>> import pyarrow as pa
    >>> _nested_codes(pa.array([[2], [1], None, [2]])).to_pylist()
    [1, 0, None, 1]
    """

    def key(value):
        # Every level says first whether it is missing, so that None compares with anything.
        if value is None:
            return (True,)
        if isinstance(value, dict):
            return (False, tuple(key(item) for item in value.values()))
        if isinstance(value, (list, tuple)):
            return (False, tuple(key(item) for item in value))
        if isinstance(value, float):
            # NaN neither equals nor orders: it gets a place of its own, after the numbers.
            return (False, math.isnan(value), 0.0 if math.isnan(value) else value)
        return (False, value)

    keys = [None if value is None else key(value) for value in values.to_pylist()]
    codes = {value: code for code, value in enumerate(sorted(set(keys) - {None}))}
    return pa.array([None if value is None else codes[value] for value in keys], pa.uint32())


def _decoded_arrow(values: ColumnLike) -> pa.Array:
    """Return `_as_arrow` values as one plain array: chunks combined and dictionary (categorical) values decoded.

    Parameters
    ----------
    values : ColumnLike
        A column as accepted by `_as_arrow`.

    Returns
    -------
    pyarrow.Array
        The same values, typed as the dictionary's value type when the input was dictionary-encoded.

    Examples
    --------
    >>> import pyarrow as pa
    >>> _decoded_arrow(pa.array(["a", "b", "a"]).dictionary_encode()).type
    DataType(string)
    """
    array = _as_arrow(values)
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    return array.dictionary_decode() if pa.types.is_dictionary(array.type) else array


def _poisson_deviance(observed: np.ndarray, fitted: np.ndarray) -> float:
    """Return the Poisson deviance ``2 * sum(y * log(y / mu) - (y - mu))``, a zero count contributing ``2 * mu``.

    Parameters
    ----------
    observed : numpy.ndarray
        Observed counts ``y``, zero or positive.
    fitted : numpy.ndarray
        Expected counts ``mu``, positive wherever the observed count is positive.

    Returns
    -------
    float
        The deviance, 0 for a perfect fit.

    Examples
    --------
    >>> import numpy as np
    >>> _poisson_deviance(np.array([0.0, 2.0]), np.array([1.0, 2.0]))
    2.0
    """
    positive = observed > 0
    term = np.zeros_like(observed, dtype=np.float64)
    term[positive] = observed[positive] * np.log(observed[positive] / fitted[positive])
    return float(2.0 * np.sum(term - (observed - fitted)))


def _finite_arrow_array(values: ColumnLike) -> pa.Array | pa.ChunkedArray:
    """Cast to a float64 Arrow array and drop null and non-finite entries."""
    arr = pc.cast(_as_arrow(values), pa.float64())
    return pc.filter(arr, pc.is_finite(arr))


def _values_to_list(values: ColumnLike) -> list[Any]:
    """Materialize a column as a Python list, nulls as None."""
    return _as_arrow(values).to_pylist()


def _null_sentinel_to_none(values: list[int], sentinel: int) -> list[int | None]:
    """Convert sentinel values back to None in a materialized Python list."""
    return [None if value == sentinel else value for value in values]


def _list_column_from_offsets(flat_values: ColumnLike, offsets: ColumnLike) -> list[list[Any]]:
    """Split a flat values buffer into the lists of a list column.

    1. Materialize both buffers as Python lists.
    2. Row ``i`` gets ``flat_values[offsets[i]:offsets[i + 1]]``.

    Parameters
    ----------
    flat_values : ColumnLike
        The values of all rows, one after another.
    offsets : ColumnLike
        Where each row starts in ``flat_values``, plus the total length as a last element.

    Returns
    -------
    list of list
        ``len(offsets) - 1`` lists.

    Examples
    --------
    >>> _list_column_from_offsets([7, 8, 9], [0, 2, 3])
    [[7, 8], [9]]
    """
    flat_list = _values_to_list(flat_values)
    offset_list = _values_to_list(offsets)
    return [flat_list[start:end] for start, end in zip(offset_list, offset_list[1:])]


def _filter_result_values(
    values: ColumnLike, keep: np.ndarray | pa.Array, *, dtype: type | np.dtype | None = None
) -> pa.Array | np.ndarray:
    """Filter result values with a boolean mask: an Arrow array stays Arrow, a chunked one comes back as NumPy.

    ``dtype`` only applies to the NumPy result.
    """
    values = _as_arrow(values)
    if hasattr(values, "__arrow_c_array__"):
        return pc.filter(pa.array(values), pa.array(keep))
    return np.asarray(values, dtype=dtype)[keep]


def _narwhals_safe_value(values: ColumnLike) -> ColumnLike:
    """Convert a flat Arrow array to NumPy, so that ``nw.from_dict`` can use it with any backend.

    1. A list array (grouped per-user results) is returned unchanged; downstream code handles it as a list column.
    2. Any other Arrow array becomes NumPy, because backends such as pandas reject a bare ``pyarrow.Array``.
    3. Anything else is returned unchanged.

    Parameters
    ----------
    values : ColumnLike
        A column about to be put in a ``nw.from_dict`` mapping.

    Returns
    -------
    ColumnLike
        A value ``nw.from_dict`` accepts.

    Examples
    --------
    >>> import pyarrow as pa
    >>> _narwhals_safe_value(pa.array([1, 2]))
    array([1, 2])
    >>> _narwhals_safe_value([1, 2])
    [1, 2]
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


def _to_native(values_dict: dict[str, ColumnLike], df: nw.DataFrame) -> IntoDataFrame:
    """Build a result dataframe from a ``{name: column}`` mapping, in the backend of ``df``."""
    arrays = {name: _as_arrow(values) for name, values in values_dict.items()}
    return nw.from_arrow(pa.table(arrays), backend=df.implementation).to_native()


def _from_dict(columns: Mapping[str, Any], backend: nw.Implementation) -> nw.DataFrame:
    """`narwhals.from_dict` for columns that may hold ids which are structs or lists.

    Polars builds a corrupted column from a PyArrow list-of-strings array given to its constructor or to
    ``polars.from_arrow`` (seen with 1.39.3: reading it panics). Inside a table the same array converts correctly.

    >>> import pyarrow as pa
    >>> ids = pa.array([["a"]], pa.large_list(pa.large_string()))
    >>> _from_dict({"uid": ids}, nw.Implementation.POLARS).get_column("uid").to_list()
    [['a']]
    """
    if backend is nw.Implementation.POLARS:
        import polars as pl

        columns = {
            name: pl.from_arrow(pa.table({name: values})).get_column(name)
            if isinstance(values, (pa.Array, pa.ChunkedArray)) and _is_nested(values.type)
            else values
            for name, values in columns.items()
        }
    return nw.from_dict(columns, backend=backend)


def _hashable(value: Any) -> Hashable:
    """A dictionary key for a user id, which for a struct or list column is a dict or a list.

    Equal ids give equal keys with equal text: a float NaN becomes `math.nan`, one object that dictionaries find again,
    and ``-0.0`` becomes ``0.0``.

    >>> _hashable({"a": [1, -0.0]}), _hashable("u1")
    ((('a', (1, 0.0)),), 'u1')
    >>> _hashable(float("nan")) is _hashable(float("-nan"))
    True
    """
    if isinstance(value, dict):
        return tuple((name, _hashable(item)) for name, item in value.items())
    if isinstance(value, list):
        return tuple(map(_hashable, value))
    if isinstance(value, float):
        return math.nan if math.isnan(value) else value + 0.0
    return value


def _take_uid_values(uid_values: ColumnLike | None, user_indices: ColumnLike) -> pa.Array | pa.ChunkedArray | None:
    """Return the uid of each flat output row (``uid_values[user_indices]``), or None for a single user."""
    if uid_values is None:
        return None
    return pc.take(_as_arrow(uid_values), _as_arrow(user_indices))


def _arrow_series(df: nw.DataFrame, name: str, values: ColumnLike) -> nw.Series:
    """Wrap an Arrow array, or a kernel result, as a series of ``df``'s backend, ready for ``df.with_columns``.

    >>> import narwhals as nw, pandas as pd, pyarrow as pa
    >>> df = nw.from_native(pd.DataFrame({"a": [1, 2]}), eager_only=True)
    >>> _arrow_series(df, "name", pa.array(["x", None])).to_list()
    ['x', None]
    """
    return nw.from_arrow(pa.table({name: _as_arrow(values)}), backend=df.implementation).get_column(name)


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


def _uint64_series(df: nw.DataFrame, name: str, values: pa.Array) -> nw.Series:
    """Wrap ``uint64`` values such as H3 cells as a series of ``df``'s backend, keeping every digit beside nulls.

    pandas turns its plain integers into floats to hold a null, which rounds an H3 cell to another one, so there the
    nulls make the series its nullable ``UInt64``.

    >>> import narwhals as nw, pandas as pd, pyarrow as pa
    >>> df = nw.from_native(pd.DataFrame({"a": [1, 2]}), eager_only=True)
    >>> _uint64_series(df, "cell", pa.array([619056821840379903, None], type=pa.uint64())).to_list()
    [619056821840379903, <NA>]
    """
    if not (df.implementation.is_pandas_like() and values.null_count):
        return _arrow_series(df, name, values)
    filled = _arrow_series(df, name, pc.fill_null(values, 0)).to_native()
    nullable = filled.astype("UInt64").where(values.is_valid().to_numpy(zero_copy_only=False))
    return nw.from_native(nullable, series_only=True)


def _uint32_series(df: nw.DataFrame, values: ColumnLike, name: str) -> nw.Series:
    """Wrap an integer array as a ``UInt32`` series of ``df``'s backend, ready for ``df.with_columns``."""
    return _arrow_series(df, name, pa.array(_as_arrow(values), type=pa.uint32()))


def _factorize_arrow_values(values: ColumnLike, *, sort: bool, labels: bool = True) -> tuple[pa.Array, pa.Array | None]:
    """Replace each value of one column by a dense code, and return the value each code stands for.

    1. Converts the input to a single Arrow array.
    2. Calls the Rust kernel (``fastmob-py/src/measures/individual/factorization.rs``), which switches to its
       parallel implementation by itself above a row-count threshold.
    3. With ``labels``, takes the value of each code from the input.

    A null is a value like any other here: all nulls share one code.

    Parameters
    ----------
    values : ColumnLike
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
    # The kernel reads string dictionaries; other categorical values are factorized decoded. Labels come from
    # ``values``, so they keep the dictionary or extension type.
    if pa.types.is_null(values.type):
        encodable = values.cast(pa.int64())
    elif pa.types.is_dictionary(values.type) and values.type.value_type not in (pa.string(), pa.large_string()):
        encodable = _grouping_array(values.dictionary_decode())
    else:
        encodable = _grouping_array(values)
    raw_codes, raw_representatives = factorize_arrow(encodable, sort)
    distinct = pc.take(values, _as_arrow(raw_representatives)) if labels else None
    return _as_arrow(raw_codes), distinct


def _joint_factorize_arrow_values(*values: ColumnLike, mask_missing: bool = True) -> tuple[pa.Array, ...]:
    """Factorize several columns with one codebook, so equal values get equal codes across them.

    1. Converts each column to a single Arrow array; their types must match.
    2. Factorizes their concatenation with `_factorize_arrow_values`.
    3. Splits the codes back, one array per column.
    4. With ``mask_missing``, gives a null or NaN value a null code, which kernels skip.

    Parameters
    ----------
    *values : ColumnLike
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


def _all_unsigned_integer_arrow(*values: ColumnLike) -> bool:
    """True when every column already has an unsigned integer type.

    Lets a caller skip `_joint_factorize_arrow_values`: equal unsigned ids (for example H3 cells) are already
    comparable across columns. Signed integers still go through factorization, to avoid sign and range edge cases.
    """
    return all(pa.types.is_unsigned_integer(_as_arrow(value).type) for value in values)


_TICKS_PER_MS = {"ms": 1, "us": 1_000, "ns": 1_000_000}


def _epoch_ms(timestamps: pa.Array | pa.ChunkedArray) -> pa.Array | None:
    """Return an Arrow timestamp array as ``Int64`` Unix milliseconds, as ``_timestamp_arrow`` does with ``as_ms``.

    Dividing the ticks on the thread pool is several times faster than the backends' own conversion.

    Parameters
    ----------
    timestamps : pyarrow.Array or pyarrow.ChunkedArray
        A ``timestamp`` array.

    Returns
    -------
    pyarrow.Array or None
        None for what is not one array of millisecond, microsecond or nanosecond timestamps.

    Examples
    --------
    >>> import pyarrow as pa
    >>> _epoch_ms(pa.array([-1, 1500, None], pa.timestamp("us"))).to_pylist()
    [-1, 1, -9223372036854775808]
    """
    if not (isinstance(timestamps, pa.Array) and pa.types.is_timestamp(timestamps.type)):
        return None
    per_ms = _TICKS_PER_MS.get(timestamps.type.unit)
    if per_ms is None:
        return None
    ticks = timestamps.view(pa.int64())
    if per_ms == 1 and ticks.null_count == 0:
        return ticks
    from fastmob._core import epoch_ms

    return pa.array(epoch_ms(ticks, per_ms))


def _timestamps_and_ms(df: nw.DataFrame, datetime_col: str) -> tuple[pa.Array | pa.ChunkedArray, pa.Array]:
    """Return a datetime column both as Arrow timestamps and as ``Int64`` Unix milliseconds.

    The column is exported from the dataframe once: for pandas that alone costs about 30 ms on 25M rows.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    datetime_col : str
        Name of the datetime column.

    Returns
    -------
    tuple of pyarrow arrays
        The results of ``_timestamp_arrow`` without and with ``as_ms``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"datetime": ["1970-01-01 00:00:01"]}), eager_only=True)
    >>> _timestamps_and_ms(df, "datetime")[1].to_pylist()
    [1000]
    """
    timestamps = _timestamp_arrow(df, datetime_col)
    times_ms = _epoch_ms(timestamps)
    if times_ms is None:
        times_ms = _timestamp_arrow(df, datetime_col, as_ms=True)
    return timestamps, times_ms


def _timestamp_arrow(df: nw.DataFrame, datetime_col: str, *, as_ms: bool = False) -> pa.Array | pa.ChunkedArray:
    """Return a datetime column as an Arrow array, ready for a Rust kernel.

    1. Parses the column first when it does not have a datetime dtype (for example strings).
    2. With ``as_ms=False``, returns the Arrow timestamps as they are, keeping their unit and time zone.
    3. With ``as_ms=True``, returns ``Int64`` Unix milliseconds. A null datetime becomes
       ``NULL_I64`` rather than a null: a NumPy-backed pandas int64 column cannot hold one. The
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
    _require_column(df.columns, datetime_col)
    if not isinstance(df.schema[datetime_col], nw.Datetime):
        df = _with_datetime_column(df, datetime_col)
    if not as_ms:
        return _as_arrow(df.get_column(datetime_col))
    if df.schema[datetime_col].time_unit in _TICKS_PER_MS:
        converted = _epoch_ms(_as_arrow(df.get_column(datetime_col)))
        if converted is not None:
            return converted
    milliseconds = nw.col(datetime_col).dt.timestamp("ms").fill_null(NULL_I64).cast(nw.Int64)
    return _as_arrow(df.select(milliseconds).get_column(datetime_col))


def _timestamps_ms_to_datetime_ns(values: ColumnLike) -> np.ndarray:
    """Convert milliseconds since the epoch to a naive ``datetime64[ns]`` NumPy array.

    The inverse of ``_timestamp_arrow(..., as_ms=True)``, used to rebuild a datetime column from kernel output.
    """
    values = _as_arrow(values)
    if hasattr(values, "to_numpy"):
        try:
            values = values.to_numpy(zero_copy_only=False)
        except TypeError:
            values = values.to_numpy()
    return (np.asarray(values, dtype="int64") * 1_000_000).astype("int64").view("datetime64[ns]")


def _clock_field(
    local: nw.DataFrame, datetime_col: str, period_ms: int, offset: int, cycle: int, name: str
) -> nw.Series | None:
    """Return where each local time falls in a repeating cycle, computed on the thread pool.

    Parameters
    ----------
    local : narwhals.DataFrame
        Dataframe whose datetime column has no time zone.
    datetime_col : str
        Name of the datetime column.
    period_ms : int
        Length of one step of the cycle, in milliseconds.
    offset : int
        Steps of the cycle already past at the start of 1970.
    cycle : int
        Steps in the cycle.
    name : str
        Name of the result.

    Returns
    -------
    narwhals.Series or None
        ``Float64`` steps from 0, null where the datetime is null; None when the column cannot be read as ticks.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"t": pd.to_datetime(["1969-12-31 23:00"])}), eager_only=True)
    >>> _clock_field(df, "t", 3_600_000, 0, 24, "hour").to_list()
    [23.0]
    """
    dtype = local.schema[datetime_col]
    if not isinstance(dtype, nw.Datetime) or dtype.time_unit not in _TICKS_PER_MS:
        return None
    timestamps = _as_arrow(local.get_column(datetime_col))
    if not (isinstance(timestamps, pa.Array) and pa.types.is_timestamp(timestamps.type)):
        return None
    from fastmob._core import clock_field

    period = period_ms * _TICKS_PER_MS[timestamps.type.unit]
    steps = pa.array(clock_field(timestamps.view(pa.int64()), period, offset, cycle))
    if local.implementation.is_pandas_like():
        steps = steps.to_numpy(zero_copy_only=False)
    return nw.new_series(name, steps, nw.Float64, backend=local.implementation)


def _iso_weekday(df: nw.DataFrame, datetime_col: str) -> nw.Series:
    """Return the local weekday of each datetime, from Monday as 1.

    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"t": ["1970-01-01", "1969-12-29"]}), eager_only=True)
    >>> _iso_weekday(df, "t").to_list()
    [4.0, 1.0]
    """
    local = _strip_time_zone(_with_datetime_column(df, datetime_col), datetime_col)
    # 1970-01-01 was a Thursday, the fourth day of its week.
    fast = _clock_field(local, datetime_col, MS_PER_DAY, 3, 7, "__weekday__")
    if fast is not None:
        return local.select((fast + 1).alias("__weekday__")).get_column("__weekday__")
    weekday = nw.col(datetime_col).dt.weekday().cast(nw.Float64)
    return local.select(weekday.alias("__weekday__")).get_column("__weekday__")


def _hour_of_day(df: nw.DataFrame, datetime_col: str) -> nw.Series:
    """Return the local clock hour (0-23) of each datetime, for time-of-day filters.

    1. Parses the column when needed and drops its time zone, keeping the clock time.
    2. Takes the hours since the epoch, ``ms // 3_600_000``, modulo 24.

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
    fast = _clock_field(local, datetime_col, 3_600_000, 0, 24, "__hour__")
    if fast is not None:
        return fast
    hours = nw.col(datetime_col).dt.timestamp("ms") // 3_600_000
    # pandas has no modulo for its pyarrow-backed integers, where `%` is written out (1.5x slower elsewhere).
    arrow_backed = df.implementation.is_pandas_like() and hasattr(
        local.get_column(datetime_col).to_native().dtype, "pyarrow_dtype"
    )
    hour = hours - hours // 24 * 24 if arrow_backed else hours % 24
    return local.select(hour.cast(nw.Float64).alias("__hour__")).get_column("__hour__")


def _rechunk_kernel_columns(nw_df: nw.DataFrame, columns: Iterable[str | None]) -> nw.DataFrame:
    """Consolidate the columns a Rust kernel will read into one chunk each.

    1. Return any backend but Polars unchanged.
    2. Find the named columns that have more than one chunk.
    3. Rechunk those in one frame-level call and put them back.

    Polars parses and sorts in parallel and leaves one chunk per split (641 straight out of ``read_csv``, 40 after a
    ``sort``), while the kernels take one contiguous slice, so every ``.to_arrow()`` call would consolidate the column
    again. Doing it once here is worth about 2x: four ``.to_arrow()`` calls on a 4M-row frame measured 17.7 ms, against
    8.9 ms for one ``rechunk`` of the same four columns, because Polars rechunks the columns of a frame concurrently.
    ``Series.rechunk()`` in a Python loop is serial and gains nothing (17.8 ms).

    Narwhals has no ``rechunk``, so this reaches the Polars frame directly. It only changes the memory layout.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        Dataframe about to be read by a kernel.
    columns : iterable of str or None
        Columns the kernel reads. None and unknown names are ignored.

    Returns
    -------
    narwhals.DataFrame
        The same data, with those columns in one chunk each.

    Examples
    --------
    >>> import narwhals as nw, polars as pl
    >>> chunked = pl.concat([pl.DataFrame({"lat": [1.0]}), pl.DataFrame({"lat": [2.0]})], rechunk=False)
    >>> df = nw.from_native(chunked, eager_only=True)
    >>> _rechunk_kernel_columns(df, ["lat"]).to_native()["lat"].n_chunks()
    1
    """
    if nw_df.implementation.value != "polars":
        return nw_df
    native = nw_df.to_native()
    wanted = [name for name in dict.fromkeys(columns) if name is not None and name in native.columns]
    chunked = [name for name in wanted if native[name].n_chunks() > 1]
    if not chunked:
        return nw_df
    # Selecting first keeps a wide frame from consolidating columns no kernel reads; splicing them back is metadata only.
    consolidated = native.select(chunked).rechunk()
    return nw.from_native(
        native.with_columns([consolidated[name] for name in chunked]),
        eager_only=True,
    )


def _column_attribute(source: object, name: str) -> str | None:
    """Return the column name a fastmob wrapper stores as ``name``, or None for anything else.

    A wrapper forwards unknown attributes to its dataframe, so only what the wrapper itself holds is read.

    >>> from fastmob.core.base import BaseDataFrame
    >>> wrapper = BaseDataFrame(None)
    >>> wrapper.lat_col = "y"
    >>> _column_attribute(wrapper, "lat_col"), _column_attribute(None, "lat_col")
    ('y', None)
    """
    from fastmob.core.base import BaseDataFrame

    if not isinstance(source, BaseDataFrame):
        return None
    value = vars(source).get(name)
    return value if isinstance(value, str) else None


@overload
def _detect_trajectory_columns(
    nw_df: nw.DataFrame,
    datetime_col: str | None = ...,
    lat_col: str | None = ...,
    lng_col: str | None = ...,
    uid_col: str | None = ...,
    *,
    cast_float_coordinates: Literal[False] = ...,
    source: object = ...,
    require_datetime: Literal[True] = ...,
) -> tuple[str, str, str, str | None]: ...


@overload
def _detect_trajectory_columns(
    nw_df: nw.DataFrame,
    datetime_col: str | None = ...,
    lat_col: str | None = ...,
    lng_col: str | None = ...,
    uid_col: str | None = ...,
    *,
    cast_float_coordinates: Literal[True],
    source: object = ...,
    require_datetime: Literal[True] = ...,
) -> tuple[nw.DataFrame, str, str, str, str | None]: ...


@overload
def _detect_trajectory_columns(
    nw_df: nw.DataFrame,
    datetime_col: str | None = ...,
    lat_col: str | None = ...,
    lng_col: str | None = ...,
    uid_col: str | None = ...,
    *,
    cast_float_coordinates: Literal[False] = ...,
    source: object = ...,
    require_datetime: Literal[False],
) -> tuple[str | None, str, str, str | None]: ...


@overload
def _detect_trajectory_columns(
    nw_df: nw.DataFrame,
    datetime_col: str | None = ...,
    lat_col: str | None = ...,
    lng_col: str | None = ...,
    uid_col: str | None = ...,
    *,
    cast_float_coordinates: Literal[True],
    source: object = ...,
    require_datetime: Literal[False],
) -> tuple[nw.DataFrame, str | None, str, str, str | None]: ...


def _detect_trajectory_columns(
    nw_df: nw.DataFrame,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    *,
    cast_float_coordinates: bool = False,
    source: object = None,
    require_datetime: bool = True,
) -> tuple[str | None, str, str, str | None] | tuple[nw.DataFrame, str | None, str, str, str | None]:
    """Resolve the datetime, latitude, longitude and user column names of a trajectory.

    1. Keep every name passed explicitly.
    2. Take the others from ``source`` when it is a fastmob wrapper, which knows its own column names, and pick what
       is still missing from the candidate lists in `fastmob.constants`.
    3. Raise if latitude or longitude is missing, or datetime when ``require_datetime``.
    4. With ``cast_float_coordinates``, cast the coordinates to ``Float64`` and rechunk the columns kernels read.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        Trajectory dataframe.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None. A frame without one is a single user.
    cast_float_coordinates : bool, optional
        Whether to cast the coordinates and return the dataframe along with the names.
    source : object, optional
        The object the caller was given; a fastmob wrapper supplies the column names not passed explicitly.
    require_datetime : bool, optional
        When False, a missing datetime column is not an error.

    Returns
    -------
    df : narwhals.DataFrame
        The cast dataframe. Only returned with ``cast_float_coordinates=True``.
    datetime_col : str or None
        Datetime column; None only with ``require_datetime=False``.
    lat_col : str
        Latitude column.
    lng_col : str
        Longitude column.
    uid_col : str or None
        User-ID column, or None.

    Raises
    ------
    ValueError
        When a required column cannot be found.

    Examples
    --------
    >>> import pandas as pd, narwhals as nw
    >>> df = pd.DataFrame({"datetime": [], "lat": [], "lng": [], "uid": []})
    >>> nw_df = nw.from_native(df, eager_only=True)
    >>> _detect_trajectory_columns(nw_df)
    ('datetime', 'lat', 'lng', 'uid')
    """
    columns = nw_df.columns
    datetime_col = datetime_col or _column_attribute(source, "datetime_col")
    lat_col = lat_col or _column_attribute(source, "lat_col")
    lng_col = lng_col or _column_attribute(source, "lng_col")
    uid_col = uid_col or _column_attribute(source, "uid_col")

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
        for name in (lat_col, lng_col):
            _require_column(columns, name)
        schema = nw_df.schema
        if schema[lat_col] != nw.Float64 or schema[lng_col] != nw.Float64:
            nw_df = nw_df.with_columns(
                nw.col(lat_col).cast(nw.Float64),
                nw.col(lng_col).cast(nw.Float64),
            )
        # A caller asking for the cast frame is about to hand these columns to a kernel.
        nw_df = _rechunk_kernel_columns(nw_df, (lat_col, lng_col, uid_col))
        return nw_df, datetime_col, lat_col, lng_col, uid_col

    return datetime_col, lat_col, lng_col, uid_col


def _prepare_trajectory(
    traj: IntoDataFrame | BaseDataFrame,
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
    from fastmob.utils._user_ranges import _already_sorted

    df = _from_native(unwrap_native(traj))
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col, source=traj
    )

    df = _plain_ids(_with_datetime_column(df, datetime_col), uid_col)
    df = _drop_null_datetimes(df, datetime_col)
    # pandas copies the whole frame to drop nothing.
    with_nulls = [column for column in (lat_col, lng_col) if df.get_column(column).null_count()]
    if with_nulls:
        df = df.drop_nulls(subset=with_nulls)
    # Sorting rows that are already in order moves nothing, and costs seconds in pandas.
    if sort and not _already_sorted(df, uid_col, datetime_col):
        df = _sort_keeping_ties(df, [uid_col, datetime_col] if uid_col else [datetime_col])
    elif sort and df.implementation.is_pandas_like():
        # The sort also gave the result its own memory: without a copy, writing into it would write into the input.
        df = _from_native(df.to_native().copy())
    df = df.with_columns(nw.col(lat_col).cast(nw.Float64), nw.col(lng_col).cast(nw.Float64))

    return df, datetime_col, lat_col, lng_col, uid_col


def _value_offsets_from_index_ranges(
    index_starts: ColumnLike,
    index_ends: ColumnLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn per-user row ranges into per-user slices of a flat array with one value per consecutive pair of rows.

    A user with ``n`` rows has ``n - 1`` values (jumps, waiting times), and a user with one row or none has zero.

    Parameters
    ----------
    index_starts : ColumnLike
        First row of each user's range.
    index_ends : ColumnLike
        Exclusive end row of each user's range.

    Returns
    -------
    value_starts : numpy.ndarray
        ``uint64`` start of each user's slice.
    value_ends : numpy.ndarray
        ``uint64`` exclusive end of each user's slice.

    Examples
    --------
    >>> starts, ends = _value_offsets_from_index_ranges([0, 3, 4], [3, 4, 6])
    >>> starts.tolist(), ends.tolist()
    ([0, 2, 2], [2, 2, 3])
    """
    starts = np.asarray(index_starts, dtype=np.uint64)
    ends = np.asarray(index_ends, dtype=np.uint64)
    lengths = np.maximum(ends - starts, 1) - 1
    value_ends = np.cumsum(lengths, dtype=np.uint64)
    value_starts = value_ends - lengths
    return value_starts, value_ends


def _grouped_arrow_values(
    starts: ColumnLike,
    ends: ColumnLike,
    values: ColumnLike,
    *,
    value_offsets: bool = False,
) -> pa.ListArray:
    """Group a flat values array into one list per user.

    1. Unless ``value_offsets``, convert row ranges to value slices with `_value_offsets_from_index_ranges`.
    2. Build the list array over ``values`` without copying them.

    Parameters
    ----------
    starts : ColumnLike
        Start of each user's range. With ``value_offsets``, each must equal the previous user's end.
    ends : ColumnLike
        Exclusive end of each user's range.
    values : ColumnLike
        The values of all users, one after another.
    value_offsets : bool, optional
        True when ``starts``/``ends`` already index ``values``; False when they are row ranges of the trajectory.

    Returns
    -------
    pyarrow.ListArray
        One list of values per user.

    Examples
    --------
    >>> _grouped_arrow_values([0, 3], [3, 5], [1.0, 2.0, 3.0]).to_pylist()
    [[1.0, 2.0], [3.0]]
    """
    if value_offsets:
        starts = np.asarray(starts, dtype=np.uint64)
        ends = np.asarray(ends, dtype=np.uint64)
    else:
        starts, ends = _value_offsets_from_index_ranges(starts, ends)
    # PyArrow's ListArray constructor takes int64 offsets; row and value offsets are otherwise UInt64.
    offsets = np.empty(len(starts) + 1, dtype=np.int64)
    offsets[:-1] = starts
    offsets[-1] = ends[-1] if len(ends) else 0
    return pa.ListArray.from_arrays(offsets, _as_arrow(values))
