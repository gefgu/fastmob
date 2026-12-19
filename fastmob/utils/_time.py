"""Datetime normalization and timestamp extraction helpers."""

from __future__ import annotations

from typing import Any

import narwhals as nw
import numpy as np
import pyarrow as pa

from ._arrow import _as_arrow

# Bucket length for `dt.truncate`, keyed by the calendar unit callers name ("hour", "day", ...).
TEMPORAL_TRUNCATE_UNITS: dict[str, str] = {
    "hour": "1h",
    "day": "1d",
    "week": "1w",
    "month": "1mo",
    "year": "1y",
}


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


def _extract_timestamps(df: nw.DataFrame, datetime_col: str) -> nw.Series:
    """Return Int64 Unix milliseconds from a Narwhals datetime column.

    Rust kernels take millisecond ``i64`` timestamps directly; a kernel that
    strictly needs elapsed seconds derives them from milliseconds itself
    rather than Python doing that conversion.

    A null datetime row becomes ``i64::MIN`` rather than a
    null Int64 cell: plain (non-nullable) pandas/NumPy int64 cannot represent
    a null at all -- unlike Polars/Arrow's nullable Int64 -- so every backend
    needs a concrete placeholder here (mirrors ``_build_bucket_ids``'s own
    ``fill_null(0)``). The Rust ms->seconds conversion
    (`run_indexed_timed_coordinate_arrow_ms` et al.) maps this sentinel back
    to ``f64::NAN``, so the existing `is_finite()` null-row exclusion
    downstream is unaffected.
    """
    null_sentinel = -(2**63)  # i64::MIN; never a real Unix-ms timestamp
    try:
        values = nw.col(datetime_col).dt.timestamp("ms")
        return df.with_columns(
            values.fill_null(null_sentinel).cast(nw.Int64).alias("__fastmob_timestamp__")
        ).get_column("__fastmob_timestamp__")
    except TypeError:
        normalized = _with_datetime_column(df, datetime_col)
        values = nw.col(datetime_col).dt.timestamp("ms")
        return normalized.with_columns(
            values.fill_null(null_sentinel).cast(nw.Int64).alias("__fastmob_timestamp__")
        ).get_column("__fastmob_timestamp__")


def _extract_timestamp_arrow(df: nw.DataFrame, datetime_col: str) -> pa.Array | pa.ChunkedArray:
    """Return the native Arrow timestamp column without changing its unit."""
    if not isinstance(df.schema[datetime_col], nw.Datetime):
        df = _with_datetime_column(df, datetime_col)
    try:
        return _as_arrow(df.get_column(datetime_col).to_arrow())
    except (TypeError, pa.ArrowInvalid, pa.ArrowNotImplementedError):
        normalized = _with_datetime_column(df, datetime_col)
        return _as_arrow(normalized.get_column(datetime_col).to_arrow())


def _timestamps_ms_to_datetime_ns(values: Any) -> np.ndarray:
    """Convert flat milliseconds-since-epoch values (NumPy or Arrow) to a naive ``datetime64[ns]`` NumPy array.

    Inverse of `_extract_timestamps`, shared by every measure that reconstructs a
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


def _extract_hours(df: nw.DataFrame, datetime_col: str) -> tuple[nw.DataFrame, nw.Series]:
    """Add and return an ``__hour__`` Float64 column derived from datetime.

    Computed via a millisecond-epoch cast plus integer arithmetic
    (``(ms // 3_600_000) % 24``) instead of the ``.dt.hour()`` accessor:
    pandas' tz-aware ``.dt.hour`` goes through a per-element localization
    path that is far slower than ``.dt.timestamp("ms")`` on the same
    column (profiled at ~74ms vs ~38ms combined on a 4M-row tz-aware
    Brightkite column -- roughly 2x), for an identical wall-clock hour.
    Timezone metadata must be stripped first (keeping the wall-clock value,
    via ``_strip_time_zone``): ``.dt.timestamp()`` reports the true UTC
    instant for tz-aware values, not the localized wall-clock time
    ``.dt.hour()`` reports, so computing straight from the tz-aware column
    would silently shift every hour bucket by the zone's UTC offset.
    """
    df = _with_datetime_column(df, datetime_col)
    naive = _strip_time_zone(df, datetime_col)
    hour_values = naive.with_columns(
        (nw.col(datetime_col).dt.timestamp("ms") // 3_600_000 % 24).cast(nw.Float64).alias("__hour__")
    ).get_column("__hour__")
    df = df.with_columns(hour_values)
    return df, df.get_column("__hour__")
