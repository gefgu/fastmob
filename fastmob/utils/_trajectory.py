"""Trajectory column detection, normalization and preparation."""

from __future__ import annotations

from typing import Any

import narwhals as nw

from ._columns import (
    DATETIME_CANDIDATES,
    LAT_CANDIDATES,
    LNG_CANDIDATES,
    UID_CANDIDATES,
    _pick_existing_column,
)
from ._time import _with_datetime_column

_ROW_ORDER_COL = "__fastmob_row_order__"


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
        # Polars parses and sorts in parallel and leaves one chunk per split (641
        # straight out of `read_csv`), while the kernels take one contiguous slice, so
        # every `.to_arrow()` would consolidate the column again. Doing it once here is
        # roughly 2x faster (17.7ms vs 8.9ms for four columns of a 4M-row frame):
        # one frame-level `rechunk` consolidates columns concurrently, whereas
        # `Series.rechunk()` in a loop is serial. Only the columns the kernels read are
        # touched, and already-contiguous frames return untouched.
        # This is the one place in `fastmob/` that reaches past Narwhals to a specific
        # backend, because Narwhals has no `rechunk`. It is a memory-layout
        # normalization, not a computation: no result depends on which branch runs.
        if nw_df.implementation.value == "polars":
            native = nw_df.to_native()
            wanted = [
                name
                for name in dict.fromkeys((lat_col, lng_col, uid_col))
                if name is not None and name in native.columns
            ]
            chunked = [name for name in wanted if native[name].n_chunks() > 1]
            if chunked:
                consolidated = native.select(chunked).rechunk()
                nw_df = nw.from_native(
                    native.with_columns([consolidated[name] for name in chunked]),
                    eager_only=True,
                )
        return nw_df, datetime_col, lat_col, lng_col, uid_col

    return datetime_col, lat_col, lng_col, uid_col


def _trajectory_input(
    traj: Any,
    *,
    datetime_col: str | None,
    lat_col: str | None,
    lng_col: str | None,
    uid_col: str | None,
) -> tuple[nw.DataFrame, str, str, str, str | None]:
    """Normalize a TrajDataFrame or dataframe-like trajectory input."""
    native = getattr(traj, "df", traj)
    datetime_col = datetime_col or getattr(traj, "datetime_col", None)
    lat_col = lat_col or getattr(traj, "lat_col", None)
    lng_col = lng_col or getattr(traj, "lng_col", None)
    uid_col = uid_col or getattr(traj, "uid_col", None)
    df = nw.from_native(native, eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col
    )
    df = _with_datetime_column(df, datetime_col)
    if df.schema[lat_col] != nw.Float64 or df.schema[lng_col] != nw.Float64:
        df = df.with_columns(nw.col(lat_col).cast(nw.Float64), nw.col(lng_col).cast(nw.Float64))
    required = [datetime_col, lat_col, lng_col] + ([uid_col] if uid_col is not None else [])
    return df.drop_nulls(subset=required), datetime_col, lat_col, lng_col, uid_col


def _prepare_trajectory(
    nw_df: nw.DataFrame,
    *,
    datetime_col: str,
    lat_col: str,
    lng_col: str,
    uid_col: str | None = None,
    sort: bool = True,
    drop_nulls: bool = True,
) -> nw.DataFrame:
    """Optionally sort and cast a trajectory into a clean DataFrame.

    This is the standard preprocessing pipeline shared by all trajectory-based
    measures (jump lengths, radius of gyration, etc.).  It:

    1. Drops nulls in the required coordinate/datetime columns.
    2. Optionally sorts by ``[uid, datetime]`` (with a stable row-order
       tiebreaker) to ensure chronological order within each user.
    3. Casts lat/lng to ``Float64``.

    Parameters
    ----------
    nw_df:
        Narwhals trajectory dataframe.
    datetime_col
        Resolved column names. Use ``_detect_trajectory_columns`` before
        calling this function.
    lat_col
        Resolved column names. Use ``_detect_trajectory_columns`` before
        calling this function.
    lng_col
        Resolved column names. Use ``_detect_trajectory_columns`` before
        calling this function.
    uid_col
        Resolved column names. Use ``_detect_trajectory_columns`` before
        calling this function.
    sort:
        Whether to sort by user and datetime. When False, rows keep their
        input order after null rows are dropped.
    drop_nulls:
        Whether to drop rows with null datetime/lat/lng values before returning.

    Returns
    -------
    nw.DataFrame
        The cleaned Narwhals DataFrame.

    Examples
    --------
    >>> import pandas as pd, narwhals as nw
    >>> df = pd.DataFrame({
    ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
    ...     "lat": [0.0, 1.0, 2.0],
    ...     "lng": [0.0, 0.0, 0.0],
    ...     "uid": ["u1", "u1", "u1"],
    ... })
    >>> nw_df = nw.from_native(df, eager_only=True)
    >>> clean_df = _prepare_trajectory(nw_df, datetime_col="datetime", lat_col="lat", lng_col="lng", uid_col="uid")
    """
    if sort:
        nw_df = nw_df.with_row_index(_ROW_ORDER_COL)

    nw_df = _with_datetime_column(nw_df, datetime_col)

    if drop_nulls:
        nw_df = nw_df.drop_nulls(subset=[datetime_col, lat_col, lng_col])
    if sort:
        sort_cols = [uid_col, datetime_col, _ROW_ORDER_COL] if uid_col else [datetime_col, _ROW_ORDER_COL]
        nw_df = nw_df.sort(*sort_cols)

    nw_df = nw_df.with_columns(
        nw.col(lat_col).cast(nw.Float64),
        nw.col(lng_col).cast(nw.Float64),
    )
    if sort:
        nw_df = nw_df.drop(_ROW_ORDER_COL)

    return nw_df
