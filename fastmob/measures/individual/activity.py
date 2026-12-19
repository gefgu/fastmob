"""Activity transition matrix measure."""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from typing import Any

import narwhals as nw
import numpy as np

from fastmob._core import (
    activity_counts,
    activity_transition_counts,
    daily_activity_percentages,
)
from fastmob.utils._arrow import _as_arrow
from fastmob.utils._columns import (
    ACTIVITY_CANDIDATES,
    DAY_CANDIDATES,
    TIMESTAMP_CANDIDATES,
    USER_ID_CANDIDATES,
    _pick_existing_column,
)
from fastmob.utils._grouping import _build_indexed_user_ranges, _factorize_arrow_values, _uint32_series

_WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday"}
_WEEKENDS = {"saturday", "sunday"}
_END_TIMESTAMP_CANDIDATES = ["end_timestamp", "leaving_datetime", "end_time", "stop_timestamp"]


def _allowed_days(day_filter: str | None) -> set[str] | None:
    if day_filter == "weekdays":
        return _WEEKDAYS
    if day_filter == "weekends":
        return _WEEKENDS
    return None


def _apply_day_filter(
    df: nw.DataFrame,
    day_col: str | None,
    day_filter: str | None,
) -> nw.DataFrame:
    allowed_days = _allowed_days(day_filter)
    if allowed_days is None:
        return df
    if day_col is None:
        raise ValueError(
            "day_col could not be auto-detected and is required when day_filter is set. "
            f"Tried: {DAY_CANDIDATES}. Available columns: {df.columns}"
        )
    days = df.get_column(day_col).to_list()
    keep = [str(day).lower() in allowed_days for day in days]
    return (
        df.with_columns(nw.new_series("__fastmob_keep__", keep, backend=df.implementation))
        .filter(nw.col("__fastmob_keep__"))
        .drop("__fastmob_keep__")
    )


def _with_activity_fallback(
    df: nw.DataFrame,
    activity_col: str | None,
    unknown_label: str,
) -> tuple[nw.DataFrame, str]:
    if activity_col is None or activity_col not in df.columns:
        warnings.warn(
            f"activity column could not be found; using {unknown_label!r} for all visits",
            UserWarning,
            stacklevel=2,
        )
        fallback_col = "__fastmob_activity__"
        values = [unknown_label] * len(df)
        return df.with_columns(nw.new_series(fallback_col, values, backend=df.implementation)), fallback_col

    if df.get_column(activity_col).is_null().any():
        warnings.warn(
            f"null activity values found; replacing them with {unknown_label!r}",
            UserWarning,
            stacklevel=2,
        )
        df = df.with_columns(nw.col(activity_col).fill_null(unknown_label))
    return df, activity_col


def _resolve_start_column(columns: list[str], start_time_col: str | None) -> str | None:
    if start_time_col is not None:
        return start_time_col
    return _pick_existing_column(columns, TIMESTAMP_CANDIDATES)


def _resolve_end_column(columns: list[str], end_time_col: str | None) -> str | None:
    if end_time_col is not None:
        return end_time_col
    return _pick_existing_column(columns, _END_TIMESTAMP_CANDIDATES)


def _factorize_activities(df: nw.DataFrame, activity_col: str) -> tuple[list[Any], nw.Series]:
    import pyarrow.compute as pc

    values = df.get_column(activity_col).to_arrow()
    codes, representatives = _factorize_arrow_values(values, sort=True)
    categories = pc.take(values, representatives).to_pylist()
    return categories, _uint32_series(df, codes)


def _kernel_result(values: Any) -> np.ndarray:
    return np.asarray(_as_arrow(values))


def _activity_counts(codes: nw.Series, n_activities: int) -> np.ndarray:
    return _kernel_result(activity_counts(codes.to_arrow(), n_activities)).astype(np.uint64, copy=False)


def visit_purpose_distribution(
    visits: Any,
    activity_col: str | None = None,
    normalize: bool = True,
    day_col: str | None = None,
    day_filter: str | None = None,
    unknown_label: str = "UNKNOWN",
) -> Any:
    """Compute visit-purpose counts and percentages.

    Missing activity columns and null activity values are recoverable: the
    affected visits are labelled with ``unknown_label`` and a warning is emitted.
    """
    nw_df = nw.from_native(visits, eager_only=True)

    if activity_col is None:
        activity_col = _pick_existing_column(nw_df.columns, ACTIVITY_CANDIDATES)
    if day_col is None:
        day_col = _pick_existing_column(nw_df.columns, DAY_CANDIDATES)

    work_cols = []
    if activity_col:
        work_cols.append(activity_col)
    if day_col and _allowed_days(day_filter) is not None:
        work_cols.append(day_col)
    work_cols = list(dict.fromkeys(work_cols))

    if work_cols:
        df = nw_df.select(work_cols)
    elif nw_df.columns:
        df = nw_df.select([nw_df.columns[0]])
    else:
        df = nw_df.select([])
    df = _apply_day_filter(df, day_col, day_filter)
    df, resolved_activity_col = _with_activity_fallback(df, activity_col, unknown_label)

    categories, codes = _factorize_activities(df, resolved_activity_col)
    category_counts = _activity_counts(codes, len(categories))
    order = sorted(range(len(categories)), key=lambda index: (-int(category_counts[index]), str(categories[index])))
    labels = [categories[index] for index in order]
    counts = [int(category_counts[index]) for index in order]
    total = sum(counts)
    percentages = [(count / total) * 100.0 if normalize and total else float(count) for count in counts]

    output = {
        "activity": labels,
        "count": counts,
        "percentage": percentages,
    }
    return nw.from_dict(output, backend=nw_df.implementation).to_native()


def daily_activity_distribution(
    visits: Any,
    activity_col: str | None = None,
    start_time_col: str | None = None,
    end_time_col: str | None = None,
    bin_size_minutes: int = 10,
    day_col: str | None = None,
    day_filter: str | None = None,
    unknown_label: str = "UNKNOWN",
) -> tuple[np.ndarray, list[Any], int]:
    """Return how activity purposes are spread over the hours of the day.

    Each visit is spread over fixed time bins between its start and end times. For every bin the result is the
    percentage of the activity observed in that bin that falls in each purpose (the purposes of one bin sum to
    100).

    Parameters
    ----------
    visits : dataframe
        Visits with an activity (purpose) column and start and end timestamps.
    activity_col : str, optional
        Column names; auto-detected when ``None``.
    start_time_col : str, optional
        Column names; auto-detected when ``None``.
    end_time_col : str, optional
        Column names; auto-detected when ``None``.
    bin_size_minutes : int, optional
        Width of the time bins in minutes. Default 10.
    day_col : optional
        Restrict the computation to the visits of one day-of-week value.
    day_filter : optional
        Restrict the computation to the visits of one day-of-week value.

    Returns
    -------
    tuple
        ``(matrix, activities, bins)``: ``matrix`` has one row per purpose and one column per time bin, in
        percent; ``activities`` lists the purposes (the rows); ``bins`` is the number of bins in a day.
    """
    if bin_size_minutes <= 0 or 1440 % bin_size_minutes != 0:
        raise ValueError("bin_size_minutes must be a positive divisor of 1440")

    nw_df = nw.from_native(visits, eager_only=True)
    if activity_col is None:
        activity_col = _pick_existing_column(nw_df.columns, ACTIVITY_CANDIDATES)
    if day_col is None:
        day_col = _pick_existing_column(nw_df.columns, DAY_CANDIDATES)
    start_time_col = _resolve_start_column(nw_df.columns, start_time_col)
    end_time_col = _resolve_end_column(nw_df.columns, end_time_col)
    if start_time_col is None or start_time_col not in nw_df.columns:
        raise ValueError(
            "start_time_col could not be auto-detected. "
            f"Tried: {TIMESTAMP_CANDIDATES}. Available columns: {nw_df.columns}"
        )

    work_cols = [start_time_col]
    if activity_col:
        work_cols.append(activity_col)
    if end_time_col:
        work_cols.append(end_time_col)
    if day_col and _allowed_days(day_filter) is not None:
        work_cols.append(day_col)
    work_cols = list(dict.fromkeys(work_cols))

    df = nw_df.select(work_cols)
    df = _apply_day_filter(df, day_col, day_filter)
    df, resolved_activity_col = _with_activity_fallback(df, activity_col, unknown_label)

    categories, codes = _factorize_activities(df, resolved_activity_col)
    n_bins = 1440 // bin_size_minutes
    start_minutes, valid_rows = _minute_of_day_and_validity(df, start_time_col, default_minute=0)
    if end_time_col and end_time_col in df.columns:
        end_minutes, _ = _minute_of_day_and_validity(df, end_time_col, default_minute=1439)
    else:
        end_minutes = np.full(len(df), 1439, dtype=np.int64)

    start_series = nw.new_series("start_minutes", start_minutes, dtype=nw.Int64, backend=df.implementation)
    end_series = nw.new_series("end_minutes", end_minutes, dtype=nw.Int64, backend=df.implementation)
    valid_series = nw.new_series("valid_rows", valid_rows, dtype=nw.Boolean, backend=df.implementation)
    flat = _kernel_result(
        daily_activity_percentages(
            codes.to_arrow(),
            start_series.to_arrow(),
            end_series.to_arrow(),
            valid_series.to_arrow(),
            len(categories),
            bin_size_minutes,
        )
    )
    activity_matrix_pct = np.asarray(flat, dtype=float).reshape(len(categories), n_bins)

    return activity_matrix_pct, categories, n_bins


def _minute_of_day_and_validity(df: nw.DataFrame, column: str, default_minute: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (minute-of-day, is_valid) arrays for a timestamp column.

    Unparseable/null timestamps get ``default_minute`` and are marked invalid,
    mirroring ``pandas.to_datetime(..., errors="coerce")`` without depending on
    pandas: cast to a Narwhals datetime dtype (falling back to a permissive
    string parse), then treat nulls left after that cast as invalid.
    """
    try:
        parsed = df.with_columns(nw.col(column).cast(nw.Datetime))
    except Exception:  # noqa: BLE001
        parsed = df.with_columns(nw.col(column).str.to_datetime())

    dtype = parsed.schema[column]
    time_zone = dtype.time_zone if isinstance(dtype, nw.Datetime) else None
    sentinel = datetime(1970, 1, 1, tzinfo=timezone.utc if time_zone else None)

    series = parsed.get_column(column)
    valid = ~np.asarray(series.is_null().to_list(), dtype=bool)
    filled_series = parsed.with_columns(nw.col(column).fill_null(sentinel)).get_column(column)
    hours = np.asarray(filled_series.dt.hour().to_list(), dtype=np.int64)
    minutes = np.asarray(filled_series.dt.minute().to_list(), dtype=np.int64)
    minute_of_day = np.where(valid, hours * 60 + minutes, default_minute).astype(np.int64)
    return minute_of_day, valid


def activity_transition_matrix(
    visits: Any,
    activity_col: str | None = None,
    user_id_col: str | None = None,
    timestamp_col: str | None = None,
    day_col: str | None = None,
    day_filter: str | None = None,
    unknown_label: str = "UNKNOWN",
) -> Any:
    """Compute the activity transition matrix for a visits DataFrame.

    Counts how often each activity-type transition (from -> to) occurs across
    all users, then normalises to percentages. Returns a DataFrame with an
    ``activity`` label column plus one column per target activity.

    Parameters
    ----------
    visits : dataframe
        A DataFrame (any Narwhals-compatible backend) with at least an activity
        column and, optionally, a user-ID and timestamp column.
    activity_col : str or None, optional
        Column name for the activity/purpose type. Auto-detected if None.
    user_id_col : str or None, optional
        Column name for the user ID. Auto-detected if None.
    timestamp_col : str or None, optional
        Column name for the visit timestamp used for sorting. Auto-detected if
        None (rows are used in their current order when no timestamp is found).
    day_col : str or None, optional
        Column name for the day-of-week string. Auto-detected if None.
    day_filter : str or None, optional
        One of ``None`` (all days), ``"weekdays"`` (Mon–Fri only), or
        ``"weekends"`` (Sat–Sun only). When not None, ``day_col`` must be
        resolvable.

    Returns
    -------
    DataFrame
        Transition matrix as percentages, in the same backend as ``visits``,
        with an ``activity`` label column plus one column per target activity.

    Raises
    ------
    ValueError
        When ``day_filter`` is requested but no day-of-week column can be found.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import activity_transition_matrix
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u2", "u2", "u2"],
    ...         "start_timestamp": pd.to_datetime(
    ...             [
    ...                 "2020-01-01 08:00",
    ...                 "2020-01-01 09:00",
    ...                 "2020-01-01 18:00",
    ...                 "2020-01-01 07:30",
    ...                 "2020-01-01 12:00",
    ...                 "2020-01-01 19:00",
    ...             ]
    ...         ),
    ...         "purpose": ["HOME", "WORK", "HOME", "HOME", "SHOP", "HOME"],
    ...     }
    ... )
    >>> result = activity_transition_matrix(visits)
    >>> print(result.set_index("activity").round(1).to_string())
              HOME  SHOP  WORK
    activity
    HOME       0.0  25.0  25.0
    SHOP      25.0   0.0   0.0
    WORK      25.0   0.0   0.0
    """
    nw_df = nw.from_native(visits, eager_only=True)

    if activity_col is None:
        activity_col = _pick_existing_column(nw_df.columns, ACTIVITY_CANDIDATES)
    if user_id_col is None:
        user_id_col = _pick_existing_column(nw_df.columns, USER_ID_CANDIDATES)
    if timestamp_col is None:
        timestamp_col = _pick_existing_column(nw_df.columns, TIMESTAMP_CANDIDATES)
    if day_col is None:
        day_col = _pick_existing_column(nw_df.columns, DAY_CANDIDATES)

    work_cols = [activity_col] if activity_col else []
    if user_id_col:
        work_cols.append(user_id_col)
    if timestamp_col:
        work_cols.append(timestamp_col)
    if day_col and _allowed_days(day_filter) is not None:
        work_cols.append(day_col)
    work_cols = list(dict.fromkeys(work_cols))

    if work_cols:
        df = nw_df.select(work_cols)
    elif nw_df.columns:
        df = nw_df.select([nw_df.columns[0]])
    else:
        df = nw_df.select([])
    df = _apply_day_filter(df, day_col, day_filter)
    df, activity_col = _with_activity_fallback(df, activity_col, unknown_label)

    sort_cols = []
    if user_id_col:
        sort_cols.append(user_id_col)
    if timestamp_col:
        sort_cols.append(timestamp_col)
    if sort_cols:
        df = df.sort(sort_cols)

    if len(df) == 0 or activity_col is None:
        return nw.from_dict({"activity": []}, backend=nw_df.implementation).to_native()

    activities, codes = _factorize_activities(df, activity_col)
    n_activities = len(activities)
    _, indices, ends = _build_indexed_user_ranges(
        len(df),
        df.get_column(user_id_col).to_arrow() if user_id_col is not None else None,
    )
    flat_counts = _kernel_result(activity_transition_counts(codes.to_arrow(), indices, ends, n_activities))
    transition_matrix = np.asarray(flat_counts, dtype=float).reshape(n_activities, n_activities)
    total = transition_matrix.sum()
    if total > 0:
        transition_matrix = (transition_matrix / total) * 100.0

    output: dict[str, list[Any]] = {"activity": activities}
    for idx, activity in enumerate(activities):
        output[str(activity)] = transition_matrix[:, idx].tolist()
    return nw.from_dict(output, backend=nw_df.implementation).to_native()
