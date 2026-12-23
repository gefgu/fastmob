"""Measures of what people do: activity counts, hour-of-day profile and transitions."""

from __future__ import annotations

import warnings
from typing import Any, Literal, NamedTuple

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrame

from fastmob._core import (
    activity_counts,
    activity_transition_counts,
    daily_activity_percentages,
)
from fastmob.constants import (
    ACTIVITY_CANDIDATES,
    DAY_CANDIDATES,
    NULL_I64,
    TIMESTAMP_CANDIDATES,
    USER_ID_CANDIDATES,
)
from fastmob.utils._common import (
    _as_arrow,
    _drop_null_datetimes,
    _factorize_arrow_values,
    _pick_existing_column,
    _plain_ids,
    _strip_time_zone,
    _with_datetime_column,
)
from fastmob.utils._local_time import _epoch_us, _split_at_clock_changes
from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

# Day names, lower-cased, that each `day_filter` value keeps.
_US_PER_DAY = 86_400_000_000
# Temporary column that keeps the rows of a stay split at a clock change together.
_STAY_ROW = "__stay__"

_DAY_FILTERS = {
    "weekdays": {"monday", "tuesday", "wednesday", "thursday", "friday"},
    "weekends": {"saturday", "sunday"},
}
# Wider than `fastmob.constants.END_TIMESTAMP_CANDIDATES`: departure-style names count here too.
_END_TIMESTAMP_CANDIDATES = ["end_timestamp", "leaving_datetime", "end_time", "stop_timestamp"]


class DailyActivityDistribution(NamedTuple):
    """Result of `daily_activity_distribution`."""

    matrix: np.ndarray
    """Percentages, one row per activity and one column per time bin."""
    activities: list[Any]
    """Activity of each matrix row."""
    n_bins: int
    """Number of time bins in a day."""


def _select_visit_columns(
    df: nw.DataFrame,
    columns: list[str | None],
    *,
    day_col: str | None,
    day_filter: str | None,
) -> nw.DataFrame:
    """Keep the columns an activity measure reads, and the rows on the requested days.

    1. Selects the named ``columns``, plus ``day_col`` when ``day_filter`` needs it. When none is
       named, keeps the first column so the number of visits is not lost.
    2. With ``day_filter`` ``"weekdays"`` or ``"weekends"``, keeps the rows whose day name
       (case-insensitive) belongs to it. None keeps every row.

    Parameters
    ----------
    df : narwhals.DataFrame
        Visits.
    columns : list of str or None
        Column names to keep; None entries are ignored.
    day_col : str or None
        Column of day-of-week names.
    day_filter : str or None
        ``"weekdays"``, ``"weekends"`` or None.

    Returns
    -------
    narwhals.DataFrame
        The selected rows and columns.

    Raises
    ------
    ValueError
        When ``day_filter`` is unknown, or requested without a day column.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"purpose": ["A", "B"], "day": ["Monday", "Sunday"]}), eager_only=True)
    >>> _select_visit_columns(df, ["purpose"], day_col="day", day_filter="weekends").rows()
    [('B', 'Sunday')]
    """
    if day_filter is not None and day_filter not in _DAY_FILTERS:
        raise ValueError(f"day_filter must be one of {list(_DAY_FILTERS)} or None, got {day_filter!r}")
    allowed_days = _DAY_FILTERS.get(day_filter)
    wanted = [*columns, day_col if allowed_days else None]
    names = list(dict.fromkeys(name for name in wanted if name)) or df.columns[:1]
    selected = df.select(names)

    if allowed_days is None:
        return selected
    if day_col is None:
        raise ValueError(
            "day_col could not be auto-detected and is required when day_filter is set. "
            f"Tried: {DAY_CANDIDATES}. Available columns: {df.columns}"
        )
    keep = [str(day).lower() in allowed_days for day in selected.get_column(day_col).to_list()]
    return (
        selected.with_columns(nw.new_series("__fastmob_keep__", keep, backend=selected.implementation))
        .filter(nw.col("__fastmob_keep__"))
        .drop("__fastmob_keep__")
    )


def _with_activity_fallback(
    df: nw.DataFrame,
    activity_col: str | None,
    unknown_label: str,
) -> tuple[nw.DataFrame, str]:
    """Return ``df`` with a complete activity column, warning when ``unknown_label`` had to be used.

    1. Without an activity column, adds one holding ``unknown_label`` in every row.
    2. Otherwise replaces null activities with ``unknown_label``.

    Parameters
    ----------
    df : narwhals.DataFrame
        Visits.
    activity_col : str or None
        Activity column, or None when there is none.
    unknown_label : str
        Label for visits without an activity.

    Returns
    -------
    df : narwhals.DataFrame
        The completed visits.
    activity_col : str
        Name of the activity column to read.

    Warns
    -----
    UserWarning
        When the column is missing or has nulls.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"purpose": ["HOME"]}), eager_only=True)
    >>> _with_activity_fallback(df, "purpose", "UNKNOWN")[1]
    'purpose'
    """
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


def visit_purpose_distribution(
    visits: IntoDataFrame,
    activity_col: str | None = None,
    normalize: bool = True,
    day_col: str | None = None,
    day_filter: Literal["weekdays", "weekends"] | None = None,
    unknown_label: str = "UNKNOWN",
) -> IntoDataFrame:
    """Compute visit-purpose counts and percentages.

    1. Resolves the columns, keeps the requested days and labels missing activities.
    2. Encodes the activities as integers and counts each one in Rust (``activity_counts``).
    3. Orders the activities by count, most frequent first (ties by name).

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    activity_col : str, optional
        Activity or purpose column; auto-detected when None.
    normalize : bool, optional
        When True (default), ``"percentage"`` is the share of all visits in percent. When False,
        it repeats the count as a float.
    day_col : str, optional
        Day-of-week name column; auto-detected when None.
    day_filter : {"weekdays", "weekends"}, optional
        Keep only Monday to Friday, or Saturday and Sunday. Default None keeps every day.
    unknown_label : str, optional
        Label for visits without an activity; using it emits a ``UserWarning``.

    Returns
    -------
    dataframe
        One row per activity with columns ``["activity", "count", "percentage"]``, in the
        input's backend.

    Raises
    ------
    ValueError
        When ``day_filter`` is requested but no day-of-week column can be found.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import visit_purpose_distribution
    >>> visits = pd.DataFrame({"purpose": ["HOME", "WORK", "HOME", "HOME"]})
    >>> print(visit_purpose_distribution(visits).to_string(index=False))
    activity  count  percentage
        HOME      3        75.0
        WORK      1        25.0
    """
    nw_df = nw.from_native(visits, eager_only=True)

    if activity_col is None:
        activity_col = _pick_existing_column(nw_df.columns, ACTIVITY_CANDIDATES)
    if day_col is None:
        day_col = _pick_existing_column(nw_df.columns, DAY_CANDIDATES)

    df = _select_visit_columns(nw_df, [activity_col], day_col=day_col, day_filter=day_filter)
    df, activity_col = _with_activity_fallback(df, activity_col, unknown_label)

    codes, labels = _factorize_arrow_values(df.get_column(activity_col), sort=True)
    categories = labels.to_pylist()
    category_counts = np.asarray(_as_arrow(activity_counts(codes, len(categories))))
    order = sorted(range(len(categories)), key=lambda index: (-int(category_counts[index]), str(categories[index])))
    activities = [categories[index] for index in order]
    counts = [int(category_counts[index]) for index in order]
    total = sum(counts)
    percentages = [(count / total) * 100.0 if normalize and total else float(count) for count in counts]

    output = {
        "activity": activities,
        "count": counts,
        "percentage": percentages,
    }
    return nw.from_dict(output, backend=nw_df.implementation).to_native()


def daily_activity_distribution(
    visits: IntoDataFrame,
    activity_col: str | None = None,
    start_time_col: str | None = None,
    end_time_col: str | None = None,
    bin_size_minutes: int = 10,
    day_col: str | None = None,
    day_filter: Literal["weekdays", "weekends"] | None = None,
    unknown_label: str = "UNKNOWN",
) -> DailyActivityDistribution:
    """Return how activity purposes are spread over the hours of the day.

    Each visit is spread over fixed time bins between its start and end times. For every bin the
    result is the percentage of the activity observed in that bin that falls in each purpose.

    1. Resolves the columns, keeps the requested days and labels missing activities.
    2. Reads each start and end as a minute of the day. Visits with a null start are skipped; a
       missing end means the end of the day (minute 1439).
    3. In Rust (``daily_activity_percentages``), counts each visit in every bin from its start to
       its end, both included, wrapping past midnight when the end is earlier than the start.

    Parameters
    ----------
    visits : dataframe
        Visits with an activity (purpose) column and start and end timestamps.
    activity_col : str, optional
        Activity or purpose column; auto-detected when None.
    start_time_col : str, optional
        Visit start column; auto-detected when None.
    end_time_col : str, optional
        Visit end column; auto-detected when None.
    bin_size_minutes : int, optional
        Width of the time bins in minutes, a divisor of 1440. Default 10.
    day_col : str, optional
        Day-of-week name column; auto-detected when None.
    day_filter : {"weekdays", "weekends"}, optional
        Keep only Monday to Friday, or Saturday and Sunday. Default None keeps every day.
    unknown_label : str, optional
        Label for visits without an activity; using it emits a ``UserWarning``.

    Returns
    -------
    DailyActivityDistribution
        A ``(matrix, activities, n_bins)`` named tuple: ``matrix`` has one row per activity and
        one column per time bin, in percent, so each column sums to 100 (NaN in bins without any
        visit); ``activities`` names the rows.

    Raises
    ------
    ValueError
        When ``bin_size_minutes`` is not a divisor of 1440, no start column is found, or
        ``day_filter`` is requested without a day column.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import daily_activity_distribution
    >>> visits = pd.DataFrame({
    ...     "purpose": ["HOME", "WORK", "HOME"],
    ...     "start_timestamp": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 13:00", "2020-01-01 18:00"]),
    ...     "end_timestamp": pd.to_datetime(["2020-01-01 11:00", "2020-01-01 17:00", "2020-01-01 23:00"]),
    ... })
    >>> matrix, activities, n_bins = daily_activity_distribution(visits, bin_size_minutes=720)
    >>> activities, n_bins, matrix.tolist()
    (['HOME', 'WORK'], 2, [[100.0, 50.0], [0.0, 50.0]])
    """
    if bin_size_minutes <= 0 or 1440 % bin_size_minutes != 0:
        raise ValueError("bin_size_minutes must be a positive divisor of 1440")

    nw_df = nw.from_native(visits, eager_only=True)
    if activity_col is None:
        activity_col = _pick_existing_column(nw_df.columns, ACTIVITY_CANDIDATES)
    if day_col is None:
        day_col = _pick_existing_column(nw_df.columns, DAY_CANDIDATES)
    start_time_col = start_time_col or _pick_existing_column(nw_df.columns, TIMESTAMP_CANDIDATES)
    end_time_col = end_time_col or _pick_existing_column(nw_df.columns, _END_TIMESTAMP_CANDIDATES)
    if start_time_col is None or start_time_col not in nw_df.columns:
        raise ValueError(
            "start_time_col could not be auto-detected. "
            f"Tried: {TIMESTAMP_CANDIDATES}. Available columns: {nw_df.columns}"
        )

    df = _select_visit_columns(
        nw_df, [start_time_col, activity_col, end_time_col], day_col=day_col, day_filter=day_filter
    )
    df = _drop_null_datetimes(df, start_time_col)
    df, activity_col = _with_activity_fallback(df, activity_col, unknown_label)
    if end_time_col and end_time_col in df.columns:
        # A visit across a daylight saving change is split there: its end can read earlier than its start.
        df = _split_at_clock_changes(df.with_row_index(_STAY_ROW), start_time_col, end_time_col)

    codes, labels = _factorize_arrow_values(df.get_column(activity_col), sort=True)
    categories = labels.to_pylist()
    n_bins = 1440 // bin_size_minutes
    start_minutes, valid_rows = _minute_of_day_and_validity(df, start_time_col, default_minute=0)
    if end_time_col and end_time_col in df.columns:
        end_minutes, _ = _minute_of_day_and_validity(df, end_time_col, default_minute=1439)
    else:
        end_minutes = np.full(len(df), 1439, dtype=np.int64)
    if _STAY_ROW in df.columns:
        stays = df.get_column(_STAY_ROW).to_numpy()
        rows, start_minutes, end_minutes = _count_each_stay_once(stays, start_minutes, end_minutes, bin_size_minutes)
        codes, valid_rows = codes.take(rows), valid_rows[rows]

    start_series = nw.new_series("start_minutes", start_minutes, dtype=nw.Int64, backend=df.implementation)
    end_series = nw.new_series("end_minutes", end_minutes, dtype=nw.Int64, backend=df.implementation)
    valid_series = nw.new_series("valid_rows", valid_rows, dtype=nw.Boolean, backend=df.implementation)
    flat = daily_activity_percentages(
        codes,
        _as_arrow(start_series),
        _as_arrow(end_series),
        _as_arrow(valid_series),
        len(categories),
        bin_size_minutes,
    )
    matrix = np.asarray(_as_arrow(flat), dtype=float).reshape(len(categories), n_bins)

    return DailyActivityDistribution(matrix, categories, n_bins)


def _count_each_stay_once(
    stays: np.ndarray, start_minutes: np.ndarray, end_minutes: np.ndarray, bin_size_minutes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return kernel rows that put each stay in each of its time bins once.

    A stay split at a clock change is several rows, which can share bins: the repeated hour after the clocks go back,
    or wide bins that hold the time on both sides of the change. The rows of such a stay are replaced by one row per
    run of consecutive bins that any of them covers.

    Parameters
    ----------
    stays : numpy.ndarray
        Stay number of each row, from 0.
    start_minutes : numpy.ndarray
        Minute of the day of each row's start.
    end_minutes : numpy.ndarray
        Minute of the day of each row's end; an end before the start wraps past midnight.
    bin_size_minutes : int
        Width of the time bins.

    Returns
    -------
    rows : numpy.ndarray
        The input row that each output row takes its activity from.
    start_minutes : numpy.ndarray
        Start minute of each output row.
    end_minutes : numpy.ndarray
        End minute of each output row.

    Examples
    --------
    >>> import numpy as np
    >>> rows, starts, ends = _count_each_stay_once(np.array([0, 0]), np.array([110, 60]), np.array([119, 70]), 10)
    >>> rows.tolist(), starts.tolist(), ends.tolist()
    ([0, 0], [60, 110], [79, 119])
    """
    split = np.bincount(stays)[stays] > 1
    if not split.any():
        return np.arange(len(stays)), start_minutes, end_minutes

    n_bins = 1440 // bin_size_minutes
    split_rows = np.flatnonzero(split)
    split_rows = split_rows[np.argsort(stays[split_rows], kind="stable")]
    rows, starts, ends = [], [], []
    for pieces in np.split(split_rows, np.flatnonzero(np.diff(stays[split_rows])) + 1):
        covered = np.zeros(n_bins + 2, dtype=np.int8)  # an empty bin on each side delimits the runs
        for start, end in zip(start_minutes[pieces], end_minutes[pieces]):
            first, after = start // bin_size_minutes + 1, end // bin_size_minutes + 2
            if end < start:
                covered[first:-1] = covered[1:after] = 1
            else:
                covered[first:after] = 1
        edges = np.flatnonzero(np.diff(covered))
        rows.extend([pieces[0]] * (len(edges) // 2))
        starts.extend(edges[::2] * bin_size_minutes)
        ends.extend(edges[1::2] * bin_size_minutes - 1)

    whole = np.flatnonzero(~split)
    return (
        np.concatenate([whole, np.array(rows, dtype=np.int64)]),
        np.concatenate([start_minutes[whole], np.array(starts, dtype=np.int64)]),
        np.concatenate([end_minutes[whole], np.array(ends, dtype=np.int64)]),
    )


def _minute_of_day_and_validity(df: nw.DataFrame, column: str, default_minute: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the minute of the day of each timestamp, and which timestamps are present.

    1. Parses the column when it is not a datetime already.
    2. Reads the time of day on the wall clock, from the microseconds since the epoch.
    3. Gives the rows that were null ``default_minute`` and marks them invalid.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    column : str
        Timestamp column.
    default_minute : int
        Minute given to null timestamps.

    Returns
    -------
    minute_of_day : numpy.ndarray
        ``int64`` minutes after midnight.
    valid : numpy.ndarray
        False where the timestamp is null.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"time": ["2020-01-01 01:30", None]}), eager_only=True)
    >>> minutes, valid = _minute_of_day_and_validity(df, "time", default_minute=1439)
    >>> minutes.tolist(), valid.tolist()
    ([90, 1439], [True, False])
    """
    parsed = _strip_time_zone(_with_datetime_column(df, column), column)
    microseconds = _epoch_us(parsed, column)
    valid = microseconds != NULL_I64
    minute_of_day = np.where(valid, microseconds % _US_PER_DAY // 60_000_000, default_minute)
    return minute_of_day, valid


def activity_transition_matrix(
    visits: IntoDataFrame,
    activity_col: str | None = None,
    user_id_col: str | None = None,
    timestamp_col: str | None = None,
    day_col: str | None = None,
    day_filter: Literal["weekdays", "weekends"] | None = None,
    unknown_label: str = "UNKNOWN",
) -> IntoDataFrame:
    """Compute the activity transition matrix for a visits DataFrame.

    1. Resolves the columns, keeps the requested days and labels missing activities.
    2. Sorts by user and time and encodes the activities as integers.
    3. In Rust (``activity_transition_counts``), counts each pair of consecutive visits of one
       user.
    4. Divides by the total number of transitions, so the whole matrix sums to 100.

    Parameters
    ----------
    visits : dataframe
        A DataFrame (any Narwhals-compatible backend) with at least an activity column and,
        optionally, a user-ID and timestamp column.
    activity_col : str, optional
        Activity or purpose column; auto-detected when None.
    user_id_col : str, optional
        User-ID column; auto-detected when None.
    timestamp_col : str, optional
        Visit timestamp used for sorting; auto-detected when None. Without one the rows are used
        in their current order.
    day_col : str, optional
        Day-of-week name column; auto-detected when None.
    day_filter : {"weekdays", "weekends"}, optional
        Keep only Monday to Friday, or Saturday and Sunday. Default None keeps every day.
    unknown_label : str, optional
        Label for visits without an activity; using it emits a ``UserWarning``.

    Returns
    -------
    dataframe
        In the input's backend, an ``activity`` column naming the origin of each row, then one
        column per destination activity, in percent.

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

    df = _select_visit_columns(
        nw_df, [activity_col, user_id_col, timestamp_col], day_col=day_col, day_filter=day_filter
    )
    df = _plain_ids(_drop_null_datetimes(df, timestamp_col), user_id_col)
    df, activity_col = _with_activity_fallback(df, activity_col, unknown_label)

    sort_cols = [col for col in (user_id_col, timestamp_col) if col]
    if sort_cols:
        df = df.sort(sort_cols)

    if len(df) == 0:
        return nw.from_dict({"activity": []}, backend=nw_df.implementation).to_native()

    codes, labels = _factorize_arrow_values(df.get_column(activity_col), sort=True)
    activities = labels.to_pylist()
    n_activities = len(activities)
    _, indices, ends = _build_indexed_user_ranges(len(df), _uid_arrow(df, user_id_col))
    flat_counts = activity_transition_counts(codes, indices, ends, n_activities)
    matrix = np.asarray(_as_arrow(flat_counts), dtype=float).reshape(n_activities, n_activities)
    total = matrix.sum()
    if total > 0:
        matrix = (matrix / total) * 100.0

    output: dict[str, list[Any]] = {"activity": activities}
    for idx, activity in enumerate(activities):
        output[str(activity)] = matrix[:, idx].tolist()
    return nw.from_dict(output, backend=nw_df.implementation).to_native()
