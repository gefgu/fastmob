"""Intermittency, degree of return and the mobility profiles built on them."""

from __future__ import annotations

import math
from itertools import groupby
from typing import Literal, get_args

import narwhals as nw
import numpy as np
import pyarrow.compute as pc
from narwhals.typing import IntoDataFrame

from fastmob._core import (
    cluster_gmm,
    cluster_kmeans,
    expand_5min_trajectory_batch_indexed,
    expand_5min_trajectory_with_imputation_batch_indexed,
)
from fastmob.constants import (
    DATETIME_CANDIDATES,
    END_TIMESTAMP_CANDIDATES,
    LOCATION_CANDIDATES,
    MS_PER_DAY,
    MS_PER_HOUR,
    TIMESTAMP_CANDIDATES,
    USER_ID_CANDIDATES,
)
from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _as_local_time,
    _column_attribute,
    _drop_null_datetimes,
    _factorize_arrow_values,
    _from_native,
    _parsed_datetimes,
    _pick_existing_column,
    _plain_ids,
    _restore_ids,
    _take_uid_values,
    _timestamp_arrow,
    _timestamps_ms_to_datetime_ns,
    _to_native,
)
from fastmob.utils._local_time import _local_clock, _LocalClock
from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

COLD_START_STRATEGIES = Literal["frequency", "baseline", "max_frequency", "suffix", "none"]
CLUSTERING_METHODS = Literal["kmeans", "gmm"]
_TIMESTAMP_CANDIDATES: list[str] = TIMESTAMP_CANDIDATES + [
    col for col in DATETIME_CANDIDATES if col not in TIMESTAMP_CANDIDATES
]
_TRAJECTORY_TIMESTAMP_COL = "__fastmob_trajectory_timestamp__"
# Number of 5-minute slices a row stands for: 1, except for the run-length-compressed output of
# `_expand_to_5min_trajectory(impute_gaps=True)`. Sum this column wherever slices are counted.
_RUN_LENGTH_COL = "__fastmob_run_length__"
# A location is known from the start when visited at least this many times the user's mean
# ("frequency") or maximum ("max_frequency") visit count.
_MEAN_FREQUENCY_LEVEL = 0.8
_MAX_FREQUENCY_LEVEL = 0.9
_FIVE_MIN_MS = 5 * 60_000
# The hours in which `expand_5min_trajectory_with_imputation_batch_indexed` learns a user's usual place.
_ANCHOR_WINDOWS = ((2, 3, 4, 5), (10,), (14, 15, 16))


def _impute_across_clock_changes(
    marks_ms: np.ndarray, codes: np.ndarray, clock: _LocalClock
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill one user's gaps and run-length encode, as the imputing kernel does, when the clock changes.

    The kernel reads hours and days from the timestamps it walks, so it cannot walk instants and read the local
    clock. This does the same steps with the two apart:

    1. Take the most common location of each anchor window (hours of the local clock), ties to the one seen first.
    2. Walk every 5-minute instant from the first to the last mark, filling a gap with the anchor of its local hour.
    3. Run-length encode; a run ends when the location changes, at the first return, and at local midnight.

    Parameters
    ----------
    marks_ms : numpy.ndarray
        The user's observed 5-minute instants, in Unix milliseconds.
    codes : numpy.ndarray
        Location code of each mark.
    clock : _LocalClock
        The offsets of the user's time zone.

    Returns
    -------
    run_starts_ms : numpy.ndarray
        Instant of each run's first slice.
    run_codes : numpy.ndarray
        Location code of each run.
    run_lengths : numpy.ndarray
        Number of slices of each run.

    Examples
    --------
    >>> import numpy as np
    >>> from fastmob.utils._local_time import _LocalClock
    >>> utc = _LocalClock(np.array([], dtype=np.int64), np.array([0]))
    >>> hour = 3_600_000
    >>> starts, codes, lengths = _impute_across_clock_changes(
    ...     np.array([2 * hour, 3 * hour]), np.array([0, 0]), utc
    ... )
    >>> codes.tolist(), lengths.tolist()
    ([0, 0], [1, 12])
    """
    order = np.argsort(marks_ms, kind="stable")
    marks_ms, codes = marks_ms[order], codes[order]
    grid = np.arange(marks_ms[0], marks_ms[-1] + 1, _FIVE_MIN_MS)
    local = grid + clock.offset(grid * 1000) // 1000
    hours = local // MS_PER_HOUR % 24
    observed = (marks_ms - marks_ms[0]) // _FIVE_MIN_MS

    places = np.full(len(grid), -1, dtype=np.int64)
    for window in _ANCHOR_WINDOWS:
        seen_in_window = codes[np.isin(hours[observed], window)]
        if len(seen_in_window):
            values, first, counts = np.unique(seen_in_window, return_index=True, return_counts=True)
            places[np.isin(hours, window)] = values[np.lexsort((first, -counts))[0]]
    places[observed] = codes

    keep = places >= 0
    grid, places, days = grid[keep], places[keep], local[keep] // MS_PER_DAY
    is_return = np.ones(len(places), dtype=bool)
    is_return[np.unique(places, return_index=True)[1]] = False
    new_run = np.ones(len(places), dtype=bool)
    new_run[1:] = (places[1:] != places[:-1]) | (is_return[1:] != is_return[:-1]) | (days[1:] != days[:-1])
    starts = np.flatnonzero(new_run)
    return grid[starts], places[starts], np.diff(np.append(starts, len(places)))


def _expand_to_5min_trajectory(
    nw_df: nw.DataFrame,
    user_id_col: str,
    location_id_col: str,
    start_col: str,
    end_col: str,
    *,
    impute_gaps: bool = False,
) -> nw.DataFrame:
    """Expand each stay ``[start, end]`` into 5-minute-aligned slices.

    1. Indexes the stays by user in start-time order.
    2. In Rust, emits the 5-minute marks from ``ceil(start)`` to ``floor(end)`` of each stay; a
       mark covered twice belongs to the first stay.
    3. With ``impute_gaps=False``, returns one row per mark, taking the location from the source
       row.
    4. With ``impute_gaps=True``, also fills the marks between a user's first and last slice with
       the user's most frequent location at that hour (hours 2-5, 10 and 14-16; other gaps stay
       empty), and returns one row per run of equal consecutive locations within a day,
       ``_RUN_LENGTH_COL`` holding the run's number of slices.

    Runs are compressed because a long, sparse check-in history otherwise expands to hundreds of
    thousands of near-identical rows per user. Counting callers must sum ``_RUN_LENGTH_COL``. A
    run ends at midnight, so every day with slices keeps a row and days can be counted.

    With time-zone-aware stays the slices are those of the time that passed, while the returned
    timestamps, the days and the hours of the imputation are those of the local clock.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        Stays.
    user_id_col : str
        User-ID column.
    location_id_col : str
        Location-ID column.
    start_col : str
        Stay start column.
    end_col : str
        Stay end column.
    impute_gaps : bool, optional
        Whether to fill gaps between slices.

    Returns
    -------
    narwhals.DataFrame
        Columns ``[user_id_col, _TRAJECTORY_TIMESTAMP_COL, location_id_col, _RUN_LENGTH_COL]``,
        ordered by user and time, in the input's backend.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> stays = nw.from_native(pd.DataFrame({
    ...     "uid": [1], "location_id": ["home"],
    ...     "start": pd.to_datetime(["2020-01-01 00:00"]), "end": pd.to_datetime(["2020-01-01 00:10"]),
    ... }), eager_only=True)
    >>> len(_expand_to_5min_trajectory(stays, "uid", "location_id", "start", "end"))
    3
    """
    nw_df = _parsed_datetimes(nw_df, start_col, end_col)
    # While the clock does not change, slicing the clock readings is the same as slicing the instants.
    clock = _local_clock(nw_df, start_col, end_col)
    if clock is None:
        nw_df = _as_local_time(nw_df, start_col, end_col)
    start_ms = _timestamp_arrow(nw_df, start_col, as_ms=True)
    end_ms = _timestamp_arrow(nw_df, end_col, as_ms=True)
    start_timestamps = _timestamp_arrow(nw_df, start_col)
    uid_values, sorted_indices, ends = _build_indexed_user_ranges(
        len(nw_df), _uid_arrow(nw_df, user_id_col), timestamps=start_timestamps
    )

    if impute_gaps and clock is None:
        # The kernel picks the filling locations itself, so it takes location codes.
        location_codes, location_labels = _factorize_arrow_values(nw_df.get_column(location_id_col), sort=False)
        user_range_idx, timestamps_ms, location_codes_out, run_lengths = (
            expand_5min_trajectory_with_imputation_batch_indexed(start_ms, end_ms, location_codes, sorted_indices, ends)
        )
        location_values = pc.take(location_labels, _as_arrow(location_codes_out))
        run_length_values = _as_arrow(run_lengths)
    else:
        user_range_idx, timestamps_ms, source_row_idx = expand_5min_trajectory_batch_indexed(
            start_ms, end_ms, sorted_indices, ends
        )
        if impute_gaps:
            location_codes, location_labels = _factorize_arrow_values(nw_df.get_column(location_id_col), sort=False)
            users = np.asarray(_as_arrow(user_range_idx))
            marks = np.asarray(_as_arrow(timestamps_ms))
            codes = np.asarray(_as_arrow(location_codes))[np.asarray(_as_arrow(source_row_idx))]
            bounds = np.flatnonzero(np.diff(users)) + 1
            runs = [
                _impute_across_clock_changes(marks[first:last], codes[first:last], clock)
                for first, last in zip(np.append(0, bounds), np.append(bounds, len(users)))
            ]
            timestamps_ms, run_codes, run_length_values = (np.concatenate(column) for column in zip(*runs))
            user_range_idx = np.repeat(users[np.append(0, bounds)], [len(starts) for starts, _, _ in runs])
            location_values = pc.take(location_labels, _as_arrow(run_codes))
        else:
            location_values = pc.take(_as_arrow(nw_df.get_column(location_id_col)), _as_arrow(source_row_idx))
            run_length_values = np.ones(len(user_range_idx), dtype=np.uint32)
        if clock is not None:
            instants_ms = np.asarray(_as_arrow(timestamps_ms), dtype=np.int64)
            timestamps_ms = instants_ms + clock.offset(instants_ms * 1000) // 1000

    out_dict = {
        user_id_col: _take_uid_values(uid_values, user_range_idx),
        _TRAJECTORY_TIMESTAMP_COL: _timestamps_ms_to_datetime_ns(timestamps_ms),
        location_id_col: location_values,
        _RUN_LENGTH_COL: run_length_values,
    }
    return _from_native(_to_native(out_dict, nw_df))


def _cluster_ids_by_mean(values: list[float], labels: list[int], *, descending: bool = False) -> list[int]:
    """Order the cluster ids by the mean value of their members (ties: smallest id first).

    Parameters
    ----------
    values : list of float
        Value of each item.
    labels : list of int
        Cluster id of each item.
    descending : bool, optional
        Whether the cluster with the highest mean comes first.

    Returns
    -------
    list of int
        The distinct cluster ids.

    Examples
    --------
    >>> _cluster_ids_by_mean([5.0, 1.0, 3.0], [0, 1, 2])
    [1, 2, 0]
    """
    means = {
        cluster: float(np.mean([value for value, label in zip(values, labels) if label == cluster]))
        for cluster in sorted(set(labels))
    }
    return sorted(means, key=means.__getitem__, reverse=descending)


def _frequently_visited(
    nw_df: nw.DataFrame,
    user_id_col: str,
    *,
    reference: Literal["mean", "max"],
    level: float,
) -> nw.DataFrame:
    """Find the locations each user visits at least ``level`` times their mean or maximum count.

    1. Counts the visits to each location by summing ``_RUN_LENGTH_COL``.
    2. Takes the mean or maximum of those counts per user.
    3. Keeps the locations whose count reaches ``level`` times that reference.

    With ``reference="mean"`` this is the visitation-frequency identification (Algorithm 2) of
    the source paper.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        Visits with ``location_key`` and ``_RUN_LENGTH_COL`` columns.
    user_id_col : str
        User-ID column.
    reference : {"mean", "max"}
        Statistic of the user's per-location counts to compare with.
    level : float
        Fraction of the statistic a location has to reach.

    Returns
    -------
    narwhals.DataFrame
        Columns ``[user_id_col, "location_key"]``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame(
    ...     {"uid": [1, 1, 1], "location_key": ["a", "a", "b"], _RUN_LENGTH_COL: [1, 1, 1]}
    ... ), eager_only=True)
    >>> _frequently_visited(df, "uid", reference="max", level=0.9).rows()
    [(1, 'a')]
    """
    counts = nw_df.group_by([user_id_col, "location_key"]).agg(nw.col(_RUN_LENGTH_COL).sum().alias("_visit_count"))
    count = nw.col("_visit_count")
    statistic = count.mean() if reference == "mean" else count.max()
    references = counts.group_by(user_id_col).agg(statistic.alias("_reference"))
    return (
        counts.join(references, on=user_id_col)
        .filter(nw.col("_visit_count") >= (nw.col("_reference") * level))
        .select(user_id_col, "location_key")
    )


def _most_relevant(nw_df: nw.DataFrame, user_id_col: str, timestamp_col: str) -> nw.DataFrame | None:
    """Find each user's Mostly Visited Places, as in Algorithm 1 of Papandrea et al.

    1. Computes the relevance of each location: the days the user visited it over the days the
       user was active.
    2. Clusters each user's relevances with 3-means (fewer clusters with fewer locations) into
       mostly, occasionally and exceptionally visited places.
    3. Keeps the cluster with the highest mean relevance.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        Visits with a ``location_key`` column.
    user_id_col : str
        User-ID column.
    timestamp_col : str
        Visit datetime column.

    Returns
    -------
    narwhals.DataFrame or None
        Columns ``[user_id_col, "location_key"]``, or None when there is no location at all.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({
    ...     "uid": [1, 1, 1], "location_key": ["home", "home", "gym"],
    ...     "time": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-02"]),
    ... }), eager_only=True)
    >>> _most_relevant(df, "uid", "time").rows()
    [(1, 'home')]
    """
    # Days are counted on truncated datetimes: `dt.truncate` works on pandas and Polars, `dt.date` does not.
    dated = nw_df.with_columns(_date=nw.col(timestamp_col).dt.truncate("1d"))
    days_at_location = dated.group_by([user_id_col, "location_key"]).agg(nw.col("_date").n_unique().alias("d_visit"))
    days_active = dated.group_by(user_id_col).agg(nw.col("_date").n_unique().alias("d_total"))
    relevance = (
        days_at_location.join(days_active, on=user_id_col)
        .with_columns(R_u=nw.col("d_visit") / nw.col("d_total"))
        .sort(user_id_col)
    )

    rows = zip(
        relevance.get_column(user_id_col).to_list(),
        range(len(relevance)),
        relevance.get_column("R_u").to_list(),
    )
    kept: list[int] = []
    for _, user_rows in groupby(rows, key=lambda row: row[0]):
        _, positions, relevances = zip(*user_rows)
        labels = cluster_kmeans(list(relevances), n_clusters=min(3, len(relevances)))
        most_visited = _cluster_ids_by_mean(list(relevances), labels, descending=True)[0]
        kept.extend(position for position, label in zip(positions, labels) if label == most_visited)

    if not kept:
        return None
    # Rows of the frame itself, not a new one from lists: that keeps a categorical user column's type for the join.
    return relevance[kept].select(user_id_col, "location_key")


def _apply_cold_start_strategy(
    nw_df: nw.DataFrame,
    user_id_col: str,
    cold_start_strategy: COLD_START_STRATEGIES,
    known_suffixes: tuple[str, ...] = ("_HOME", "_WORK"),
    timestamp_col: str | None = None,
) -> tuple[nw.DataFrame, nw.Expr]:
    """Build the expression telling which visits are to places known before their first visit.

    1. ``"suffix"`` tests the end of the location id; ``"none"`` (and any unknown value) knows
       nothing.
    2. ``"frequency"``, ``"max_frequency"`` and ``"baseline"`` list each user's known places (see
       `_frequently_visited` and `_most_relevant`) and mark their rows with a join.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        Visits with ``location_key`` and ``_RUN_LENGTH_COL`` columns.
    user_id_col : str
        User-ID column.
    cold_start_strategy : str
        One of ``COLD_START_STRATEGIES``.
    known_suffixes : tuple of str, optional
        Suffixes used by ``"suffix"``.
    timestamp_col : str or None, optional
        Visit datetime column, needed by ``"baseline"``.

    Returns
    -------
    df : narwhals.DataFrame
        The visits, possibly with an ``_is_cold_start`` column.
    is_known : narwhals.Expr
        True for the rows of a known place.

    Raises
    ------
    ValueError
        With ``"baseline"`` and no ``timestamp_col``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"uid": [1, 1], "location_key": ["x_HOME", "shop"]}), eager_only=True)
    >>> df, is_known = _apply_cold_start_strategy(df, "uid", "suffix")
    >>> df.select(is_known.alias("is_known")).get_column("is_known").to_list()
    [True, False]
    """
    if cold_start_strategy == "suffix":
        is_known = nw.lit(False)
        for suffix in known_suffixes:
            is_known = is_known | nw.col("location_key").str.ends_with(suffix)
        return nw_df, is_known

    if cold_start_strategy == "frequency":
        known = _frequently_visited(nw_df, user_id_col, reference="mean", level=_MEAN_FREQUENCY_LEVEL)
    elif cold_start_strategy == "max_frequency":
        known = _frequently_visited(nw_df, user_id_col, reference="max", level=_MAX_FREQUENCY_LEVEL)
    elif cold_start_strategy == "baseline":
        if timestamp_col is None:
            raise ValueError("The 'baseline' strategy requires a 'timestamp_col' to calculate daily relevance.")
        known = _most_relevant(nw_df, user_id_col, timestamp_col)
    else:
        return nw_df, nw.lit(False)

    if known is None:
        nw_df = nw_df.with_columns(_is_cold_start=nw.lit(False))
    else:
        nw_df = nw_df.join(
            known.with_columns(_is_cold_start=nw.lit(True)),
            on=[user_id_col, "location_key"],
            how="left",
        )
    return nw_df, nw.col("_is_cold_start").fill_null(False)


def _mean_block_lengths(visits: nw.DataFrame, user_id_col: str) -> nw.DataFrame:
    """Average the lengths of each user's runs of explorations and of returns.

    1. Orders the visits by user and ``_row_idx``.
    2. Starts a new block whenever ``is_known`` or the user changes.
    3. Sums ``_RUN_LENGTH_COL`` over each block (visits are counted, durations are not).
    4. Averages the block lengths per user, 0 for a user without blocks of a kind.

    Parameters
    ----------
    visits : narwhals.DataFrame
        Visits with ``is_known``, ``_row_idx`` and ``_RUN_LENGTH_COL`` columns.
    user_id_col : str
        User-ID column.

    Returns
    -------
    narwhals.DataFrame
        Columns ``[user_id_col, "mean_exploration", "mean_return"]``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame(
    ...     {"uid": [1, 1, 1], "is_known": [False, False, True], "_row_idx": [1, 2, 3], _RUN_LENGTH_COL: [1, 1, 1]}
    ... ), eager_only=True)
    >>> _mean_block_lengths(df, "uid").rows()
    [(1, 2.0, 1.0)]
    """
    visits = visits.sort([user_id_col, "_row_idx"]).with_columns(
        is_known_shifted=nw.col("is_known").shift(1), user_id_shifted=nw.col(user_id_col).shift(1)
    )
    visits = visits.with_columns(
        block_change=(
            (nw.col("is_known") != nw.col("is_known_shifted")) | (nw.col(user_id_col) != nw.col("user_id_shifted"))
        )
        .fill_null(True)
        .cast(nw.Int32)
    )
    visits = visits.with_columns(block_id=nw.col("block_change").cum_sum())

    blocks = visits.group_by([user_id_col, "block_id", "is_known"]).agg(
        nw.col(_RUN_LENGTH_COL).sum().alias("block_length")
    )
    explorations = (
        blocks.filter(~nw.col("is_known"))
        .group_by(user_id_col)
        .agg(nw.col("block_length").mean().alias("mean_exploration"))
    )
    returns = (
        blocks.filter(nw.col("is_known")).group_by(user_id_col).agg(nw.col("block_length").mean().alias("mean_return"))
    )

    users = visits.select(user_id_col).unique()
    result = users.join(explorations, on=user_id_col, how="left").join(returns, on=user_id_col, how="left")
    # One row per user in id order: group_by and unique give no order of their own, and clustering depends on it.
    return result.with_columns(nw.col("mean_exploration").fill_null(0.0), nw.col("mean_return").fill_null(0.0)).sort(
        user_id_col
    )


def intermittance_and_degree_of_return(
    visits: IntoDataFrame,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    datetime_col: str | None = None,
    cold_start_strategy: COLD_START_STRATEGIES = "frequency",
    known_suffixes: tuple[str, ...] = ("_HOME", "_WORK"),
    use_trajectory: bool = True,
    impute_gaps: bool = False,
) -> IntoDataFrame:
    """Compute intermittancy and degree of return per user.

    Each user's visit sequence is split into alternating blocks of *explorations* (new places)
    and *returns* (revisits, or places known from the start). The statistics summarize the block
    lengths.

    1. Resolves the columns. With ``use_trajectory=True`` and both a start and an end timestamp
       column, expands the stays into 5-minute slices; otherwise each row is one visit, read in
       input order. Rows without a timestamp it needs are dropped, with a warning.
    2. Marks a visit as a return when the user has been to that location before, or when the
       cold-start strategy knows the location.
    3. Averages the lengths of the exploration blocks and of the return blocks per user.
    4. ``intermittency`` is the sum of the two means; ``degree_of_return`` is the angle
       ``atan2(mean_return, mean_exploration)`` in radians.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str, optional
        User-ID column; auto-detected when None.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    datetime_col : str, optional
        Visit timestamp column, the stay start when expanding; auto-detected when None. Required
        with ``cold_start_strategy="baseline"``.
    cold_start_strategy : str, optional
        Which places are known before their first visit.

        * ``"frequency"`` (default) — visited at least 0.8 times the user's mean visit count.
        * ``"baseline"`` — Papandrea et al. Algorithm 1: 3-means on the share of active days
          spent at each location; the most visited cluster is known.
        * ``"max_frequency"`` — visited at least 0.9 times as often as the user's most visited
          location.
        * ``"suffix"`` — location ids ending with one of ``known_suffixes``.
        * ``"none"`` — nothing; every first visit is an exploration.
    known_suffixes : tuple of str, optional
        Used only with ``cold_start_strategy="suffix"``.
    use_trajectory : bool, optional
        Whether to expand each stay into 5-minute slices from ``ceil(start, "5min")`` to
        ``floor(end, "5min")`` when an end timestamp column exists. A slice covered twice keeps
        the first stay.
    impute_gaps : bool, optional
        When expanding, fill the missing slices between each user's first and last one with the
        user's most frequent location at that hour: hours 2-5, hour 10 and hours 14-16. Other
        gaps stay empty. Ignored without expansion.

    Returns
    -------
    dataframe
        One row per user with columns ``[user_id_col, "intermittency", "degree_of_return",
        "mean_return", "mean_exploration"]``, in the input's backend.

    Raises
    ------
    ValueError
        With ``cold_start_strategy="baseline"`` and no timestamp column.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import intermittance_and_degree_of_return
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2"],
    ...         "start_timestamp": pd.to_datetime(
    ...             [
    ...                 "2020-01-01 08:00",
    ...                 "2020-01-01 09:00",
    ...                 "2020-01-01 18:00",
    ...                 "2020-01-02 08:00",
    ...                 "2020-01-01 07:30",
    ...                 "2020-01-01 12:00",
    ...                 "2020-01-01 19:00",
    ...             ]
    ...         ),
    ...         "location_id": ["home", "work", "home", "gym", "home", "shop", "home"],
    ...     }
    ... )
    >>> result = intermittance_and_degree_of_return(visits, cold_start_strategy="none")
    >>> print(result.round(3).to_string(index=False))
    user_id  intermittency  degree_of_return  mean_return  mean_exploration
         u1            2.5             0.588          1.0               1.5
         u2            3.0             0.464          1.0               2.0
    """
    if cold_start_strategy not in get_args(COLD_START_STRATEGIES):
        raise ValueError(
            f"cold_start_strategy must be one of {list(get_args(COLD_START_STRATEGIES))}, got {cold_start_strategy!r}"
        )
    nw_df = _from_native(unwrap_native(visits))
    user_id_col = user_id_col or _column_attribute(visits, "uid_col")
    datetime_col = datetime_col or _column_attribute(visits, "datetime_col")

    if user_id_col is None:
        user_id_col = _pick_existing_column(nw_df.columns, USER_ID_CANDIDATES)
    if location_id_col is None:
        location_id_col = _pick_existing_column(nw_df.columns, LOCATION_CANDIDATES)
    if datetime_col is None:
        datetime_col = _pick_existing_column(nw_df.columns, _TIMESTAMP_CANDIDATES)
    missing = [name for name, col in [("user_id", user_id_col), ("location_id", location_id_col)] if col is None]
    if missing:
        raise ValueError(
            f"Could not detect required column(s): {missing}. Available columns: {nw_df.columns}. "
            "Pass the column name(s) explicitly."
        )

    source = nw_df
    # A stay is expanded from its start to its end, so it then needs both.
    end_timestamp_col = _pick_existing_column(nw_df.columns, END_TIMESTAMP_CANDIDATES) if use_trajectory else None
    expanding = datetime_col is not None and end_timestamp_col is not None
    nw_df = _drop_null_datetimes(nw_df, datetime_col, end_timestamp_col if expanding else None)
    if len(nw_df) == 0:
        # Returned here: PyArrow gives a literal column of an empty frame one row, and cannot join untyped columns.
        columns = {user_id_col: source.get_column(user_id_col).head(0)}
        for name in ("intermittency", "degree_of_return", "mean_return", "mean_exploration"):
            columns[name] = nw.new_series(name, [], dtype=nw.Float64, backend=source.implementation)
        return nw.from_dict(columns).to_native()
    nw_df = _plain_ids(nw_df, user_id_col, location_id_col)
    timestamp_col = datetime_col
    if expanding:
        nw_df = _expand_to_5min_trajectory(
            nw_df=nw_df,
            user_id_col=user_id_col,
            location_id_col=location_id_col,
            start_col=datetime_col,
            end_col=end_timestamp_col,
            impute_gaps=impute_gaps,
        )
        timestamp_col = _TRAJECTORY_TIMESTAMP_COL
    if timestamp_col != _TRAJECTORY_TIMESTAMP_COL:
        nw_df = _as_local_time(nw_df, timestamp_col)  # the baseline cold start counts calendar days

    if _RUN_LENGTH_COL not in nw_df.columns:
        nw_df = nw_df.with_columns(nw.lit(1).alias(_RUN_LENGTH_COL))

    nw_df = nw_df.with_columns(location_key=nw.col(location_id_col).cast(nw.String).fill_null("unknown"))
    # `_row_idx` records the current row order, which stands for the visit order.
    nw_df = nw_df.with_columns(_dummy=nw.lit(1)).with_columns(_row_idx=nw.col("_dummy").cum_sum()).drop("_dummy")

    first_visits = nw_df.group_by([user_id_col, "location_key"]).agg(nw.col("_row_idx").min().alias("_first_idx"))
    nw_df = nw_df.join(first_visits, on=[user_id_col, "location_key"])

    nw_df, is_known_expr = _apply_cold_start_strategy(
        nw_df=nw_df,
        user_id_col=user_id_col,
        cold_start_strategy=cold_start_strategy,
        known_suffixes=known_suffixes,
        timestamp_col=timestamp_col,
    )
    nw_df = nw_df.with_columns(is_known=(nw.col("_row_idx") > nw.col("_first_idx")) | is_known_expr)

    result = _mean_block_lengths(nw_df, user_id_col)
    result = result.with_columns(intermittency=(nw.col("mean_exploration") + nw.col("mean_return")))

    # Narwhals has no atan2.
    degrees = [
        math.atan2(r, e)
        for r, e in zip(result.get_column("mean_return").to_list(), result.get_column("mean_exploration").to_list())
    ]

    table = (
        result.with_columns(nw.new_series("degree_of_return", degrees, dtype=nw.Float64, backend=result.implementation))
        .select(user_id_col, "intermittency", "degree_of_return", "mean_return", "mean_exploration")
        .to_native()
    )
    return _restore_ids(table, source, user_id_col)


def exploration_profiling(
    visits: IntoDataFrame,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    datetime_col: str | None = None,
    cold_start_strategy: COLD_START_STRATEGIES = "frequency",
    known_suffixes: tuple[str, ...] = ("_HOME", "_WORK"),
    clustering_method: CLUSTERING_METHODS = "kmeans",
    random_seed: int = 42,
    n_iterations: int = 300,
    impute_gaps: bool = False,
) -> IntoDataFrame:
    """Compute intermittency and degree of return, then cluster users into mobility profiles.

    1. Computes each user's statistics with `intermittance_and_degree_of_return`.
    2. Clusters the ``degree_of_return`` values into 3 groups with a Rust kernel.
    3. Names the groups by their mean degree of return: **scouters** (lowest, mostly explore new
       places), **regulars** (middle) and **routiners** (highest, mostly revisit familiar ones).

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str, optional
        User-ID column; auto-detected when None.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    datetime_col : str, optional
        Visit timestamp column; auto-detected when None. Required with
        ``cold_start_strategy="baseline"``.
    cold_start_strategy : str, optional
        Passed to `intermittance_and_degree_of_return`. Default ``"frequency"``.
    known_suffixes : tuple of str, optional
        Location ID suffixes treated as known, with ``cold_start_strategy="suffix"``.
    clustering_method : str, optional
        ``"kmeans"`` (default) for K-Means or ``"gmm"`` for a Gaussian mixture.
    random_seed : int, optional
        Seed of the clustering algorithm.
    n_iterations : int, optional
        Maximum iterations of the clustering algorithm.
    impute_gaps : bool, optional
        Passed to `intermittance_and_degree_of_return`.

    Returns
    -------
    dataframe
        One row per user with columns ``[user_id_col, "intermittency", "degree_of_return",
        "mean_return", "mean_exploration", "profile"]``, in the input's backend.

    Raises
    ------
    ValueError
        With fewer than 3 users, or an unknown ``clustering_method``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import exploration_profiling
    >>> rows = []
    >>> patterns = {
    ...     "u1": ["a", "b", "c", "d", "a"],
    ...     "u2": ["a", "b", "a", "c", "a", "d"],
    ...     "u3": ["a", "a", "b", "a", "c", "a"],
    ...     "u4": ["a", "b", "c", "a", "b", "c"],
    ...     "u5": ["a", "b", "a", "b", "a", "b"],
    ... }
    >>> for uid, locations in patterns.items():
    ...     for i, location in enumerate(locations):
    ...         rows.append(
    ...             {
    ...                 "user_id": uid,
    ...                 "start_timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(hours=i),
    ...                 "location_id": location,
    ...             }
    ...         )
    >>> visits = pd.DataFrame(rows)
    >>> result = exploration_profiling(visits, cold_start_strategy="none", random_seed=7)
    >>> print(result.round(3).to_string(index=False))
    user_id  intermittency  degree_of_return  mean_return  mean_exploration   profile
         u1          5.000             0.245          1.0             4.000  scouters
         u2          2.333             0.644          1.0             1.333  regulars
         u3          2.000             0.785          1.0             1.000  regulars
         u4          6.000             0.785          3.0             3.000  regulars
         u5          6.000             1.107          4.0             2.000 routiners
    """
    valid_methods = get_args(CLUSTERING_METHODS)
    if clustering_method not in valid_methods:
        raise ValueError(f"Unknown clustering_method {clustering_method!r}. Choose one of {valid_methods}.")

    stats = intermittance_and_degree_of_return(
        visits,
        user_id_col=user_id_col,
        location_id_col=location_id_col,
        datetime_col=datetime_col,
        cold_start_strategy=cold_start_strategy,
        known_suffixes=known_suffixes,
        impute_gaps=impute_gaps,
    )
    stats_nw = _from_native(stats)
    n_users = len(stats_nw)
    if n_users < 3:
        raise ValueError(f"exploration_profiling requires at least 3 users to form 3 clusters, got {n_users}.")

    dor_values: list[float] = stats_nw["degree_of_return"].to_list()
    cluster = cluster_kmeans if clustering_method == "kmeans" else cluster_gmm
    # Users with equal values cannot be told apart, so there are at most as many clusters as distinct values.
    n_clusters = min(3, len(set(dor_values)))
    labels: list[int] = (
        [0] * n_users
        if n_clusters == 1
        else cluster(dor_values, n_clusters=n_clusters, max_iter=n_iterations, seed=random_seed)
    )

    ascending = _cluster_ids_by_mean(dor_values, labels)
    names = {1: ["regulars"], 2: ["scouters", "routiners"], 3: ["scouters", "regulars", "routiners"]}
    label_to_profile = dict(zip(ascending, names[len(ascending)]))

    profiles = [label_to_profile[label] for label in labels]
    table = stats_nw.with_columns(nw.new_series("profile", profiles, backend=stats_nw.implementation)).to_native()
    return _restore_ids(table, _from_native(unwrap_native(visits)), user_id_col or stats_nw.columns[0])
