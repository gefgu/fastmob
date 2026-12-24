"""Lognormal fit for the number of global or user-scoped locations visited per day."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import daily_unique_location_histogram_arrow
from fastmob.constants import LOCATION_CANDIDATES
from fastmob.core.staypoints_dataframe import Staypoints
from fastmob.utils._common import (
    _as_arrow,
    _as_naive_microseconds,
    _detect_required_column,
    _drop_null_datetimes,
    _grouping_array,
    _present_mask,
    _values_to_list,
    _with_datetime_column,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.locations_dataframe import Locations


def fit_daily_location_lognormal(
    staypoints: IntoDataFrame | Staypoints,
    *,
    locations: Locations | None = None,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    timestamp_col: str | None = None,
) -> tuple[list[float], list[float], float, float]:
    """Fit a lognormal distribution to per-user daily distinct-location counts.

    1. Resolve the columns and, when a catalogue is supplied, validate the location IDs against it.
    2. Keep each stay's local wall-clock time, also for time-zone-aware starts.
    3. In Rust, count the distinct locations of each user on each calendar day and histogram those counts.
    4. Take the mean and standard deviation of the logarithm of the counts.

    Parameters
    ----------
    staypoints : dataframe or Staypoints
        User, start time and location ID of each stay.
    locations : Locations, optional
        Catalogue, global or user-scoped, that the location IDs must belong to.
    user_id_col : str, optional
        User-ID column; taken from a ``Staypoints`` or auto-detected when None.
    location_id_col : str, optional
        Location column; auto-detected when None.
    timestamp_col : str, optional
        Stay start column; taken from a ``Staypoints`` or auto-detected when None.

    Returns
    -------
    counts : list of float
        The observed numbers of distinct locations per user-day, ascending.
    probs : list of float
        The share of user-days with each of those numbers.
    mu : float
        Mean of ``log(count)`` over the user-days.
    sigma : float
        Standard deviation of ``log(count)`` over the user-days.

    Raises
    ------
    ValueError
        If there are fewer than two user-days, all have the same count, or a column or location ID is invalid.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.fitting import fit_daily_location_lognormal
    >>> stays = pd.DataFrame(
    ...     {
    ...         "uid": ["u1", "u1", "u1"],
    ...         "location_id": [1, 2, 1],
    ...         "started_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 12:00", "2020-01-02 08:00"]),
    ...     }
    ... )
    >>> counts, probs, mu, sigma = fit_daily_location_lognormal(stays, timestamp_col="started_at")
    >>> counts, probs, round(mu, 3), round(sigma, 3)
    ([1.0, 2.0], [0.5, 0.5], 0.347, 0.347)
    """
    df, user_id_col, timestamp_col, _lat_col, _lng_col = Staypoints.resolve_dataframe(
        staypoints,
        user_id_col=user_id_col,
        timestamp_col=timestamp_col,
    )
    location_id_col = _detect_required_column(df, location_id_col, LOCATION_CANDIDATES)
    if locations is not None:
        locations.validate_staypoint_assignments(
            df,
            user_id_col=user_id_col,
            location_id_col=location_id_col,
        )

    df = _drop_null_datetimes(df, timestamp_col)
    df = _as_naive_microseconds(_with_datetime_column(df, timestamp_col), timestamp_col)
    users, places, starts = (_as_arrow(df.get_column(col)) for col in (user_id_col, location_id_col, timestamp_col))
    if pa.types.is_floating(users.type) or pa.types.is_floating(places.type):
        # The kernel skips null rows only, and would count a NaN id as one more user or location.
        keep = pc.and_(_present_mask(users), _present_mask(places))
        users, places, starts = (pc.filter(array, keep) for array in (users, places, starts))
    # The kernel groups flat columns: struct and list ids are replaced by codes.
    users, places = _grouping_array(users), _grouping_array(places)
    counts_raw, frequencies_raw = daily_unique_location_histogram_arrow(users, places, starts)
    counts = [float(value) for value in _values_to_list(counts_raw)]
    frequencies = [int(value) for value in _values_to_list(frequencies_raw)]
    total_counts = sum(frequencies)
    if total_counts < 2:
        raise ValueError("At least two daily location counts are required to fit.")

    probs = [frequency / total_counts for frequency in frequencies]
    log_counts = [math.log(count) for count in counts]
    mu = sum(log_count * frequency for log_count, frequency in zip(log_counts, frequencies)) / total_counts
    var = sum(frequency * (log_count - mu) ** 2 for log_count, frequency in zip(log_counts, frequencies)) / total_counts
    sigma = math.sqrt(var)
    if not math.isfinite(sigma) or sigma <= 1e-12:
        raise ValueError("Daily location counts must have positive log variance.")

    return counts, probs, mu, sigma
