"""Turn call detail records (CDR) into stays, and stays into trips."""

from __future__ import annotations

from collections.abc import Hashable
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

from fastmob._core import cdr_approx_travel_minutes as _cdr_approx_travel_minutes
from fastmob._core import cdr_trip_indices as _cdr_trip_indices
from fastmob._core import cdr_visitation_stays as _cdr_visitation_stays
from fastmob.constants import ROW_ORDER_COL
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_local_time,
    _drop_null_datetimes,
    _empty_like,
    _from_native,
    _hashable,
    _parsed_datetimes,
    _plain_ids,
    _require_columns,
    _restore_ids,
    _skip_missing_coordinates,
)
from fastmob.utils._local_time import _offsets_at
from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

_VISITATION_COLUMNS = [
    "user_id",
    "area",
    "lat",
    "lon",
    "start_timestamp",
    "end_timestamp",
    "duration_minutes",
    "date",
    "day_of_week",
    "purpose",
    "main_mode",
    "weight",
]

_TRIPS_COLUMNS = [
    "user_id",
    "trip_number",
    "origin_lat",
    "origin_lon",
    "origin_area",
    "destination_lat",
    "destination_lon",
    "destination_area",
    "start_timestamp",
    "end_timestamp",
    "duration_minutes",
    "Purpose_D",
    "main_mode",
    "date",
    "day_of_week",
]


def _timestamp_seconds(df: nw.DataFrame, column: str) -> list[float | None]:
    """Return a datetime column as Unix seconds."""
    return (
        df.with_columns((nw.col(column).dt.timestamp("ms") / 1000.0).alias("__fastmob_ts_s__"))
        .get_column("__fastmob_ts_s__")
        .to_list()
    )


def _ts_to_dt(ts: float | None) -> datetime | None:
    """Convert Unix seconds to a naive UTC datetime, passing None through."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)


def _date_midnight(dt: datetime) -> datetime:
    """Return the start of ``dt``'s day."""
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _stable_codes(values: list[Hashable]) -> list[int]:
    """Replace each value by an integer code, numbered in order of first appearance."""
    codes: dict[Hashable, int] = {}
    out: list[int] = []
    for value in values:
        if value not in codes:
            codes[value] = len(codes)
        out.append(codes[value])
    return out


def _validate_travel_parameters(avg_speed_kmh: float, circuity: float) -> None:
    """Raise ``ValueError`` unless the speed is positive and the detour factor non-negative (both finite)."""
    if not np.isfinite(avg_speed_kmh) or avg_speed_kmh <= 0.0:
        raise ValueError("avg_speed_kmh must be a positive finite value.")
    if not np.isfinite(circuity) or circuity < 0.0:
        raise ValueError("circuity must be a non-negative finite value.")


def cdr_to_visitation_df(
    trajectory_df: IntoDataFrame | BaseDataFrame,
    user_id_column: str = "user_id",
    timestamp_column: str = "timestamp",
    venue_column: str = "venueId",
    lat_column: str = "lat",
    lon_column: str = "long",
    avg_speed_kmh: float = 50.0,
    circuity: float = 1.2,
) -> IntoDataFrame:
    """Convert raw CDR records into a NetMob-like visitation dataframe.

    1. Drop records with a missing value and sort them by user and time.
    2. Merge each user's consecutive records at the same venue into one stay, placed at their median coordinates.
    3. End each stay at the next stay's first record minus the estimated travel time between them (straight-line
       distance times ``circuity`` at ``avg_speed_kmh``), never earlier than the last record at the venue.
    4. Leave the end and duration of each user's last stay missing.

    Order, gaps and durations follow the instants, so a daylight saving change does not alter them. With
    time-zone-aware timestamps the output ones are naive UTC, while ``date`` and ``day_of_week`` are those of the
    local calendar.

    Parameters
    ----------
    trajectory_df : dataframe or TrajDataFrame
        Raw CDR-like records in any eager Narwhals backend.
    user_id_column : str, optional
        Column containing user IDs.
    timestamp_column : str, optional
        Column containing observation timestamps.
    venue_column : str, optional
        Column containing venue or cell-tower IDs.
    lat_column : str, optional
        Latitude column.
    lon_column : str, optional
        Longitude column.
    avg_speed_kmh : float, optional
        Assumed average travel speed, in km/h.
    circuity : float, optional
        Detour factor applied to the straight-line distance.

    Returns
    -------
    DataFrame
        One row per stay, in the input backend, with columns ``user_id``, ``area`` (the venue), ``lat``, ``lon``,
        ``start_timestamp``, ``end_timestamp``, ``duration_minutes``, ``date``, ``day_of_week``, and the
        placeholders ``purpose="UNKNOWN"``, ``main_mode="UNKNOWN"`` and ``weight=1.0``.

    Raises
    ------
    ValueError
        For a missing column, a non-positive speed or a negative detour factor.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import cdr_to_visitation_df
    >>> cdr = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1"],
    ...         "timestamp": pd.to_datetime(
    ...             ["2020-01-01 08:00", "2020-01-01 08:15", "2020-01-01 09:00", "2020-01-01 10:00"]
    ...         ),
    ...         "venueId": ["home", "home", "work", "home"],
    ...         "lat": [0.0, 0.0, 0.01, 0.0],
    ...         "long": [0.0, 0.0, 0.01, 0.0],
    ...     }
    ... )
    >>> result = cdr_to_visitation_df(cdr)
    >>> preview = result[["user_id", "area", "start_timestamp", "end_timestamp", "duration_minutes"]]
    >>> print(preview.round({"duration_minutes": 2}).to_string(index=False))
    user_id area     start_timestamp              end_timestamp  duration_minutes
         u1 home 2020-01-01 08:00:00 2020-01-01 08:57:44.132898             57.74
         u1 work 2020-01-01 09:00:00 2020-01-01 09:57:44.132898             57.74
         u1 home 2020-01-01 10:00:00                        NaT               NaN
    """
    _validate_travel_parameters(avg_speed_kmh, circuity)

    df = _from_native(unwrap_native(trajectory_df)).with_row_index(ROW_ORDER_COL)
    _require_columns(df, [user_id_column, timestamp_column, venue_column, lat_column, lon_column])

    source = df
    df = _plain_ids(_drop_null_datetimes(df, timestamp_column), user_id_column, venue_column)
    df = _skip_missing_coordinates(df, lat_column, lon_column)
    df = (
        _parsed_datetimes(df, timestamp_column)
        .select([user_id_column, timestamp_column, venue_column, lat_column, lon_column, ROW_ORDER_COL])
        .drop_nulls(subset=[user_id_column, venue_column, lat_column, lon_column])
        .sort(user_id_column, timestamp_column, ROW_ORDER_COL)
        .with_columns(
            nw.col(lat_column).cast(nw.Float64),
            nw.col(lon_column).cast(nw.Float64),
        )
        .drop(ROW_ORDER_COL)
    )

    if len(df) == 0:
        return _empty_like(df, _VISITATION_COLUMNS)

    _, group_ends = _build_presorted_user_ends(len(df), _uid_arrow(df, user_id_column))

    user_values = df.get_column(user_id_column).to_list()
    venues = df.get_column(venue_column).to_list()
    lats = df.get_column(lat_column).to_list()
    lons = df.get_column(lon_column).to_list()
    timestamps_s = _timestamp_seconds(df, timestamp_column)
    local_timestamps_s = _timestamp_seconds(_as_local_time(df, timestamp_column), timestamp_column)

    starts, ends, _, has_end_timestamp = _cdr_visitation_stays(
        _stable_codes(venues),
        timestamps_s,
        group_ends,
    )

    if not starts:
        return _empty_like(df, _VISITATION_COLUMNS)

    stay_lats = [float(np.median(lats[start:end])) for start, end in zip(starts, ends)]
    stay_lons = [float(np.median(lons[start:end])) for start, end in zip(starts, ends)]
    travel_pair_indices = [i for i, has_end in enumerate(has_end_timestamp) if has_end]
    estimated_travel_minutes = _cdr_approx_travel_minutes(
        [stay_lats[i] for i in travel_pair_indices],
        [stay_lons[i] for i in travel_pair_indices],
        [stay_lats[i + 1] for i in travel_pair_indices],
        [stay_lons[i + 1] for i in travel_pair_indices],
        avg_speed_kmh,
        circuity,
    )
    travel_minutes_by_stay = dict(zip(travel_pair_indices, estimated_travel_minutes))

    out: dict[str, list[object]] = {col: [] for col in _VISITATION_COLUMNS}
    for stay_idx, (start, end, has_end) in enumerate(zip(starts, ends, has_end_timestamp)):
        start_dt = _ts_to_dt(timestamps_s[start])
        local_start = _ts_to_dt(local_timestamps_s[start])
        if has_end:
            next_start_ts_s = timestamps_s[end]
            last_origin_ts_s = timestamps_s[end - 1]
            observed_gap_minutes = max((next_start_ts_s - last_origin_ts_s) / 60.0, 0.0)
            travel_minutes = min(travel_minutes_by_stay[stay_idx], observed_gap_minutes)
            end_ts_s = next_start_ts_s - travel_minutes * 60.0
            end_dt = _ts_to_dt(end_ts_s)
            duration = max((end_ts_s - timestamps_s[start]) / 60.0, 0.0)
        else:
            end_dt = None
            duration = float("nan")

        out["user_id"].append(user_values[start])
        out["area"].append(venues[start])
        out["lat"].append(stay_lats[stay_idx])
        out["lon"].append(stay_lons[stay_idx])
        out["start_timestamp"].append(start_dt)
        out["end_timestamp"].append(end_dt)
        out["duration_minutes"].append(duration)
        out["date"].append(_date_midnight(local_start))
        out["day_of_week"].append(local_start.strftime("%A").lower())
        out["purpose"].append("UNKNOWN")
        out["main_mode"].append("UNKNOWN")
        out["weight"].append(1.0)

    visits = nw.from_dict(out, backend=df.implementation).to_native()
    if source.implementation is nw.Implementation.PYARROW and user_id_column in source.columns:
        visits = _restore_ids(visits, source.rename({user_id_column: "user_id"}), "user_id")
    return visits


def cdr_to_trips_df(
    visitation_df: IntoDataFrame,
    user_id_column: str = "user_id",
    avg_speed_kmh: float = 50.0,
    circuity: float = 1.2,
) -> IntoDataFrame:
    """Derive a CDR trips dataframe from ``cdr_to_visitation_df`` output.

    1. Sort the stays by user and start time.
    2. Make a trip from every stay that has an end time to the same user's next stay.
    3. Take the estimated travel time as its duration, capped at the gap between the two stays.
    4. Set the arrival to the next stay's start and the departure to arrival minus duration.

    Gaps and durations follow the instants. With time-zone-aware timestamps the output ones are naive UTC, while
    ``date`` and ``day_of_week`` are those of the local calendar. Naive timestamps, such as those
    `cdr_to_visitation_df` returns, are read as they are.

    Parameters
    ----------
    visitation_df : dataframe
        Visitation dataframe produced by `cdr_to_visitation_df`.
    user_id_column : str, optional
        Column containing user IDs.
    avg_speed_kmh : float, optional
        Assumed average travel speed, in km/h.
    circuity : float, optional
        Detour factor applied to the straight-line distance.

    Returns
    -------
    DataFrame
        One row per trip, in the input backend, with columns ``user_id``, ``trip_number`` (from 1 per user), the
        origin and destination ``lat``/``lon``/``area``, ``start_timestamp``, ``end_timestamp``,
        ``duration_minutes``, ``Purpose_D`` (the destination stay's purpose), ``main_mode="UNKNOWN"``, ``date``
        and ``day_of_week``.

    Raises
    ------
    ValueError
        For a missing column, a non-positive speed or a negative detour factor.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import cdr_to_trips_df, cdr_to_visitation_df
    >>> cdr = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1"],
    ...         "timestamp": pd.to_datetime(
    ...             ["2020-01-01 08:00", "2020-01-01 08:15", "2020-01-01 09:00", "2020-01-01 10:00"]
    ...         ),
    ...         "venueId": ["home", "home", "work", "home"],
    ...         "lat": [0.0, 0.0, 0.01, 0.0],
    ...         "long": [0.0, 0.0, 0.01, 0.0],
    ...     }
    ... )
    >>> visits = cdr_to_visitation_df(cdr)
    >>> result = cdr_to_trips_df(visits)
    >>> preview = result[["user_id", "trip_number", "origin_area", "destination_area", "duration_minutes"]]
    >>> print(preview.round({"duration_minutes": 2}).to_string(index=False))
    user_id  trip_number origin_area destination_area  duration_minutes
         u1            1        home             work              2.26
         u1            2        work             home              2.26
    """
    _validate_travel_parameters(avg_speed_kmh, circuity)

    df = _from_native(visitation_df).with_row_index(ROW_ORDER_COL)
    _require_columns(
        df,
        [
            user_id_column,
            "area",
            "lat",
            "lon",
            "start_timestamp",
            "end_timestamp",
            "purpose",
        ],
    )

    source = df
    df = _plain_ids(_drop_null_datetimes(df, "start_timestamp"), user_id_column, "area")
    df = _parsed_datetimes(df, "start_timestamp", "end_timestamp")
    df = _skip_missing_coordinates(df, "lat", "lon").drop_nulls(subset=["lat", "lon"])
    df = df.sort(user_id_column, "start_timestamp", ROW_ORDER_COL).drop(ROW_ORDER_COL)

    if len(df) == 0:
        return _empty_like(df, _TRIPS_COLUMNS)

    _, group_ends = _build_presorted_user_ends(len(df), _uid_arrow(df, user_id_column))

    users = df.get_column(user_id_column).to_list()
    areas = df.get_column("area").to_list()
    lats = df.get_column("lat").to_list()
    lons = df.get_column("lon").to_list()
    purposes = df.get_column("purpose").to_list()
    start_timestamps_s = _timestamp_seconds(df, "start_timestamp")

    has_departure = (
        df.select((~nw.col("end_timestamp").is_null()).alias("__has_departure__"))
        .get_column("__has_departure__")
        .to_list()
    )
    end_timestamps_s = (
        df.with_columns(
            nw.when(nw.col("end_timestamp").is_null())
            .then(None)
            .otherwise(nw.col("end_timestamp").dt.timestamp("ms") / 1000.0)
            .alias("__fastmob_end_ts_s__")
        )
        .get_column("__fastmob_end_ts_s__")
        .to_list()
    )

    origins, destinations = _cdr_trip_indices(has_departure, group_ends)
    if not origins:
        return _empty_like(df, _TRIPS_COLUMNS)

    estimated_travel_minutes = _cdr_approx_travel_minutes(
        [lats[i] for i in origins],
        [lons[i] for i in origins],
        [lats[i] for i in destinations],
        [lons[i] for i in destinations],
        avg_speed_kmh,
        circuity,
    )

    # Each trip leaves at its arrival minus the travel time, which is capped at the gap between the two stays.
    durations = [
        min(travel_minutes, max((start_timestamps_s[dest] - end_timestamps_s[origin]) / 60.0, 0.0))
        for origin, dest, travel_minutes in zip(origins, destinations, estimated_travel_minutes)
    ]
    departures_s = [start_timestamps_s[dest] - duration * 60.0 for dest, duration in zip(destinations, durations)]
    instants_us = np.round(np.array(departures_s) * 1e6).astype(np.int64)
    offsets_s = _offsets_at(df, "start_timestamp", instants_us) / 1e6

    out: dict[str, list[object]] = {col: [] for col in _TRIPS_COLUMNS}
    trip_counts: dict[Hashable, int] = {}
    for origin_idx, dest_idx, duration, departure_s, offset_s in zip(
        origins, destinations, durations, departures_s, offsets_s.tolist()
    ):
        arrival_s = start_timestamps_s[dest_idx]
        departure_dt = _ts_to_dt(departure_s)
        local_departure = _ts_to_dt(departure_s + offset_s)
        user_id = users[origin_idx]
        user_key = _hashable(user_id)
        trip_counts[user_key] = trip_counts.get(user_key, 0) + 1

        out["user_id"].append(user_id)
        out["trip_number"].append(trip_counts[user_key])
        out["origin_lat"].append(lats[origin_idx])
        out["origin_lon"].append(lons[origin_idx])
        out["origin_area"].append(areas[origin_idx])
        out["destination_lat"].append(lats[dest_idx])
        out["destination_lon"].append(lons[dest_idx])
        out["destination_area"].append(areas[dest_idx])
        out["start_timestamp"].append(departure_dt)
        out["end_timestamp"].append(_ts_to_dt(arrival_s))
        out["duration_minutes"].append(duration)
        out["Purpose_D"].append(purposes[dest_idx])
        out["main_mode"].append("UNKNOWN")
        out["date"].append(_date_midnight(local_departure))
        out["day_of_week"].append(local_departure.strftime("%A").lower())

    trips = nw.from_dict(out, backend=df.implementation).to_native()
    if source.implementation is nw.Implementation.PYARROW and user_id_column in source.columns:
        trips = _restore_ids(trips, source.rename({user_id_column: "user_id"}), "user_id")
    return trips
