"""Activity-purpose inference: flag stops that are activities and label each user's home and work locations.

Ported from trackintel's ``create_activity_flag`` (``analysis/labelling.py``), a scoped version of
``location_identifier(method="freq")`` (``analysis/location_identification.py``) and transbigdata's
``mobile_identify_home``/``mobile_identify_work`` night/day-duration heuristic. It reads the Staypoints and
Locations tables (one row per stop or per user-location, never per GPS fix), so plain Narwhals is enough.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import narwhals as nw

from fastmob.preprocessing._transport_mode import _as_native_and_wrapper
from fastmob.utils._common import (
    _drop_null_datetimes,
    _from_native,
    _in_backend_of,
    _own_data,
    _plain_ids,
    _restore_ids,
    _with_datetime_column,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core import Locations, Staypoints


def _duration_minutes(started_at_col: str, finished_at_col: str) -> nw.Expr:
    """Expression for the dwell time of each stop, in minutes."""
    return (nw.col(finished_at_col).dt.timestamp("ms") - nw.col(started_at_col).dt.timestamp("ms")) / 60000.0


@overload
def create_activity_flag(staypoints: Staypoints, method: str = ..., time_threshold_min: float = ...) -> Staypoints: ...


@overload
def create_activity_flag(
    staypoints: IntoDataFrame, method: str = ..., time_threshold_min: float = ...
) -> IntoDataFrame: ...


def create_activity_flag(
    staypoints: Staypoints | IntoDataFrame,
    method: str = "time_threshold",
    time_threshold_min: float = 15.0,
) -> Staypoints | IntoDataFrame:
    """Flag each staypoint as a genuine "activity" (vs. a transient stop) by dwell time.

    A staypoint is an activity when ``finished_at - started_at`` is at least ``time_threshold_min`` minutes.

    Parameters
    ----------
    staypoints : Staypoints or dataframe
        Stops with ``started_at``/``finished_at`` columns (or the `Staypoints` wrapper's own column names).
    method : str, optional
        Only ``"time_threshold"`` is implemented.
    time_threshold_min : float, optional
        Minimum dwell time, in minutes, to count as an activity. Default 15.

    Returns
    -------
    Staypoints or dataframe
        The input, as the same type, with a boolean ``activity`` column, null for a stay without a start or an end.

    Raises
    ------
    ValueError
        For an unknown ``method``.

    References
    ----------
    - Martin, F. et al. (2023) trackintel: ``create_activity_flag``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import create_activity_flag
    >>> stops = pd.DataFrame({
    ...     "started_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 08:05", "2020-01-01 10:00"]),
    ... })
    >>> create_activity_flag(stops)["activity"].tolist()
    [False, True]
    """
    if method != "time_threshold":
        raise ValueError(f"unknown activity-flag method: {method!r}; choose from ['time_threshold']")

    native_df, wrapper = _as_native_and_wrapper(staypoints)
    started_at_col = getattr(wrapper, "started_at_col", "started_at")
    finished_at_col = getattr(wrapper, "finished_at_col", "finished_at")

    nw_df = _from_native(native_df)
    nw_df = _with_datetime_column(nw_df, started_at_col)
    nw_df = _with_datetime_column(nw_df, finished_at_col)
    is_activity = _duration_minutes(started_at_col, finished_at_col) >= time_threshold_min
    nw_df = nw_df.with_columns(is_activity.alias("activity"))
    result_native = nw_df.to_native()
    if nw_df.implementation.is_pandas_like():
        # pandas compares a missing duration as False, where the other backends give null.
        timed = ~(nw_df.get_column(started_at_col).is_null() | nw_df.get_column(finished_at_col).is_null())
        if not timed.all():
            flags = nw_df.get_column("activity").to_native().astype("boolean").where(timed.to_numpy())
            flags = nw.from_native(flags, series_only=True)
            result_native = nw_df.with_columns(flags.alias("activity")).to_native()

    result_native = _own_data(result_native, "activity")
    if wrapper is not None:
        from fastmob.core.staypoints_dataframe import Staypoints

        return Staypoints(
            result_native,
            uid_col=wrapper.uid_col,
            lat_col=wrapper.lat_col,
            lng_col=wrapper.lng_col,
            started_at_col=started_at_col,
            finished_at_col=finished_at_col,
            parameters=wrapper.parameters,
        )
    return result_native


create_activity_flag.__module__ = "fastmob.preprocessing"


def _longest_dwell_location(
    per_location: nw.DataFrame, uid_col: str, minutes_col: str, output_col: str
) -> nw.DataFrame:
    """Pick each user's location with the most minutes in ``minutes_col``.

    1. Keep the rows that reach their user's maximum, provided it is above zero.
    2. Break ties with the smallest ``location_id``.

    Parameters
    ----------
    per_location : narwhals.DataFrame
        One row per user and location, with ``uid_col``, ``location_id`` and ``minutes_col``.
    uid_col : str
        User column.
    minutes_col : str
        Column to maximise.
    output_col : str
        Name given to the chosen location ids.

    Returns
    -------
    narwhals.DataFrame
        ``uid_col`` and ``output_col``; users whose maximum is zero are absent.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> table = pd.DataFrame({"uid": [1, 1, 2], "location_id": [5, 3, 7], "night_min": [60.0, 60.0, 0.0]})
    >>> per_location = nw.from_native(table, eager_only=True)
    >>> _longest_dwell_location(per_location, "uid", "night_min", "home_location_id").rows()
    [(1, 3)]
    """
    return (
        per_location.with_columns(nw.col(minutes_col).max().over(uid_col).alias("__max_minutes__"))
        .filter((nw.col(minutes_col) == nw.col("__max_minutes__")) & (nw.col(minutes_col) > 0))
        .group_by(uid_col)
        .agg(nw.col("location_id").min().alias(output_col))
    )


def identify_locations(
    locations: Locations,
    staypoints: Staypoints,
    method: str = "freq",
    night_start_hour: int = 22,
    night_end_hour: int = 6,
    work_start_hour: int = 8,
    work_end_hour: int = 18,
) -> Locations:
    """Label each user's recurring `Locations` as ``"home"``, ``"work"``, or ``"other"``.

    1. Count each stop as night time or weekday daytime according to the hour it **started**; its whole duration
       goes to that class.
    2. Per user, ``"home"`` is the location with the most night minutes.
    3. ``"work"`` is the location, other than home, with the most Monday-to-Friday daytime minutes.
    4. Every other location is ``"other"``.

    Ties go to the smallest ``location_id``. A user with no night (or daytime) dwell gets no home (or work).

    Parameters
    ----------
    locations : Locations
        User-scoped locations generated from ``staypoints`` (`Staypoints.generate_user_locations`), so that
        ``location_id`` values line up.
    staypoints : Staypoints
        The stops, with user and ``location_id`` columns (the enriched `Staypoints` returned alongside
        ``locations``).
    method : str, optional
        Only ``"freq"`` is implemented (the steps above).
    night_start_hour : int, optional
        First hour of the night (0-23). Default 22.
    night_end_hour : int, optional
        First hour after the night (0-23). Default 6.
    work_start_hour : int, optional
        First working hour (0-23). Default 8.
    work_end_hour : int, optional
        First hour after work (0-23). Default 18.

    Returns
    -------
    Locations
        A copy of ``locations`` with a ``purpose`` column.

    Raises
    ------
    ValueError
        For an unknown ``method``, global ``locations``, or staypoints without a user or ``location_id`` column.

    References
    ----------
    - Martin, F. et al. (2023) trackintel: ``location_identifier(method="FREQ")``.
    - transbigdata: ``mobile_identify_home``/``mobile_identify_work``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.preprocessing import identify_locations
    >>> stops = Staypoints(pd.DataFrame({
    ...     "uid": ["a", "a"], "location_id": [0, 1], "lat": [0.0, 1.0], "lng": [0.0, 0.0],
    ...     "started_at": pd.to_datetime(["2020-01-06 22:00", "2020-01-07 09:00"]),
    ...     "finished_at": pd.to_datetime(["2020-01-07 06:00", "2020-01-07 17:00"]),
    ... }), uid_col="uid")
    >>> places = Locations(pd.DataFrame({
    ...     "uid": ["a", "a"], "location_id": [0, 1], "center_lat": [0.0, 1.0], "center_lng": [0.0, 0.0],
    ... }), uid_col="uid")
    >>> identify_locations(places, stops)["purpose"].tolist()
    ['home', 'work']
    """
    if method != "freq":
        raise ValueError(f"unknown location-identification method: {method!r}; choose from ['freq']")

    from fastmob.core.locations_dataframe import Locations

    if locations.scope != "user":
        raise ValueError("identify_locations only supports user-scoped Locations; purposes are user-specific")

    uid_col = staypoints.uid_col
    if uid_col is None:
        raise ValueError("identify_locations requires staypoints to have a uid column")

    stops = _from_native(staypoints.df)
    if "location_id" not in stops.columns:
        raise ValueError("identify_locations requires staypoints to have a 'location_id' column")

    started_at_col = staypoints.started_at_col
    finished_at_col = staypoints.finished_at_col
    stops = _drop_null_datetimes(_plain_ids(stops, uid_col), started_at_col)
    stops = _with_datetime_column(stops, started_at_col)
    stops = _with_datetime_column(stops, finished_at_col)

    duration_min = _duration_minutes(started_at_col, finished_at_col)
    hour = nw.col(started_at_col).dt.hour()
    weekday = nw.col(started_at_col).dt.weekday()

    is_night = (hour >= night_start_hour) | (hour < night_end_hour)
    is_workday_daytime = (weekday <= 5) & (hour >= work_start_hour) & (hour < work_end_hour)

    per_location = (
        stops.filter(~nw.col("location_id").is_null())
        .with_columns(
            (duration_min * is_night.cast(nw.Float64)).alias("__night_min__"),
            (duration_min * is_workday_daytime.cast(nw.Float64)).alias("__work_min__"),
        )
        .group_by([uid_col, "location_id"])
        .agg(
            nw.col("__night_min__").sum().alias("night_min"),
            nw.col("__work_min__").sum().alias("work_min"),
        )
    )

    home = _longest_dwell_location(per_location, uid_col, "night_min", "home_location_id")
    not_home = per_location.join(home, on=uid_col, how="left").filter(
        nw.col("location_id") != nw.col("home_location_id").fill_null(-1)
    )
    work = _longest_dwell_location(not_home, uid_col, "work_min", "work_location_id")

    # The catalogue may call its columns differently from the staypoints.
    location_col = locations.location_id_col
    if locations.uid_col != uid_col:
        home, work = home.rename({uid_col: locations.uid_col}), work.rename({uid_col: locations.uid_col})
    source = _from_native(locations.df)
    catalogue = _plain_ids(source, locations.uid_col)
    home, work = _in_backend_of(home, catalogue), _in_backend_of(work, catalogue)
    labeled = (
        catalogue.join(home, on=locations.uid_col, how="left")
        .join(work, on=locations.uid_col, how="left")
        .with_columns(
            nw.when(nw.col(location_col) == nw.col("home_location_id"))
            .then(nw.lit("home"))
            .otherwise(
                nw.when(nw.col(location_col) == nw.col("work_location_id"))
                .then(nw.lit("work"))
                .otherwise(nw.lit("other"))
            )
            .alias("purpose")
        )
        .drop("home_location_id", "work_location_id")
    )

    return Locations(
        _restore_ids(labeled.to_native(), source, locations.uid_col),
        uid_col=locations.uid_col,
        location_id_col=location_col,
        center_lat_col=locations.center_lat_col,
        center_lng_col=locations.center_lng_col,
        scope="user",
        scheme=locations.scheme,
    )


identify_locations.__module__ = "fastmob.preprocessing"
