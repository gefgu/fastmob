"""Spatio-temporal volume distribution (STVD): mean area volume + Locations-joined builder.

``mean_area_volume`` aggregates raw visit rows into a per-area, per-time-bin mean volume.
``build_stvd`` wraps it for the `Staypoints`/`Locations` hierarchy: it aggregates a
`Staypoints` table keyed on a global `Locations` catalogue's location IDs, then joins in
each location's centroid, producing the exact ``(location_id, time_bin, mean_volume,
center_lat, center_lng)`` shape `fastmob.measures.evaluation.stvd_emd` expects. Call it
once per side (e.g. two time periods, or observed vs. simulated) against the same `Locations`
catalogue, then compare the two results with ``stvd_emd``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import mean_area_volume_arrow as _mean_area_volume_arrow
from fastmob.core.staypoints_dataframe import Staypoints
from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _as_naive_microseconds,
    _detect_visit_columns,
    _drop_null_datetimes,
    _empty_like,
    _factorize_arrow_values,
    _in_backend_of,
    _present_mask,
)
from fastmob.utils._local_time import _split_at_clock_changes

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.locations_dataframe import Locations


def _hhmm(minutes: pa.Array) -> pa.Array:
    """Format minutes since midnight as ``"HH:MM"`` strings.

    Uses Arrow compute functions: the output (areas x time bins) can reach millions of rows, where formatting row by
    row in Python was measured to cost about as much as the Rust aggregation.
    """
    hours = pc.divide(minutes, 60)
    remainder = pc.subtract(minutes, pc.multiply(hours, 60))
    return pc.binary_join_element_wise(
        pc.utf8_zfill(pc.cast(hours, pa.string()), 2),
        pc.utf8_zfill(pc.cast(remainder, pa.string()), 2),
        ":",
    )


def _aggregate_mean_area_volume(
    nw_df: nw.DataFrame,
    area_col: str,
    user_id_col: str,
    start_col: str,
    end_col: str,
) -> IntoDataFrame:
    """Run the Rust aggregation on a non-empty visit table and build the result.

    1. Drop the rows without a timestamp (with a warning) or without an area (null or NaN).
       Then parse both timestamps and keep their local clock time, in microseconds, splitting the stays that go
       through a daylight saving change (`_split_at_clock_changes`).
    2. Replace areas and users by codes and aggregate them in Rust.
    3. Map the area codes back, format the time bins and sort by ``(str(area), time_bin)``.

    Parameters
    ----------
    nw_df : narwhals.DataFrame
        One row per stay.
    area_col : str
        Area column.
    user_id_col : str
        User-ID column.
    start_col : str
        Stay start column.
    end_col : str
        Stay end column.

    Returns
    -------
    dataframe
        ``area``, ``time_bin`` and ``mean_volume`` in the backend of ``nw_df``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> stay = pd.to_datetime(["2020-01-01 08:00"])
    >>> visits = nw.from_native(
    ...     pd.DataFrame({"area": ["home"], "uid": [1], "start": stay, "end": stay}), eager_only=True
    ... )
    >>> _aggregate_mean_area_volume(visits, "area", "uid", "start", "end")["time_bin"].tolist()
    ['08:00']
    """
    nw_df = _drop_null_datetimes(nw_df, start_col, end_col)
    has_area = _present_mask(_as_arrow(nw_df.get_column(area_col)))
    if not pc.all(has_area, min_count=0).as_py():
        nw_df = nw_df.filter(_arrow_series(nw_df, "__has_area__", has_area))
    if len(nw_df) == 0:
        return _empty_like(nw_df, ["area", "time_bin", "mean_volume"])
    # A stay across a daylight saving change is split there, so that its bins are the clock times that happened.
    nw_df = _as_naive_microseconds(_split_at_clock_changes(nw_df, start_col, end_col), start_col, end_col)

    area_codes, area_labels = _factorize_arrow_values(_as_arrow(nw_df.get_column(area_col)), sort=False)
    user_codes, _ = _factorize_arrow_values(_as_arrow(nw_df.get_column(user_id_col)), sort=False, labels=False)
    starts = _as_arrow(nw_df.get_column(start_col))
    ends = _as_arrow(nw_df.get_column(end_col))
    raw_areas, raw_minutes, raw_means = _mean_area_volume_arrow(area_codes, user_codes, starts, ends)

    areas = pc.take(area_labels, _as_arrow(raw_areas)).to_pylist()
    time_bins = _hhmm(_as_arrow(raw_minutes)).to_pylist()
    means = _as_arrow(raw_means).to_pylist()
    # Sorted in Python: areas order by their string form, whatever their type.
    rows = sorted(zip(areas, time_bins, means), key=lambda row: (str(row[0]), row[1]))
    return nw.from_dict(
        {
            "area": [row[0] for row in rows],
            "time_bin": [row[1] for row in rows],
            "mean_volume": [row[2] for row in rows],
        },
        backend=nw_df.implementation,
    ).to_native()


def mean_area_volume(
    visits: IntoDataFrame,
    *,
    area_col: str | None = None,
    user_id_col: str | None = None,
    start_col: str | None = None,
    end_col: str | None = None,
) -> IntoDataFrame:
    """Mean user volume per area and 10-minute time bin, averaged across days of the week.

    For each area the function:

    1. Expands each stay into 10-minute presence slots.
    2. Counts unique users per slot per calendar date.
    3. Averages counts over dates for each day-of-week (the dates of that weekday on which the area was visited).
    4. Averages the 7 day-of-week means (missing days contribute 0).

    Parameters
    ----------
    visits : dataframe
        Any Narwhals-compatible eager dataframe with one row per stay event.
    area_col : str or None, optional
        Area column name. Auto-detected from ``LOCATION_CANDIDATES`` when None.
    user_id_col : str or None, optional
        User ID column. Auto-detected from ``USER_ID_CANDIDATES`` when None.
    start_col : str or None, optional
        Stay start timestamp. Auto-detected from ``TIMESTAMP_CANDIDATES`` when None.
    end_col : str or None, optional
        Stay end timestamp. Auto-detected from ``["end_timestamp", "end_time"]`` when None.

    Returns
    -------
    dataframe
        Same backend as input. Columns: ``area``, ``time_bin`` (``"HH:MM"``),
        ``mean_volume``. Rows where ``mean_volume == 0`` are excluded.
        Sorted by ``(area, time_bin)``.

    Raises
    ------
    ValueError
        If any required column cannot be detected.

    Notes
    -----
    - A stay without an area (null or NaN) is left out.
    - A stay where ``start == end`` produces exactly one bin (the floored start).
    - A stay that ends in an earlier 10-minute slot than it starts in produces
      no bins and is silently skipped.
    - Stays spanning midnight are handled correctly: bins are attributed to the
      date on which each bin falls.
    - With time-zone-aware timestamps, bins and dates are those of the local clock,
      and a stay covers the clock times that passed during it, also across a
      daylight saving change.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.collective import mean_area_volume
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u2", "u1"],
    ...         "area": ["home", "home", "work"],
    ...         "start_timestamp": pd.to_datetime(
    ...             ["2020-01-01 08:00", "2020-01-01 08:10", "2020-01-01 09:00"]
    ...         ),
    ...         "end_timestamp": pd.to_datetime(
    ...             ["2020-01-01 08:20", "2020-01-01 08:20", "2020-01-01 09:10"]
    ...         ),
    ...     }
    ... )
    >>> result = mean_area_volume(visits)
    >>> print(result.round({"mean_volume": 3}).to_string(index=False))
    area time_bin  mean_volume
    home    08:00        0.143
    home    08:10        0.286
    home    08:20        0.286
    work    09:00        0.143
    work    09:10        0.143
    """
    nw_df = nw.from_native(visits, eager_only=True)
    cols = nw_df.columns

    user_id_col, area_col, _, start_col, end_col = _detect_visit_columns(
        cols, uid_col=user_id_col, location_col=area_col, start_col=start_col, end_col=end_col
    )

    missing = [
        name
        for name, val in [
            ("area", area_col),
            ("user_id", user_id_col),
            ("start_timestamp", start_col),
            ("end_timestamp", end_col),
        ]
        if val is None
    ]
    if missing:
        raise ValueError(f"Could not detect required column(s): {missing}. Available columns: {cols}")

    if len(nw_df) == 0:
        return _empty_like(nw_df, ["area", "time_bin", "mean_volume"])

    return _aggregate_mean_area_volume(nw_df, area_col, user_id_col, start_col, end_col)


def build_stvd(
    staypoints: Staypoints | IntoDataFrame,
    locations: Locations,
    *,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Aggregate staypoints against a global Locations catalogue into an STVD frame.

    Combines `mean_area_volume` (per-location, per-time-bin mean visitor volume) with
    each location's centroid from ``locations``, producing the ``(location_id, time_bin,
    mean_volume, center_lat, center_lng)`` shape `fastmob.measures.evaluation.stvd_emd`
    consumes directly. Call this once per side against the *same* ``locations`` catalogue so
    the two resulting distributions are defined over the same physical places, then compare
    them with ``stvd_emd``.

    1. Validate the staypoints' location IDs against the catalogue. Staypoints without one are left out.
    2. Aggregate them with `mean_area_volume`, using the location as the area.
    3. Join each location's centroid.

    Parameters
    ----------
    staypoints : Staypoints or dataframe
        Staypoints already assigned to ``locations`` (e.g. via
        `Staypoints.generate_global_locations` or
        `Staypoints.associate_global_locations`). Raw dataframes are wrapped in a
        `Staypoints` instance with auto-detected columns.
    locations : Locations
        A global-scope `Locations` catalogue (see `Locations.require_global`).
    location_id_col : str, optional
        Column on ``staypoints`` holding each staypoint's assigned location ID. Default
        ``"location_id"``.

    Returns
    -------
    dataframe
        Same backend as ``staypoints``. Columns: ``location_id``, ``time_bin``,
        ``mean_volume``, ``center_lat``, ``center_lng``.

    Raises
    ------
    ValueError
        If ``locations`` is not global-scoped, or ``staypoints`` references location IDs
        absent from ``locations``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.measures.collective import build_stvd
    >>> staypoints = Staypoints(
    ...     pd.DataFrame(
    ...         {
    ...             "uid": ["u1", "u2"],
    ...             "lat": [0.0, 0.0],
    ...             "lng": [0.0, 0.0],
    ...             "started_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:00"]),
    ...             "finished_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:00"]),
    ...             "location_id": [1, 1],
    ...         }
    ...     )
    ... )
    >>> locations = Locations(
    ...     pd.DataFrame({"location_id": [1], "center_lat": [0.0], "center_lng": [0.0]}),
    ...     scope="global",
    ... )
    >>> build_stvd(staypoints, locations)
       location_id time_bin  mean_volume  center_lat  center_lng
    0            1    08:00     0.285714         0.0         0.0
    """
    sp = Staypoints.coerce(staypoints)
    locations.require_global()
    locations.validate_staypoint_assignments(sp.df, user_id_col=sp.uid_col, location_id_col=location_id_col)

    volume = mean_area_volume(
        sp.df,
        area_col=location_id_col,
        user_id_col=sp.uid_col,
        start_col=sp.started_at_col,
        end_col=sp.finished_at_col,
    )
    volume_nw = nw.from_native(volume, eager_only=True).rename({"area": "location_id"})

    loc_nw = (
        nw.from_native(locations.df, eager_only=True)
        .select([locations.location_id_col, locations.center_lat_col, locations.center_lng_col])
        .rename({locations.location_id_col: "location_id"})
    )
    loc_nw = _in_backend_of(loc_nw, volume_nw)
    # PyArrow refuses to join keys of different types, such as signed volumes to an unsigned H3 catalogue.
    id_type = volume_nw.schema["location_id"]
    if loc_nw.schema["location_id"] != id_type:
        loc_nw = loc_nw.with_columns(nw.col("location_id").cast(id_type))

    return volume_nw.join(loc_nw, on="location_id", how="left").to_native()
