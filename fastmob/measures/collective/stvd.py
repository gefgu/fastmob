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

from typing import Any

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import mean_area_volume_arrow as _mean_area_volume_arrow
from fastmob.core.locations_dataframe import Locations
from fastmob.core.staypoints_dataframe import Staypoints
from fastmob.utils._arrow import _as_arrow
from fastmob.utils._columns import LOCATION_CANDIDATES, TIMESTAMP_CANDIDATES, USER_ID_CANDIDATES, _pick_existing_column
from fastmob.utils._grouping import _factorize_arrow_values
from fastmob.utils._time import _strip_time_zone, _with_datetime_column

_END_TIMESTAMP_CANDIDATES: list[str] = ["end_timestamp", "end_time"]


def _arrow_array(values: Any) -> pa.Array:
    values = _as_arrow(values)
    return values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values


def _mean_area_volume_native(
    nw_df: nw.DataFrame,
    area_col: str,
    user_id_col: str,
    start_col: str,
    end_col: str,
) -> Any:
    """Aggregate via the Arrow/Rust kernel. Only the compact result is
    materialized in Python so the historical string-based ordering is
    preserved exactly.
    """
    nw_df = _strip_time_zone(_with_datetime_column(nw_df, start_col), start_col)
    nw_df = _strip_time_zone(_with_datetime_column(nw_df, end_col), end_col)
    nw_df = nw_df.with_columns(
        nw.col(start_col).cast(nw.Datetime("us")),
        nw.col(end_col).cast(nw.Datetime("us")),
    )

    area_values = _arrow_array(nw_df.get_column(area_col).to_arrow())
    user_values = _arrow_array(nw_df.get_column(user_id_col).to_arrow())
    starts = _arrow_array(nw_df.get_column(start_col).to_arrow())
    ends = _arrow_array(nw_df.get_column(end_col).to_arrow())

    area_codes, area_representatives = _factorize_arrow_values(area_values, sort=False)
    user_codes, _ = _factorize_arrow_values(user_values, sort=False)
    raw_areas, raw_minutes, raw_means = _mean_area_volume_arrow(area_codes, user_codes, starts, ends)
    area_lookup = pc.take(area_values, area_representatives)
    areas = pc.take(area_lookup, _arrow_array(raw_areas)).to_pylist()
    means = _arrow_array(raw_means).to_pylist()

    # Vectorized "HH:MM" formatting: output cardinality (area x time-bin) can
    # reach the millions at scale, and a per-row f-string loop was measured to
    # cost roughly as much as the Rust aggregation kernel itself at that size.
    minutes_arr = _arrow_array(raw_minutes)
    hours = pc.divide(minutes_arr, 60)
    remainder_minutes = pc.subtract(minutes_arr, pc.multiply(hours, 60))
    time_bins = pc.binary_join_element_wise(
        pc.utf8_zfill(pc.cast(hours, pa.string()), 2),
        pc.utf8_zfill(pc.cast(remainder_minutes, pa.string()), 2),
        ":",
    ).to_pylist()

    rows = list(zip(areas, time_bins, means))
    rows.sort(key=lambda row: (str(row[0]), row[1]))
    return nw.from_dict(
        {
            "area": [row[0] for row in rows],
            "time_bin": [row[1] for row in rows],
            "mean_volume": [row[2] for row in rows],
        },
        backend=nw_df.implementation,
    ).to_native()


def mean_area_volume(
    visits: Any,
    *,
    area_col: str | None = None,
    user_id_col: str | None = None,
    start_col: str | None = None,
    end_col: str | None = None,
) -> Any:
    """Mean user volume per area and 10-minute time bin, averaged across days of the week.

    For each area the function:

    1. Expands each stay into 10-minute presence slots.
    2. Counts unique users per slot per calendar date.
    3. Averages counts over dates for each day-of-week.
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
    pandas or Polars DataFrame
        Same backend as input. Columns: ``area``, ``time_bin`` (``"HH:MM"``),
        ``mean_volume``. Rows where ``mean_volume == 0`` are excluded.
        Sorted by ``(area, time_bin)``.

    Raises
    ------
    ValueError
        If any required column cannot be detected.

    Notes
    -----
    - A stay where ``start == end`` produces exactly one bin (the floored start).
    - A stay where ``start > end`` produces no bins and is silently skipped.
    - Stays spanning midnight are handled correctly: bins are attributed to the
      date on which each bin falls.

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

    if area_col is None:
        area_col = _pick_existing_column(cols, LOCATION_CANDIDATES)
    if user_id_col is None:
        user_id_col = _pick_existing_column(cols, USER_ID_CANDIDATES)
    if start_col is None:
        start_col = _pick_existing_column(cols, TIMESTAMP_CANDIDATES)
    if end_col is None:
        end_col = _pick_existing_column(cols, _END_TIMESTAMP_CANDIDATES)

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
        return nw.from_dict(
            {"area": [], "time_bin": [], "mean_volume": []},
            backend=nw_df.implementation,
        ).to_native()

    return _mean_area_volume_native(nw_df, area_col, user_id_col, start_col, end_col)


def build_stvd(
    staypoints: Staypoints | Any,
    locations: Locations,
    *,
    location_id_col: str = "location_id",
) -> Any:
    """Aggregate staypoints against a global Locations catalogue into an STVD frame.

    Combines `mean_area_volume` (per-location, per-time-bin mean visitor volume) with
    each location's centroid from ``locations``, producing the ``(location_id, time_bin,
    mean_volume, center_lat, center_lng)`` shape `fastmob.measures.evaluation.stvd_emd`
    consumes directly. Call this once per side against the *same* ``locations`` catalogue so
    the two resulting distributions are defined over the same physical places, then compare
    them with ``stvd_emd``.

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
    sp = staypoints if isinstance(staypoints, Staypoints) else Staypoints(staypoints)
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

    return volume_nw.join(loc_nw, on="location_id", how="left").to_native()
