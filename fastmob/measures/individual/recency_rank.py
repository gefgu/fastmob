from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import recency_rank_presorted, recency_rank_values_indexed
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _skip_missing_coordinates,
    _timestamp_arrow,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from .frequency_rank import _ranked_location_frame, _RankedLocations


def recency_rank(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the recency rank of each distinct location for every user.

    The recency rank ``K_s(r_i)`` of location ``r_i`` is 1 if it is the most
    recently visited location, 2 if it is the second-most recently visited, and
    so on.

    1. Resolves the column names, casts the coordinates to ``Float64`` and parses the datetimes.
       Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user in time order, in place when they are already stored that way with
       finite coordinates, else through an index.
    3. In Rust, reads each user's rows from the latest and numbers each new exact ``(lat, lng)``
       pair from 1, so a place counts by its latest visit.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        One row per user and location with columns
        ``[uid_col, lat_col, lng_col, "recency_rank"]`` (without the uid column for a single
        individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import recency_rank
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
    ...     "lat": [0.0, 1.0, 0.0],
    ...     "lng": [0.0, 1.0, 0.0],
    ... })
    >>> print(recency_rank(traj).to_string(index=False))
     uid  lat  lng  recency_rank
       1  0.0  0.0             1
       1  1.0  1.0             2

    References
    ----------
    - [BDEM2015] Barbosa, H., de Lima-Neto, F. B., Evsukoff, A., Menezes, R. (2015) The effect of recency to human mobility, EPJ Data Science 4(21), https://epjdatascience.springeropen.com/articles/10.1140/epjds/s13688-015-0059-8
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _drop_null_datetimes(df, datetime_col)
    df = _skip_missing_coordinates(df, lat_col, lng_col)
    df = _with_datetime_column(df, datetime_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), _timestamp_arrow(df, datetime_col), coordinates=(lats, lngs)
    )
    if indices is None:
        raw = recency_rank_presorted(lats, lngs, ends)
    else:
        raw = recency_rank_values_indexed(lats, lngs, indices, ends)

    return _ranked_location_frame(df, uid_col, uid_values, lat_col, lng_col, _RankedLocations(*raw), "recency_rank")
