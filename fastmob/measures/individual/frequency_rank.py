from __future__ import annotations

from typing import NamedTuple

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import frequency_rank_indexed, frequency_rank_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _skip_missing_coordinates,
    _take_uid_values,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


class _RankedLocations(NamedTuple):
    """What the frequency-rank and recency-rank kernels return: one row per user and location."""

    latitudes: pa.Array
    longitudes: pa.Array
    ranks: pa.Array
    user_indices: np.ndarray


def _ranked_location_frame(
    df: nw.DataFrame,
    uid_col: str | None,
    uid_values: pa.Array | pa.ChunkedArray | None,
    lat_col: str,
    lng_col: str,
    ranked: _RankedLocations,
    rank_col: str,
) -> IntoDataFrame:
    """Build the ``[uid_col, lat_col, lng_col, rank_col]`` result of a location-ranking measure.

    1. Takes the uid of each row from ``uid_values`` through ``ranked.user_indices``.
    2. Names the columns after the input's and converts them to ``df``'s backend.

    Parameters
    ----------
    df : narwhals.DataFrame
        The measure's input, whose backend the result uses.
    uid_col : str or None
        User-ID column, or None for a single user.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        One uid per user, or None for a single user.
    lat_col : str
        Name of the latitude column.
    lng_col : str
        Name of the longitude column.
    ranked : _RankedLocations
        Kernel output.
    rank_col : str
        Name of the rank column.

    Returns
    -------
    dataframe
        The native dataframe.

    Examples
    --------
    >>> import narwhals as nw, numpy as np, pandas as pd, pyarrow as pa
    >>> df = nw.from_native(pd.DataFrame({"uid": ["a"]}), eager_only=True)
    >>> ranked = _RankedLocations(pa.array([0.0]), pa.array([1.0]), pa.array([1]), np.array([0]))
    >>> list(_ranked_location_frame(df, "uid", pa.array(["a"]), "lat", "lng", ranked, "rank").columns)
    ['uid', 'lat', 'lng', 'rank']
    """
    return _to_user_frame(
        df,
        uid_col,
        _take_uid_values(uid_values, ranked.user_indices),
        {
            lat_col: _as_arrow(ranked.latitudes),
            lng_col: _as_arrow(ranked.longitudes),
            rank_col: _as_arrow(ranked.ranks),
        },
    )


def frequency_rank(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the frequency rank of each distinct location for every user.

    The frequency rank ``K_f(r_i)`` of location ``r_i`` is 1 if it is the
    most frequently visited location, 2 if it is the second-most frequently
    visited, and so on.

    1. Resolves the column names and casts the coordinates to ``Float64``.
       Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user, in place when they are already grouped with finite coordinates,
       else through an index that skips rows without a valid coordinate.
    3. In Rust, counts the visits to each exact ``(lat, lng)`` pair and numbers each user's places
       from 1 by visits; ties go to the smallest latitude, then longitude.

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
        ``[uid_col, lat_col, lng_col, "frequency_rank"]`` (without the uid column for a single
        individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import frequency_rank
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
    ...     "lat": [1.0, 0.0, 0.0],
    ...     "lng": [1.0, 0.0, 0.0],
    ... })
    >>> print(frequency_rank(traj).to_string(index=False))
     uid  lat  lng  frequency_rank
       1  0.0  0.0               1
       1  1.0  1.0               2

    References
    ----------
    - [BDEM2015] Barbosa, H., de Lima-Neto, F. B., Evsukoff, A., Menezes, R. (2015) The effect of recency to human mobility, EPJ Data Science 4(21), https://epjdatascience.springeropen.com/articles/10.1140/epjds/s13688-015-0059-8
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, _, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _skip_missing_coordinates(df, lat_col, lng_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(len(df), _uid_arrow(df, uid_col), coordinates=(lats, lngs))
    if indices is None:
        raw = frequency_rank_presorted(lats, lngs, ends)
    else:
        raw = frequency_rank_indexed(lats, lngs, indices, ends)

    return _ranked_location_frame(df, uid_col, uid_values, lat_col, lng_col, _RankedLocations(*raw), "frequency_rank")
