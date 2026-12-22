from __future__ import annotations

from typing import NamedTuple

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import location_frequency_presorted, location_frequency_values_indexed
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _skip_missing_coordinates,
    _take_uid_values,
    _values_to_list,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


class _LocationFrequencyRows(NamedTuple):
    """What the location-frequency kernels return: one row per user and location, plus rank means."""

    latitudes: pa.Array
    longitudes: pa.Array
    frequencies: pa.Array
    user_indices: np.ndarray
    user_starts: np.ndarray
    user_ends: np.ndarray
    rank_means: pa.Array


def location_frequency(
    traj: IntoDataFrame | BaseDataFrame,
    normalize: bool = True,
    as_ranks: bool = False,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame | list[float]:
    """Return visit frequency for each distinct location per user.

    The visitation frequency :math:`f(r_i)` of location :math:`r_i` for
    individual :math:`u` is the probability of visiting that location
    [SKWB2010], [PF2018]:

    .. math::

        f(r_i) = \\frac{n(r_i)}{n_u}

    where :math:`n(r_i)` is the number of visits to location :math:`r_i` by
    :math:`u`, and :math:`n_u` is the total number of data points in
    :math:`u`'s trajectory.

    1. Resolves the column names and casts the coordinates to ``Float64``.
       Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user, in place when they are already grouped with finite coordinates,
       else through an index that skips rows without a valid coordinate.
    3. In Rust, counts the visits to each exact ``(lat, lng)`` pair and orders each user's places
       by visits (ties by latitude, then longitude).

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    normalize : bool, optional
        When True (default), ``"location_frequency"`` is the share of the user's visits, so each
        user's values sum to 1. When False, it is the visit count.
    as_ranks : bool, optional
        When True, return a list whose element *i* is the mean value of the *i*-th most-visited
        location, averaged over the users with at least *i* locations. Default False.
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
    dataframe or list of float
        With ``as_ranks=False``, one row per user and location with columns
        ``[uid_col, lat_col, lng_col, "location_frequency"]`` (without the uid column for a single
        individual), in the input's backend. With ``as_ranks=True``, the per-rank means.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import location_frequency
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
    ...     "lat": [1.0, 0.0, 0.0, 0.0],
    ...     "lng": [1.0, 0.0, 0.0, 0.0],
    ... })
    >>> print(location_frequency(traj).to_string(index=False))
     uid  lat  lng  location_frequency
       1  0.0  0.0                0.75
       1  1.0  1.0                0.25
    >>> location_frequency(traj, as_ranks=True)
    [0.75, 0.25]

    References
    ----------
    - [SKWB2010] Song, C., Koren, T., Wang, P. & Barabasi, A.L. (2010) Modelling the scaling properties of human mobility. Nature Physics 6, 818-823, https://www.nature.com/articles/nphys1760
    - [PF2018] Pappalardo, L. & Simini, F. (2018) Data-driven generation of spatio-temporal routines in human mobility. Data Mining and Knowledge Discovery 32, 787-829, https://link.springer.com/article/10.1007/s10618-017-0548-4

    See Also
    --------
    frequency_rank : Rank locations by visit frequency (1 = most visited).
    visits_per_location : Total visits per location across all users (collective measure).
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
        raw = location_frequency_presorted(lats, lngs, ends, normalize)
    else:
        raw = location_frequency_values_indexed(lats, lngs, indices, ends, normalize)
    rows = _LocationFrequencyRows(*raw)

    if as_ranks:
        return _values_to_list(rows.rank_means)

    return _to_user_frame(
        df,
        uid_col,
        _take_uid_values(uid_values, rows.user_indices),
        {
            lat_col: _as_arrow(rows.latitudes),
            lng_col: _as_arrow(rows.longitudes),
            "location_frequency": _as_arrow(rows.frequencies),
        },
    )
