from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import total_distance_indexed, total_distance_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


def distance_straight_line(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the total trajectory length (km) for each user.

    The distance straight line :math:`d_{SL}` travelled by an individual
    :math:`u` is the sum of Haversine distances between consecutive GPS fixes
    in the time-ordered trajectory [WTDED2015]:

    .. math::

        d_{SL}(u) = \\sum_{j=2}^{n_u} dist(r_{j-1}, r_j)

    where :math:`n_u` is the number of recorded points for :math:`u`,
    :math:`r_j` is the :math:`j`-th point as a :math:`(lat, lng)` pair, and
    :math:`dist` is the Haversine distance between two points.

    1. Resolves the column names and casts the coordinates to ``Float64``.
    2. Groups the rows by user in time order. Rows already stored that way, with finite
       coordinates, are read in place (``total_distance_presorted``); otherwise they are read
       through an index that skips rows without a valid coordinate (``total_distance_indexed``).
    3. Sums each user's jumps; 0 for users with fewer than 2 points.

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
        One row per user with columns ``[uid_col, "distance_straight_line"]`` (without the uid
        column for a single individual), distances in kilometres, in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import distance_straight_line
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-01 10:00"]),
    ...     "lat": [0.0, 0.0, 0.0],
    ...     "lng": [0.0, 1.0, 3.0],
    ... })
    >>> print(distance_straight_line(traj).round(1).to_string(index=False))
     uid  distance_straight_line
       1                   333.6

    References
    ----------
    - [WTDED2015] Williams, N. E., Thomas, T. A., Dunbar, M., Eagle, N. & Dobra, A. (2015) Measures of Human Mobility Using Mobile Phone Records Enhanced with GIS Data. PLOS ONE 10(7): e0133630. https://doi.org/10.1371/journal.pone.0133630

    See Also
    --------
    jump_lengths : Individual jump distances between consecutive points.
    maximum_distance : Largest single jump length per user.
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
    )

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), _timestamp_arrow(df, datetime_col), coordinates=(lats, lngs)
    )
    if indices is None:
        distances = total_distance_presorted(lats, lngs, ends)
    else:
        distances = total_distance_indexed(lats, lngs, indices, ends)

    return _to_user_frame(df, uid_col, uid_values, {"distance_straight_line": _as_arrow(distances)})
