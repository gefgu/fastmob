from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import number_of_locations_indexed, number_of_locations_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _skip_missing_coordinates,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


def number_of_locations(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the number of distinct locations visited by each user.

    A distinct location is a unique exact ``(lat, lng)`` pair — matching the
    skmob convention of float equality without spatial clustering.

    1. Resolves the column names and casts the coordinates to ``Float64``.
       Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user, in place when they are already grouped with finite coordinates,
       else through an index that skips rows without a valid coordinate.
    3. Counts the distinct coordinate pairs of each user.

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
        One row per user with columns ``[uid_col, "number_of_locations"]`` (without the uid column
        for a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import number_of_locations
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-01 10:00"]),
    ...     "lat": [0.0, 1.0, 0.0],
    ...     "lng": [0.0, 1.0, 0.0],
    ... })
    >>> print(number_of_locations(traj).to_string(index=False))
     uid  number_of_locations
       1                    2

    References
    ----------
    - [GHB2008] Gonzalez, M. C., Hidalgo, C. A. & Barabasi, A. L. (2008) Understanding individual human mobility patterns. Nature, 453, 779-782, https://www.nature.com/articles/nature06958.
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
        counts = number_of_locations_presorted(lats, lngs, ends)
    else:
        counts = number_of_locations_indexed(lats, lngs, indices, ends)

    return _to_user_frame(df, uid_col, uid_values, {"number_of_locations": _as_arrow(counts)})
