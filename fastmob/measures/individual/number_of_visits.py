from __future__ import annotations

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrame

from fastmob._core import number_of_visits_grouped, number_of_visits_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _skip_missing_coordinates,
)
from fastmob.utils._user_ranges import _build_presorted_user_ends, _build_user_codes, _uid_arrow

from ._shared import _to_user_frame


def number_of_visits(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the total number of trajectory points (visits) for each user.

    A "visit" is one row of the trajectory dataframe, as in the skmob
    ``number_of_visits`` individual measure.

    1. Resolves the column names and casts the coordinates to ``Float64``.
       Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user: where their runs end when they are already grouped with finite
       coordinates, else a code per row.
    3. Counts each user's rows that have a position.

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
        One row per user with columns ``[uid_col, "number_of_visits"]`` (without the uid column
        for a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import number_of_visits
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 2],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-01 08:00"]),
    ...     "lat": [0.0, 0.0, 1.0],
    ...     "lng": [0.0, 1.0, 1.0],
    ... })
    >>> print(number_of_visits(traj).to_string(index=False))
     uid  number_of_visits
       1                 2
       2                 1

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

    uid_arrow = _uid_arrow(df, uid_col)
    presorted = _build_presorted_user_ends(
        len(df),
        uid_arrow,
        coordinates=(_as_arrow(df.get_column(lat_col)), _as_arrow(df.get_column(lng_col))),
        check_grouped=True,
    )
    if presorted is not None:
        uid_values, ends = presorted
        counts = number_of_visits_presorted(len(df), ends)
    else:
        uid_values, codes, num_groups = _build_user_codes(len(df), uid_arrow)
        valid_mask = (~df.get_column(lat_col).is_null() & ~df.get_column(lng_col).is_null()).to_numpy()
        if codes is None:
            counts = np.full(num_groups, np.count_nonzero(valid_mask), dtype=np.uint64)
        else:
            counts = number_of_visits_grouped(codes, num_groups, valid_mask)

    return _to_user_frame(df, uid_col, uid_values, {"number_of_visits": counts})
