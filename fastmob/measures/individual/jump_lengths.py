from __future__ import annotations

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame, IntoFrame

from fastmob._core import jump_lengths_indexed, jump_lengths_try_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _from_native,
    _grouped_arrow_values,
    _is_arrow_backed,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _run_in_place_or_indexed, _uid_arrow

from ._shared import _to_user_frame


def jump_lengths(
    traj: IntoFrame | BaseDataFrame,
    merge: bool = False,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame | np.ndarray | pa.Array:
    """Compute jump lengths (km) for each user in the trajectory.

    A *jump length* is the Haversine distance (in km) between consecutive
    GPS fixes for the same user, sorted by datetime.

    1. Collects a lazy input, resolves the column names and casts the coordinates to ``Float64``.
    2. Groups the rows by user in time order. Rows already stored that way, with finite
       coordinates, are read in place (``jump_lengths_try_presorted``); otherwise they are read
       through an index that skips rows without a valid coordinate (``jump_lengths_indexed``).
    3. Returns the flat distances (``merge=True``) or one list of them per user.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any Narwhals backend, eager or lazy, with datetime, latitude and
        longitude columns. Without a user-ID column the whole frame is one individual.
    merge : bool, optional
        When True, return flat jump lengths across all users. When False (default), return a
        per-user dataframe.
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
    dataframe, numpy.ndarray or pyarrow.Array
        With ``merge=False``, a dataframe in the input's backend with columns
        ``[uid_col, "jump_lengths"]``, each cell holding one user's distances (without the uid
        column for a single individual). With ``merge=True``, the flat distances: a PyArrow
        array for Polars and PyArrow inputs, a NumPy array otherwise.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import jump_lengths
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-01 10:00"]),
    ...     "lat": [0.0, 0.0, 0.0],
    ...     "lng": [0.0, 1.0, 3.0],
    ... })
    >>> jump_lengths(traj, merge=True).round(1).tolist()
    [111.2, 222.4]
    >>> list(jump_lengths(traj).columns)
    ['uid', 'jump_lengths']

    References
    ----------
    - [BHG2006] Brockmann, D., Hufnagel, L. & Geisel, T. (2006) The scaling laws of human travel. Nature 439, 462-465, https://www.nature.com/articles/nature04292
    - [GHB2008] Gonzalez, M. C., Hidalgo, C. A. & Barabasi, A. L. (2008) Understanding individual human mobility patterns. Nature, 453, 779-782, https://www.nature.com/articles/nature06958.
    - [PRQPG2013] Pappalardo, L., Rinzivillo, S., Qu, Z., Pedreschi, D. & Giannotti, F. (2013) Understanding the patterns of car travel. European Physics Journal Special Topics 215(1), 61-73, https://link.springer.com/article/10.1140%2Fepjst%2Fe2013-01715-5

    See Also
    --------
    maximum_distance : Largest single jump length per user.
    distance_straight_line : Sum of all jump lengths per user.
    """
    df = _from_native(unwrap_native(traj), eager_only=False)
    if isinstance(df, nw.LazyFrame):
        df = df.collect()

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

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    timestamps = _timestamp_arrow(df, datetime_col)
    uid_values, (value_starts, value_ends, flat_values) = _run_in_place_or_indexed(
        len(df),
        _uid_arrow(df, uid_col),
        timestamps,
        lambda ends: jump_lengths_try_presorted(lats, lngs, timestamps, ends),
        lambda indices, ends: jump_lengths_indexed(lats, lngs, indices, ends),
    )
    flat_values = _as_arrow(flat_values)

    if merge:
        return flat_values if _is_arrow_backed(df) else flat_values.to_numpy(zero_copy_only=False)

    jump_values = _grouped_arrow_values(value_starts, value_ends, flat_values, value_offsets=True)
    return _to_user_frame(df, uid_col, uid_values, {"jump_lengths": jump_values})
