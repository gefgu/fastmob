from __future__ import annotations

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import (
    waiting_times_indexed,
    waiting_times_indexed_flat,
    waiting_times_presorted,
    waiting_times_presorted_flat,
)
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _grouped_arrow_values,
    _is_arrow_backed,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


def waiting_times(
    traj: IntoDataFrame | BaseDataFrame,
    merge: bool = False,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame | np.ndarray | pa.Array:
    """Return the waiting times (seconds) between consecutive GPS fixes for each user.

    A waiting time (or inter-time) :math:`\\Delta t` is the elapsed time
    between two consecutive trajectory points of individual :math:`u`
    [SKWB2010], [PF2018]:

    .. math::

        \\Delta t = |t(r_i) - t(r_{i+1})|

    where :math:`r_i` and :math:`r_{i+1}` are two consecutive points in the
    time-ordered trajectory and :math:`t(r)` is the time when :math:`u`
    visited point :math:`r`.

    1. Resolves the column names; latitude and longitude must exist but are not read.
    2. Converts the datetimes to milliseconds and groups the rows by user in time order, in
       place when they are already stored that way, else through an index.
    3. Runs the matching Rust kernel and returns the flat values (``merge=True``) or one list
       per user. Users with fewer than 2 points receive an empty list.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    merge : bool, optional
        When True, return flat waiting times across all users. When False (default), return a
        DataFrame with one row per user.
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
        ``[uid_col, "waiting_times"]``, each cell holding one user's waiting times in seconds
        (without the uid column for a single individual). With ``merge=True``, the flat values:
        a PyArrow array for Polars and PyArrow inputs, a NumPy array otherwise.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import waiting_times
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-01 11:00"]),
    ...     "lat": [0.0, 0.0, 0.0],
    ...     "lng": [0.0, 1.0, 3.0],
    ... })
    >>> waiting_times(traj, merge=True).tolist()
    [3600.0, 7200.0]

    References
    ----------
    - [SKWB2010] Song, C., Koren, T., Wang, P. & Barabasi, A.L. (2010) Modelling the scaling properties of human mobility. Nature Physics 6, 818-823, https://www.nature.com/articles/nphys1760
    - [PF2018] Pappalardo, L. & Simini, F. (2018) Data-driven generation of spatio-temporal routines in human mobility. Data Mining and Knowledge Discovery 32, 787-829, https://link.springer.com/article/10.1007/s10618-017-0548-4
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col, _, _, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
    )
    df = _drop_null_datetimes(df, datetime_col)

    timestamps_ms = _timestamp_arrow(df, datetime_col, as_ms=True)
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), _timestamp_arrow(df, datetime_col)
    )

    if merge:
        if indices is None:
            flat = waiting_times_presorted_flat(timestamps_ms, ends)
        else:
            flat = waiting_times_indexed_flat(timestamps_ms, indices, ends)
        flat = _as_arrow(flat)
        return flat if _is_arrow_backed(df) else flat.to_numpy(zero_copy_only=False)

    if indices is None:
        value_starts, value_ends, flat_values = waiting_times_presorted(timestamps_ms, ends)
    else:
        value_starts, value_ends, flat_values = waiting_times_indexed(timestamps_ms, indices, ends)
    grouped = _grouped_arrow_values(value_starts, value_ends, _as_arrow(flat_values), value_offsets=True)
    return _to_user_frame(df, uid_col, uid_values, {"waiting_times": grouped})
