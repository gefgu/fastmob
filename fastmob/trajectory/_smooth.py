"""Named trajectory smoothing algorithms.

Unlike `interpolate` (which inserts new points and grows row count),
`smooth` replaces every existing row's position at its original timestamp:
output cardinality always equals input cardinality, and row order is
preserved exactly. Follows the same "method name -> Rust config" dispatch
shape as `fastmob/trajectory/_interpolate.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw

from fastmob._core import (
    SmoothConfig,
    smooth_trajectory_indexed,
    smooth_trajectory_presorted,
)
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _from_native,
    _own_data,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    import numpy as np
    from narwhals.typing import IntoDataFrame

    from fastmob.utils._common import ColumnLike


def _to_new_series_values(values: ColumnLike) -> ColumnLike | np.ndarray:
    """Convert a kernel result to NumPy before handing it to ``nw.new_series``.

    The kernel's arrow arrays have no ``to_pyarrow``, and on Polars two of them added in one ``with_columns`` collide
    on an empty default name.
    """
    if hasattr(values, "to_numpy"):
        return values.to_numpy()
    return values


def _prepare_kalman_cv(
    process_noise_std_km: float = 0.05,
    measurement_noise_std_km: float = 0.1,
    **_: object,
) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="kalman_cv"``."""
    return "kalman_cv", {
        "process_noise_std_km": process_noise_std_km,
        "measurement_noise_std_km": measurement_noise_std_km,
    }


SMOOTH_METHODS: dict[str, Callable[..., tuple[str, dict[str, float]]]] = {
    "kalman_cv": _prepare_kalman_cv,
}


def smooth(
    traj: IntoDataFrame | BaseDataFrame,
    method: str = "kalman_cv",
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    **method_kwargs: float,
) -> IntoDataFrame:
    """Smooth a trajectory's positions using a named algorithm.

    1. Order each user's points by time.
    2. Run a Kalman filter and backward smoother with a constant-velocity model on each user's track.
    3. Replace every row's latitude and longitude with the estimate at its original time.

    Row count and row order are unchanged (unlike `fastmob.trajectory.interpolate`, which inserts points).

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    method : str, optional
        Only ``"kalman_cv"`` is implemented.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    **method_kwargs : float
        Method settings; unknown keywords are ignored.

        - ``kalman_cv``: ``process_noise_std_km`` (default ``0.05``) --
          acceleration-noise standard deviation (km); higher values trust the
          constant-velocity assumption less, producing less smoothing.
          ``measurement_noise_std_km`` (default ``0.1``) -- assumed GPS noise
          standard deviation (km); higher values pull the smoothed path
          closer to a constant-velocity line.

    Returns
    -------
    DataFrame
        The trajectory with smoothed ``lat``/``lng`` values, same row count
        and order as input, in the same backend as input. Rows with a missing
        latitude, longitude or datetime are kept but left out of the smoothing;
        their coordinates come back as ``NaN``.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> df = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "lat": [0.0, 1.0, 2.0],
    ...     "lng": [0.0, 0.0, 0.0],
    ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
    ... })
    >>> from fastmob.trajectory import smooth
    >>> out = smooth(df, method="kalman_cv")
    >>> len(out) == len(df)
    True

    References
    ----------
    - [GJH2020] Graser, A., Jankowski, P., & Heistermann, M. (2020).
      MovingPandas ``KalmanSmootherCV``.
      <a href="https://github.com/movingpandas/movingpandas">https://github.com/movingpandas/movingpandas</a>
    """
    if method not in SMOOTH_METHODS:
        raise ValueError(f"unknown smooth method: {method!r}; choose from {sorted(SMOOTH_METHODS)}")
    method_name, params = SMOOTH_METHODS[method](**method_kwargs)

    df = _from_native(unwrap_native(traj))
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

    lats_data = _as_arrow(df.get_column(lat_col))
    lngs_data = _as_arrow(df.get_column(lng_col))
    times_data = _timestamp_arrow(df, datetime_col, as_ms=True)
    timestamp_arrow = _timestamp_arrow(df, datetime_col)

    config = SmoothConfig(method=method_name, **params)

    _, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), timestamp_arrow, coordinates=(lats_data, lngs_data)
    )
    if indices is None:
        out_lats, out_lngs = smooth_trajectory_presorted(lats_data, lngs_data, times_data, ends, config)
    else:
        out_lats, out_lngs = smooth_trajectory_indexed(lats_data, lngs_data, times_data, indices, ends, config)

    result = df.with_columns(
        nw.new_series(lat_col, _to_new_series_values(out_lats), backend=df.implementation),
        nw.new_series(lng_col, _to_new_series_values(out_lngs), backend=df.implementation),
    )

    return _own_data(result.to_native(), lat_col, lng_col)


smooth.__module__ = "fastmob.trajectory"
