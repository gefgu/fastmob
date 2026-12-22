"""Named algorithms that insert points into the time gaps of trajectories.

``interpolate(method=...)`` is the entry point: the method's ``_prepare_*`` function supplies the settings and
``interpolate_trajectory_presorted`` or ``interpolate_trajectory_indexed`` builds the new track.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw

from fastmob._core import (
    InterpolationConfig,
    interpolate_trajectory_indexed,
    interpolate_trajectory_presorted,
)
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _take_uid_values,
    _timestamp_arrow,
    _timestamps_ms_to_datetime_ns,
    _to_native,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.utils._common import ColumnLike


def _prepare_linear(**_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="linear"``."""
    return "linear", {}


def _prepare_cubic_spline(**_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="cubic_spline"``."""
    return "cubic_spline", {}


def _prepare_kinematic(max_speed_kmh: float = 300.0, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="kinematic"``."""
    return "kinematic", {"max_speed_kmh": max_speed_kmh}


def _prepare_random_walk(step_std_km: float = 0.01, seed: int = 0, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="random_walk"``."""
    return "random_walk", {"step_std_km": step_std_km, "seed": seed}


INTERPOLATE_METHODS: dict[str, Callable[..., tuple[str, dict[str, float]]]] = {
    "linear": _prepare_linear,
    "cubic_spline": _prepare_cubic_spline,
    "kinematic": _prepare_kinematic,
    "random_walk": _prepare_random_walk,
}


def interpolate(
    traj: IntoDataFrame | BaseDataFrame,
    method: str = "linear",
    sampling_rate_s: float = 3600.0,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    **method_kwargs: float,
) -> IntoDataFrame:
    """Fill gaps in a trajectory by inserting interpolated points.

    1. Order each user's points by time.
    2. Wherever two consecutive points of a user are more than ``sampling_rate_s`` apart, insert one point at
       ``sampling_rate_s`` after the first of them.

    Only one point is inserted per gap, however long (PTRAIL's ``Interpolation.interpolate_position`` policy).

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    method : str, optional
        ``"linear"`` (default), ``"cubic_spline"``, ``"kinematic"`` or ``"random_walk"``.
    sampling_rate_s : float, optional
        Longest time gap, in seconds, left without an inserted point. Default 3600.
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

        - ``linear``, ``cubic_spline``: no extra parameters.
        - ``kinematic``: ``max_speed_kmh`` (default ``300.0``) -- safety
          clamp; a gap falls back to linear interpolation if the fitted
          kinematic position implies a speed above this bound from the
          preceding point.
        - ``random_walk``: ``step_std_km`` (default ``0.01``) -- half-normal
          standard deviation, in km, of the random perturbation applied on
          top of the linear-interpolated base position; ``seed`` (default
          ``0``) -- RNG seed; each user draws an independent, seed-derived
          sequence, so results are reproducible but do not attempt to
          reproduce any other library's own random draws.

    Returns
    -------
    DataFrame
        The original and inserted points in the input backend, ordered by user and time. It has only the user,
        datetime, latitude and longitude columns; rows with a missing coordinate or time are left out.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> df = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "lat": [0.0, 1.0, 2.0],
    ...     "lng": [0.0, 0.0, 0.0],
    ...     "datetime": pd.to_datetime(
    ...         ["2020-01-01 00:00", "2020-01-01 02:00", "2020-01-01 03:00"]
    ...     ),
    ... })
    >>> from fastmob.trajectory import interpolate
    >>> out = interpolate(df, method="linear", sampling_rate_s=3600.0)
    >>> len(out) >= len(df)
    True

    References
    ----------
    - [PTRAIL] Haranwala, Y.J., & Haidri, S. PTRAIL: A Python package for
      parallel trajectory data preprocessing.
    - [Nogueira2016] Nogueira, T.O. "kinematic_interpolation.py" (2016).
    """
    if method not in INTERPOLATE_METHODS:
        raise ValueError(f"unknown interpolate method: {method!r}; choose from {sorted(INTERPOLATE_METHODS)}")
    if not sampling_rate_s > 0:
        raise ValueError(f"sampling_rate_s must be a positive number of seconds, got {sampling_rate_s!r}")
    method_name, params = INTERPOLATE_METHODS[method](**method_kwargs)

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

    lats_data = _as_arrow(df.get_column(lat_col))
    lngs_data = _as_arrow(df.get_column(lng_col))
    times_data = _timestamp_arrow(df, datetime_col, as_ms=True)
    timestamp_arrow = _timestamp_arrow(df, datetime_col)

    config = InterpolationConfig(method=method_name, sampling_rate_s=sampling_rate_s, **params)

    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), timestamp_arrow, coordinates=(lats_data, lngs_data)
    )
    if indices is None:
        out_lats, out_lngs, out_times, out_user_idx = interpolate_trajectory_presorted(
            lats_data, lngs_data, times_data, ends, config
        )
    else:
        out_lats, out_lngs, out_times, out_user_idx = interpolate_trajectory_indexed(
            lats_data, lngs_data, times_data, indices, ends, config
        )

    result_dict: dict[str, ColumnLike] = {}
    if uid_col is not None:
        result_dict[uid_col] = _take_uid_values(uid_values, out_user_idx)
    result_dict[datetime_col] = _timestamps_ms_to_datetime_ns(out_times)
    result_dict[lat_col] = _as_arrow(out_lats)
    result_dict[lng_col] = _as_arrow(out_lngs)

    return _to_native(result_dict, df)


interpolate.__module__ = "fastmob.trajectory"
