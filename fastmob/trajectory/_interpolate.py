from __future__ import annotations

from typing import Any, Callable

import narwhals as nw

from fastmob._core import (
    InterpolationConfig,
    interpolate_trajectory_indexed,
    interpolate_trajectory_presorted,
)
from fastmob.core.base import unwrap_native
from fastmob.core.dispatch import TrajectoryDispatcher
from fastmob.utils._arrow import _as_arrow
from fastmob.utils._backend import _to_native
from fastmob.utils._grouping import _build_user_ranges_auto, _take_uid_values
from fastmob.utils._time import _extract_timestamp_arrow, _extract_timestamps, _timestamps_ms_to_datetime_ns
from fastmob.utils._trajectory import _detect_trajectory_columns

# Bare extractor supplies numeric timestamps to the interpolation kernel.
# Ordering receives the original Arrow timestamp array separately. lat/lng go
# to Arrow unconditionally.
# TODO(cleanup): identical empty dispatcher is copied in several modules; share one helper from fastmob.core.dispatch.
_TIMESTAMP_EXTRACTOR = TrajectoryDispatcher(arrow_ops={}, numpy_ops={})


def _prepare_linear(**_: Any) -> tuple[str, dict]:
    """Build Rust config params for linear interpolation.

    @usedBy `interpolate()` via `INTERPOLATE_METHODS["linear"]`.
    """
    return "linear", {}


def _prepare_cubic_spline(**_: Any) -> tuple[str, dict]:
    """Build Rust config params for cubic-spline interpolation.

    @usedBy `interpolate()` via `INTERPOLATE_METHODS["cubic_spline"]`.
    """
    return "cubic_spline", {}


def _prepare_kinematic(max_speed_kmh: float = 300.0, **_: Any) -> tuple[str, dict]:
    """Build Rust config params for kinematic interpolation.

    @usedBy `interpolate()` via `INTERPOLATE_METHODS["kinematic"]`.
    """
    return "kinematic", {"max_speed_kmh": max_speed_kmh}


def _prepare_random_walk(step_std_km: float = 0.01, seed: int = 0, **_: Any) -> tuple[str, dict]:
    """Build Rust config params for random-walk interpolation.

    @usedBy `interpolate()` via `INTERPOLATE_METHODS["random_walk"]`.
    """
    return "random_walk", {"step_std_km": step_std_km, "seed": seed}


INTERPOLATE_METHODS: dict[str, Callable[..., tuple[str, dict]]] = {
    "linear": _prepare_linear,
    "cubic_spline": _prepare_cubic_spline,
    "kinematic": _prepare_kinematic,
    "random_walk": _prepare_random_walk,
}


def interpolate(
    traj: Any,
    method: str = "linear",
    # TODO(cleanup): validate sampling_rate_s > 0 (not checked here or in Rust).
    sampling_rate_s: float = 3600.0,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    **method_kwargs: Any,
) -> Any:
    """Fill gaps in a trajectory by inserting interpolated points.

    For every gap between two chronologically consecutive points of the same
    user whose time delta exceeds ``sampling_rate_s``, exactly one new point
    is inserted at ``t[i-1] + sampling_rate_s`` (matching PTRAIL's
    ``Interpolation.interpolate_position`` insertion policy: a large gap is
    not filled iteratively down to ``sampling_rate_s``-sized steps -- only
    one point is added per gap, regardless of how large it is).

    Parameters
    ----------
    traj:
        Trajectory dataframe; any Narwhals-compatible eager backend.
    method:
        Name of the interpolation algorithm to run. One of ``"linear"``,
        ``"cubic_spline"``, ``"kinematic"``, or ``"random_walk"``.
    sampling_rate_s:
        Maximum time gap, in seconds, allowed between consecutive points
        before an interpolated point is inserted. Default ``3600.0``.
    datetime_col
        Explicit column name overrides; auto-detected when None.
    lat_col
        Explicit column name overrides; auto-detected when None.
    lng_col
        Explicit column name overrides; auto-detected when None.
    uid_col
        Explicit column name overrides; auto-detected when None.
    **method_kwargs:
        Method-specific parameters, forwarded to the matching
        ``INTERPOLATE_METHODS[method]`` preparer.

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
        The expanded trajectory (original points, plus any inserted points)
        in the same backend as input, sorted chronologically per user.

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
    method_name, params = INTERPOLATE_METHODS[method](**method_kwargs)

    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
    )

    df = df.with_columns(
        nw.col(lat_col).cast(nw.Float64),
        nw.col(lng_col).cast(nw.Float64),
    )

    lats_data = df.get_column(lat_col).to_arrow()
    lngs_data = df.get_column(lng_col).to_arrow()
    timestamps = _extract_timestamps(df, datetime_col)
    timestamp_arrow = _extract_timestamp_arrow(df, datetime_col)
    times_data = _TIMESTAMP_EXTRACTOR.get_ops(df)["extract_data"](timestamps)

    config = InterpolationConfig(method=method_name, sampling_rate_s=sampling_rate_s, **params)

    uid_values, indices, ends = _build_user_ranges_auto(
        len(df),
        df.get_column(uid_col).to_arrow() if uid_col is not None else None,
        timestamp_arrow,
        coordinates=(lats_data, lngs_data),
    )
    if indices is None:
        out_lats, out_lngs, out_times, out_user_idx = interpolate_trajectory_presorted(
            lats_data, lngs_data, times_data, ends, config
        )
    else:
        out_lats, out_lngs, out_times, out_user_idx = interpolate_trajectory_indexed(
            lats_data, lngs_data, times_data, indices, ends, config
        )

    result_dict: dict[str, Any] = {}
    if uid_col is not None:
        result_dict[uid_col] = _take_uid_values(uid_values, out_user_idx)
    result_dict[datetime_col] = _timestamps_ms_to_datetime_ns(out_times)
    result_dict[lat_col] = _as_arrow(out_lats)
    result_dict[lng_col] = _as_arrow(out_lngs)

    return _to_native(result_dict, df)


interpolate.__module__ = "fastmob.trajectory"
