"""Drop points from trajectories while staying close to the original path.

``simplify(method=...)`` is the entry point. The method's ``_prepare_*`` function supplies the settings and
``simplify_trajectory_indexed`` flags the points to keep.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw

from fastmob._core import (
    SimplifyConfig,
    simplify_trajectory_indexed,
)
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _from_native,
    _narwhals_safe_value,
    _timestamp_arrow,
    _to_arrow_columns,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


def _prepare_douglas_peucker(epsilon_km: float = 0.001, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="douglas_peucker")``."""
    return "douglas_peucker", {"epsilon_km": epsilon_km}


def _prepare_top_down_time_ratio(epsilon_km: float = 0.001, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="top_down_time_ratio")``."""
    return "top_down_time_ratio", {"epsilon_km": epsilon_km}


def _prepare_min_distance(min_distance_km: float = 0.01, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="min_distance")``."""
    return "min_distance", {"min_distance_km": min_distance_km}


def _prepare_min_time_delta(min_time_delta_s: float = 60.0, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="min_time_delta")``."""
    return "min_time_delta", {"min_time_delta_s": min_time_delta_s}


def _prepare_max_distance(epsilon_km: float = 0.001, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="max_distance")``."""
    return "max_distance", {"epsilon_km": epsilon_km}


def _prepare_chan_chin(epsilon_km: float = 0.001, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="chan_chin")``."""
    return "chan_chin", {"epsilon_km": epsilon_km}


def _prepare_imai_iri(epsilon_km: float = 0.001, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``simplify(method="imai_iri")``."""
    return "imai_iri", {"epsilon_km": epsilon_km}


SIMPLIFY_METHODS: dict[str, Callable[..., tuple[str, dict[str, float]]]] = {
    "douglas_peucker": _prepare_douglas_peucker,
    "top_down_time_ratio": _prepare_top_down_time_ratio,
    "min_distance": _prepare_min_distance,
    "min_time_delta": _prepare_min_time_delta,
    "max_distance": _prepare_max_distance,
    "chan_chin": _prepare_chan_chin,
    "imai_iri": _prepare_imai_iri,
}


def simplify(
    traj: IntoDataFrame | BaseDataFrame,
    method: str = "douglas_peucker",
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    is_sorted: bool = False,
    **method_kwargs: float,
) -> IntoDataFrame:
    """Simplify a trajectory by dropping points using a named algorithm.

    1. Order each user's points by time.
    2. Run the chosen algorithm on each user's points; the first and last one are always kept.
    3. Return the kept rows, in their input order, with ``Float64`` coordinates.

    Rows with a missing coordinate or time are dropped.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    method : str, optional
        ``"douglas_peucker"`` (default), ``"top_down_time_ratio"``, ``"min_distance"``, ``"min_time_delta"``,
        ``"max_distance"``, ``"chan_chin"`` or ``"imai_iri"``.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    is_sorted : bool, optional
        Whether the rows of each user are already in time order. True skips the sort; results are wrong if the
        claim is not.
    **method_kwargs : float
        The algorithm's tolerance; unknown keywords are ignored.

        - ``douglas_peucker``: ``epsilon_km`` (default ``0.001``) — maximum
          perpendicular distance, in km, a dropped point may deviate from
          the simplified line.
        - ``top_down_time_ratio``: ``epsilon_km`` (default ``0.001``) —
          maximum spatiotemporal distance, in km, between a point and its
          time-interpolated position on the simplified line.
        - ``min_distance``: ``min_distance_km`` (default ``0.01``) — minimum
          distance, in km, required between consecutive kept points.
        - ``min_time_delta``: ``min_time_delta_s`` (default ``60.0``) —
          minimum time, in seconds, required between consecutive kept
          points.
        - ``max_distance``: ``epsilon_km`` (default ``0.001``) — maximum
          perpendicular distance, in km, allowed in this single-pass
          streaming approximation of Douglas-Peucker. MovingPandas'
          version can exceed it, so it keeps fewer points.
        - ``chan_chin``: ``epsilon_km`` (default ``0.001``) — maximum
          perpendicular distance, in km, allowed between an original point
          and its nearest retained segment.
        - ``imai_iri``: ``epsilon_km`` (default ``0.001``) — same tolerance
          as ``chan_chin``, but searching for the true minimum number of
          retained segments.

    Returns
    -------
    DataFrame
        Simplified trajectory (row subset) in the same backend as input.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> url = fastmob.data.BRIGHTKITE_SAMPLE
    >>> df = pd.read_csv(
    ...     url,
    ...     sep="\\t",
    ...     header=0,
    ...     nrows=5000,
    ...     names=["uid", "datetime", "lat", "lng", "location id"],
    ... )
    >>> df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    >>> df = df.dropna(subset=["uid", "datetime", "lat", "lng"])[
    ...     ["uid", "datetime", "lat", "lng"]
    ... ]
    >>> from fastmob.preprocessing import simplify
    >>> simplified = simplify(df, method="douglas_peucker", epsilon_km=0.1)
    >>> len(simplified) <= len(df)
    True

    References
    ----------
    - [DP1973] Douglas, D., & Peucker, T. (1973). Algorithms for the
      reduction of the number of points required to represent a digitized
      line or its caricature. The Canadian Cartographer 10(2), 112-122.
    - [MdB2004] Meratnia, N., & de By, R.A. (2004). Spatiotemporal
      compression techniques for moving point objects. EDBT 2004.
    - [CC1996] Chan, W. S., & Chin, F. (1996). Approximation of polygonal
      curves with minimum number of line segments or minimum error.
      International Journal of Computational Geometry & Applications, 6(1).
    - [II1988] Imai, H., & Iri, M. (1988). Polygonal approximations of a
      curve — formulations and algorithms. Computational Morphology.
    """
    if method not in SIMPLIFY_METHODS:
        raise ValueError(f"unknown simplify method: {method!r}; choose from {sorted(SIMPLIFY_METHODS)}")
    method_name, params = SIMPLIFY_METHODS[method](**method_kwargs)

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

    arrow_columns = _to_arrow_columns(df, (lat_col, lng_col, uid_col))
    lats_data = arrow_columns[lat_col]
    lngs_data = arrow_columns[lng_col]
    uid_values = arrow_columns.get(uid_col) if uid_col is not None else None
    times_data = _timestamp_arrow(df, datetime_col, as_ms=True)

    config = SimplifyConfig(method=method_name, **params)

    _, sorted_indices, ends = _build_user_ranges_auto(
        len(df),
        uid_values,
        # With is_sorted no timestamps are used for ordering, so each user's rows keep their stored order.
        None if is_sorted else _timestamp_arrow(df, datetime_col),
        coordinates=(lats_data, lngs_data),
    )
    raw_mask = simplify_trajectory_indexed(lats_data, lngs_data, times_data, sorted_indices, ends, config)
    del arrow_columns, lats_data, lngs_data, uid_values, times_data, sorted_indices, ends

    keep_mask = _narwhals_safe_value(_as_arrow(raw_mask))
    result = df.filter(nw.new_series("__keep__", keep_mask, backend=df.implementation)).to_native()

    return result


simplify.__module__ = "fastmob.preprocessing"
