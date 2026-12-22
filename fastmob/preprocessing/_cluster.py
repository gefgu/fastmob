"""Cluster each user's stop locations with H3 cells."""

from __future__ import annotations

import math
from numbers import Integral
from typing import TYPE_CHECKING

import narwhals as nw

from fastmob._core import h3_cluster_labels_arrow as _h3_cluster_labels
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _prepare_trajectory,
    _restore_ids,
    _skip_missing_coordinates,
    _to_arrow_columns,
)
from fastmob.utils._user_ranges import _build_presorted_user_ends

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

# (radius in km, H3 resolution), calibrated around H3's average cell edge lengths so that callers can give a radius.
_RADIUS_RESOLUTION = (
    (0.025, 12),
    (0.05, 11),
    (0.1, 10),
    (0.2, 9),
    (0.5, 8),
    (1.0, 7),
)


def _auto_resolution(cluster_radius_km: float) -> int:
    """Return the H3 resolution whose calibrated radius is nearest to ``cluster_radius_km`` on a log scale."""
    if not math.isfinite(cluster_radius_km) or cluster_radius_km <= 0:
        raise ValueError("cluster_radius_km must be a finite positive number")
    log_radius = math.log(cluster_radius_km)
    # Prefer the finer grid for an exact midpoint tie: accidental merging is
    # more surprising than splitting a boundary-adjacent location.
    return min(_RADIUS_RESOLUTION, key=lambda item: (abs(math.log(item[0]) - log_radius), -item[1]))[1]


def _resolve_resolution(cluster_radius_km: float, h3_resolution: int | None) -> int:
    """Return ``h3_resolution`` when given (validated to 0-15), else the one that matches ``cluster_radius_km``."""
    if h3_resolution is None:
        return _auto_resolution(cluster_radius_km)
    if isinstance(h3_resolution, bool) or not isinstance(h3_resolution, Integral):
        raise TypeError("h3_resolution must be an integer between 0 and 15")
    if not 0 <= int(h3_resolution) <= 15:
        raise ValueError("h3_resolution must be an integer between 0 and 15")
    return int(h3_resolution)


def cluster(
    traj: IntoDataFrame | BaseDataFrame,
    cluster_radius_km: float = 0.1,
    min_samples: int = 1,
    *,
    h3_resolution: int | None = None,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    n_jobs: int | None = None,
) -> IntoDataFrame:
    """Cluster stop locations with H3 cells and connected components.

    1. Drop rows with a missing datetime or coordinate (null or NaN), with a warning, and sort by user and time.
    2. Assign each point to an H3 cell; per user, cells with fewer than ``min_samples`` points are noise.
    3. Join the remaining cells that are neighbours into one cluster.
    4. Number each user's clusters from 0, largest first.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Points to cluster, typically stops from `stay_locations`; a datetime column is required.
    cluster_radius_km : float, optional
        Approximate radius of a cluster, in km; picks the H3 resolution. Default 0.1.
    min_samples : int, optional
        Fewest points a cell needs to take part. Default 1.
    h3_resolution : int, optional
        H3 resolution (0-15) to use instead of the one picked from ``cluster_radius_km``.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    n_jobs : int, optional
        Accepted for API compatibility; has no effect.

    Returns
    -------
    DataFrame
        The cleaned, sorted rows in the input backend with a ``cluster`` column; ``-1`` marks noise.

    Raises
    ------
    ValueError
        For a non-positive radius, a resolution outside 0-15 or ``min_samples`` below 1.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import cluster
    >>> stops = pd.DataFrame({
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
    ...     "lat": [48.8566, 48.8566, 51.5],
    ...     "lng": [2.3522, 2.3522, -0.127],
    ... })
    >>> cluster(stops)["cluster"].tolist()
    [0, 0, 1]
    """
    if isinstance(min_samples, bool) or not isinstance(min_samples, Integral) or min_samples < 1:
        raise ValueError("min_samples must be an integer of at least 1")
    resolution = _resolve_resolution(cluster_radius_km, h3_resolution)

    source = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        source, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col, source=traj
    )
    df, datetime_col, lat_col, lng_col, uid_col = _prepare_trajectory(
        _skip_missing_coordinates(source, lat_col, lng_col).to_native(),
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
    )

    arrow_columns = _to_arrow_columns(df, (lat_col, lng_col, uid_col))
    uid_values = arrow_columns.get(uid_col) if uid_col is not None else None
    _, group_ends = _build_presorted_user_ends(len(df), uid_values)
    all_labels = _as_arrow(
        _h3_cluster_labels(
            arrow_columns[lat_col],
            arrow_columns[lng_col],
            group_ends,
            resolution,
            int(min_samples),
        )
    )
    del arrow_columns, uid_values, group_ends

    try:
        cluster_series = nw.new_series(name="cluster", values=all_labels, backend=df.implementation)
    except Exception:  # noqa: BLE001
        cluster_series = nw.from_dict({"cluster": all_labels}, backend=df.implementation).get_column("cluster")
    return _restore_ids(df.with_columns(cluster_series).to_native(), source, uid_col)


cluster.__module__ = "fastmob.preprocessing"
