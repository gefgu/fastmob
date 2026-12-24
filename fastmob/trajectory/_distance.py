"""Shape similarity between two trajectories (dynamic time warping, Fréchet, Hausdorff, LCSS).

``trajectory_distance(method=...)`` is the entry point: each side goes through `_single_sequence`, the method's
``_prepare_*`` function supplies the settings, and the Rust kernel compares the two point sequences.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw

from fastmob._core import DistanceConfig
from fastmob._core import trajectory_distance as _trajectory_distance_kernel
from fastmob.utils._common import (
    _as_arrow,
    _prepare_trajectory,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame


def _prepare_dtw(**_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="dtw"``."""
    return "dtw", {}


def _prepare_frechet(**_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="frechet"``."""
    return "frechet", {}


def _prepare_hausdorff(**_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="hausdorff"``."""
    return "hausdorff", {}


def _prepare_lcss(epsilon_km: float = 0.1, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``method="lcss"``."""
    return "lcss", {"epsilon_km": epsilon_km}


DISTANCE_METHODS: dict[str, Callable[..., tuple[str, dict[str, float]]]] = {
    "dtw": _prepare_dtw,
    "frechet": _prepare_frechet,
    "hausdorff": _prepare_hausdorff,
    "lcss": _prepare_lcss,
}


_ONE_USER = "trajectory_distance compares two single point-sequences"


def _single_sequence(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    requirement: str,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> tuple[nw.DataFrame, str, str]:
    """Prepare one user's trajectory as a chronologically sorted point sequence without nulls.

    1. Cleans and sorts the input with `_prepare_trajectory`.
    2. Drops rows without a user id and refuses more than one user.

    Nulls are dropped here rather than passed to the kernel as a validity mask: the sequence-shape kernels compare
    whole sequences, so there is no per-user range whose partial validity would have to be preserved.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        One user's trajectory.
    requirement : str
        Start of the error message raised for several users, naming what the caller needs.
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
    df : narwhals.DataFrame
        The sorted rows.
    lat_col : str
        Resolved latitude column.
    lng_col : str
        Resolved longitude column.

    Raises
    ------
    ValueError
        When the input holds several users.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"datetime": pd.to_datetime(["2020-01-01"]), "lat": [0.0], "lng": [1.0]})
    >>> df, lat_col, lng_col = _single_sequence(traj, requirement="needs one user")
    >>> df.get_column(lng_col).to_list()
    [1.0]
    """
    df, _, lat_col, lng_col, uid_col = _prepare_trajectory(
        traj, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col
    )
    if uid_col is not None:
        df = df.drop_nulls(subset=[uid_col])
        n_unique = df.get_column(uid_col).n_unique()
        if n_unique > 1:
            raise ValueError(
                f"{requirement}; got {n_unique} distinct users in column {uid_col!r}. Slice to one user first."
            )
    return df, lat_col, lng_col


def trajectory_distance(
    traj_a: IntoDataFrame | BaseDataFrame,
    traj_b: IntoDataFrame | BaseDataFrame,
    method: str = "dtw",
    *,
    datetime_col_a: str | None = None,
    lat_col_a: str | None = None,
    lng_col_a: str | None = None,
    uid_col_a: str | None = None,
    datetime_col_b: str | None = None,
    lat_col_b: str | None = None,
    lng_col_b: str | None = None,
    uid_col_b: str | None = None,
    **method_kwargs: float,
) -> float:
    """Compute a similarity/distance metric between two trajectories.

    1. Clean and time-sort each trajectory; each side must be one user's (or have no user column).
    2. Compare the two whole point sequences in Rust, with haversine distances between points.

    Parameters
    ----------
    traj_a : dataframe or TrajDataFrame
        First trajectory, in any eager Narwhals backend.
    traj_b : dataframe or TrajDataFrame
        Second trajectory.
    method : str, optional
        ``"dtw"`` (default), ``"frechet"`` or ``"hausdorff"`` return a distance in km (``0`` = identical shape);
        ``"lcss"`` returns a similarity in ``[0, 1]`` (``1`` = identical shape).
    datetime_col_a : str, optional
        Datetime column of ``traj_a``; auto-detected when None.
    lat_col_a : str, optional
        Latitude column of ``traj_a``; auto-detected when None.
    lng_col_a : str, optional
        Longitude column of ``traj_a``; auto-detected when None.
    uid_col_a : str, optional
        User column of ``traj_a``; auto-detected when None.
    datetime_col_b : str, optional
        Datetime column of ``traj_b``; auto-detected when None.
    lat_col_b : str, optional
        Latitude column of ``traj_b``; auto-detected when None.
    lng_col_b : str, optional
        Longitude column of ``traj_b``; auto-detected when None.
    uid_col_b : str, optional
        User column of ``traj_b``; auto-detected when None.
    **method_kwargs : float
        Method settings; unknown keywords are ignored.

        - ``lcss``: ``epsilon_km`` (default ``0.1``) -- two points match when their haversine distance is within
          this threshold.

    Returns
    -------
    float
        The distance in km, or the LCSS similarity.

    Raises
    ------
    ValueError
        If either side's user-ID column contains more than one distinct
        user.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> traj_a = pd.DataFrame({
    ...     "lat": [0.0, 1.0, 2.0], "lng": [0.0, 0.0, 0.0],
    ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
    ... })
    >>> traj_b = pd.DataFrame({
    ...     "lat": [0.0, 1.0, 2.0], "lng": [0.1, 0.1, 0.1],
    ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
    ... })
    >>> from fastmob.trajectory import trajectory_distance
    >>> trajectory_distance(traj_a, traj_b, method="dtw") > 0
    True

    References
    ----------
    - [Vlachos2002] Vlachos, M., Kollios, G., & Gunopulos, D. (2002).
      Discovering similar multidimensional trajectories. ICDE 2002.
    """
    if method not in DISTANCE_METHODS:
        raise ValueError(f"unknown distance method: {method!r}; choose from {sorted(DISTANCE_METHODS)}")
    method_name, params = DISTANCE_METHODS[method](**method_kwargs)

    df_a, lat_a, lng_a = _single_sequence(
        traj_a,
        requirement=_ONE_USER,
        datetime_col=datetime_col_a,
        lat_col=lat_col_a,
        lng_col=lng_col_a,
        uid_col=uid_col_a,
    )
    df_b, lat_b, lng_b = _single_sequence(
        traj_b,
        requirement=_ONE_USER,
        datetime_col=datetime_col_b,
        lat_col=lat_col_b,
        lng_col=lng_col_b,
        uid_col=uid_col_b,
    )

    lats_a = _as_arrow(df_a.get_column(lat_a))
    lngs_a = _as_arrow(df_a.get_column(lng_a))
    lats_b = _as_arrow(df_b.get_column(lat_b))
    lngs_b = _as_arrow(df_b.get_column(lng_b))

    config = DistanceConfig(method=method_name, **params)
    return float(_trajectory_distance_kernel(lats_a, lngs_a, lats_b, lngs_b, config))


trajectory_distance.__module__ = "fastmob.trajectory"
