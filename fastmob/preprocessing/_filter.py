"""Remove outlier points from trajectories.

``filter(method=...)`` is the entry point. Every method ends in `_filter_rows`, which runs one Rust kernel over each
user's points and keeps the flagged rows: the ``"speed"`` method (`_filter_speed`) with ``filter_trajectory_indexed``,
all the others with ``outlier_trajectory_indexed``, configured by their ``_prepare_*`` function.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw

from fastmob._core import (
    FilterConfig,
    OutlierConfig,
    coordinates_all_finite,
    filter_trajectory_indexed,
    outlier_trajectory_indexed,
)
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _narwhals_safe_value,
    _timestamp_arrow,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import (
    _build_presorted_user_ends,
    _build_user_ranges_auto,
    _indices_or_identity,
    _uid_arrow,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


def _filter_rows(
    df: nw.DataFrame,
    kernel: Callable[..., object],
    config: FilterConfig | OutlierConfig,
    *,
    datetime_col: str,
    lat_col: str,
    lng_col: str,
    uid_col: str | None,
    is_sorted: bool,
) -> IntoDataFrame:
    """Run a keep-or-drop kernel over every user and return the rows it keeps.

    1. Group row numbers by user, ordered by time unless ``is_sorted`` says the rows already are. Rows already grouped
       and ordered, with finite coordinates, need no row numbers: the kernel reads them in place.
    2. Call ``kernel``, which flags each row. Rows with a missing coordinate or time are flagged False.
    3. Filter the dataframe with the flags, which preserves row order.

    Parameters
    ----------
    df : narwhals.DataFrame
        Trajectory with a datetime column.
    kernel : callable
        ``filter_trajectory_indexed`` or ``outlier_trajectory_indexed``.
    config : FilterConfig or OutlierConfig
        The kernel's settings.
    datetime_col : str
        Datetime column.
    lat_col : str
        Latitude column.
    lng_col : str
        Longitude column.
    uid_col : str or None
        User column, or None for a single user.
    is_sorted : bool
        Whether rows are already grouped by user and in time order.

    Returns
    -------
    DataFrame
        The kept rows, in the backend of ``df``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> times = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"])
    >>> df = nw.from_native(pd.DataFrame({"datetime": times, "lat": [0.0, 50.0, 0.001], "lng": [0.0] * 3}))
    >>> kept = _filter_rows(df, filter_trajectory_indexed, FilterConfig(500.0, False, 5.0, 6, 0.25),
    ...                     datetime_col="datetime", lat_col="lat", lng_col="lng", uid_col=None, is_sorted=False)
    >>> kept["lat"].tolist()
    [0.0, 0.001]
    """
    times_ms = _timestamp_arrow(df, datetime_col, as_ms=True)
    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values = _uid_arrow(df, uid_col)

    if is_sorted:
        _, ends = _build_presorted_user_ends(len(df), uid_values)
        # The kernels read rows in place without indices, but only finite ones: the others need the indexed path.
        indices = None if coordinates_all_finite(lats, lngs) else _indices_or_identity(None, len(df))
    else:
        _, indices, ends = _build_user_ranges_auto(
            len(df), uid_values, _as_arrow(df.get_column(datetime_col)), coordinates=(lats, lngs)
        )
    del uid_values
    raw_mask = kernel(lats, lngs, times_ms, indices, ends, config)
    del lats, lngs, times_ms, indices, ends

    keep_mask = _narwhals_safe_value(_as_arrow(raw_mask))
    return df.filter(nw.new_series("__keep__", keep_mask, backend=df.implementation)).to_native()


def _filter_speed(
    traj: IntoDataFrame | BaseDataFrame,
    max_speed_kmh: float = 500.0,
    include_loops: bool = False,
    speed_kmh: float = 5.0,
    max_loop: int = 6,
    ratio_max: float = 0.25,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    is_sorted: bool = False,
) -> IntoDataFrame:
    """Run ``filter(method="speed")``; see `filter` for the parameters."""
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
    df = _with_datetime_column(df, datetime_col)
    config = FilterConfig(
        max_speed_kmh=max_speed_kmh,
        include_loops=include_loops,
        speed_kmh=speed_kmh,
        max_loop=max_loop,
        ratio_max=ratio_max,
    )
    return _filter_rows(
        df,
        filter_trajectory_indexed,
        config,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        is_sorted=is_sorted,
    )


def _prepare_hampel(window_size: int = 5, n_sigma: float = 3.0, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``filter(method="hampel")``."""
    return "hampel", {"window_size": window_size, "n_sigma": n_sigma}


def _prepare_greedy(max_speed_kmh: float = 100.0, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``filter(method="greedy")``."""
    return "greedy", {"max_speed_kmh": max_speed_kmh}


def _prepare_smart_greedy(max_speed_kmh: float = 100.0, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``filter(method="smart_greedy")``."""
    return "smart_greedy", {"max_speed_kmh": max_speed_kmh}


def _prepare_zheng(max_speed_kmh: float = 100.0, min_seg_size: int = 1, **_: object) -> tuple[str, dict[str, float]]:
    """Kernel settings for ``filter(method="zheng")``."""
    return "zheng", {"max_speed_kmh": max_speed_kmh, "min_seg_size": min_seg_size}


# "speed" maps to the function that does the whole job; every other entry only builds the kernel settings.
FILTER_METHODS: dict[str, Callable[..., object]] = {
    "speed": _filter_speed,
    "hampel": _prepare_hampel,
    "greedy": _prepare_greedy,
    "smart_greedy": _prepare_smart_greedy,
    "zheng": _prepare_zheng,
}


def filter(
    traj: IntoDataFrame | BaseDataFrame,
    max_speed_kmh: float = 500.0,
    include_loops: bool = False,
    speed_kmh: float = 5.0,
    max_loop: int = 6,
    ratio_max: float = 0.25,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    is_sorted: bool = False,
    method: str = "speed",
    **method_kwargs: float,
) -> IntoDataFrame:
    """Filter trajectory noise by removing outlier points using a named algorithm.

    1. Order each user's points by time.
    2. Run the chosen method on each user's points.
    3. Return the rows it keeps, in their input order.

    Rows with a missing coordinate or time are dropped.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    max_speed_kmh : float, optional
        ``"speed"`` only: drop a point reached from the last kept point faster than this, in km/h, or at the same
        time. Default 500.
    include_loops : bool, optional
        ``"speed"`` only: also drop the farthest point of fast out-and-back excursions. Default False.
    speed_kmh : float, optional
        Loop removal only: speed, in km/h, above which an excursion counts as a loop. Default 5.
    max_loop : int, optional
        Loop removal only: how many points ahead a loop may span. Default 6.
    ratio_max : float, optional
        Loop removal only: a point is "back" when closer than this fraction of the farthest distance. Default 0.25.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    is_sorted : bool, optional
        Whether the rows are already grouped by user and in time order. True skips the sort; results are wrong if
        the claim is not.
    method : str, optional
        ``"speed"`` (default), ``"hampel"``, ``"greedy"``, ``"smart_greedy"`` or ``"zheng"``.
    **method_kwargs : float
        Settings of the methods other than ``"speed"``; unknown keywords are ignored.

        - ``hampel``: drops points whose speed is unusual within a centred window of ``window_size`` points
          (default 5; an even size is rounded up to the next odd one): farther than
          ``n_sigma`` (default 3.0) times ``1.4826 * MAD`` from the window's median speed. Points too close to
          either end for a full window are kept.
        - ``greedy``: keeps the first point and every point reachable from the point just before it at no more
          than ``max_speed_kmh`` (default 100.0).
        - ``smart_greedy``: keeps the longest chain of mutually reachable points that a greedy search finds, with
          the same ``max_speed_kmh`` (default 100.0).
        - ``zheng``: cuts the track wherever two adjacent points need more than ``max_speed_kmh`` (default
          100.0) and keeps the runs longer than ``min_seg_size`` points (default 1).

    Returns
    -------
    DataFrame
        Filtered trajectory in the same backend as input.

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
    >>> df["location_id"] = df["location id"].astype("string")
    >>> df = df.dropna(subset=["uid", "datetime", "lat", "lng"])[
    ...     ["uid", "datetime", "lat", "lng", "location_id"]
    ... ]
    >>> print(df.head().to_string(index=False))
     uid                  datetime       lat         lng                              location_id
       0 2010-10-16 06:02:04+00:00 39.891383 -105.070814         7a0f88982aa015062b95e3b4843f9ca2
       0 2010-10-16 03:48:54+00:00 39.891077 -105.068532         dd7cd3d264c2d063832db506fba8bf79
       0 2010-10-14 18:25:51+00:00 39.750469 -104.999073 9848afcc62e500a01cf6fbf24b797732f8963683
       0 2010-10-14 00:21:47+00:00 39.752713 -104.996337         2ef143e12038c870038df53e0478cefc
       0 2010-10-13 23:31:51+00:00 39.752508 -104.996637         424eb3dd143292f9e013efa00486c907
    >>> from fastmob.preprocessing import filter
    >>> filtered = filter(df, max_speed_kmh=500.0)
    >>> print(len(filtered))
    4898
    >>> print(filtered.head().to_string(index=False))
     uid                  datetime       lat         lng                      location_id
       0 2009-05-25 20:56:10+00:00 37.774929 -122.419415 ee81ef22a22411ddb5e97f082c799f59
       0 2009-05-25 21:35:28+00:00 37.600747 -122.382376 248b82709e6c11ddbf68003048c0801e
       0 2009-05-25 21:37:44+00:00 37.600747 -122.382376 248b82709e6c11ddbf68003048c0801e
       0 2009-05-25 21:42:47+00:00 37.600747 -122.382376 248b82709e6c11ddbf68003048c0801e
       0 2009-05-25 22:13:23+00:00 37.615223 -122.389979 be2f1e669cc111dd9a50003048c0801e

    References
    ----------
    - [Z2015] Zheng, Y. (2015) Trajectory data mining: an overview. ACM Transactions on Intelligent Systems and Technology 6(3), <a href="https://dl.acm.org/citation.cfm?id=2743025">https://dl.acm.org/citation.cfm?id=2743025</a>
    - [PT2020] Pedrido, M.O. (2020). Hampel filter. GitHub repository, <a href="https://github.com/MichaelisTrofficus/hampel_filter">https://github.com/MichaelisTrofficus/hampel_filter</a>
    - [CKMSS2019] Custers, B., van de Kerkhof, M., Meulemans, W., Speckmann, B., & Staals, F. (2019). Maximum physically consistent trajectories. SIGSPATIAL 2019.
    """
    if method not in FILTER_METHODS:
        raise ValueError(f"unknown filter method: {method!r}; choose from {sorted(FILTER_METHODS)}")

    if method == "speed":
        return _filter_speed(
            traj,
            max_speed_kmh,
            include_loops,
            speed_kmh,
            max_loop,
            ratio_max,
            datetime_col=datetime_col,
            lat_col=lat_col,
            lng_col=lng_col,
            uid_col=uid_col,
            is_sorted=is_sorted,
        )

    method_name, params = FILTER_METHODS[method](**method_kwargs)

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
    df = _with_datetime_column(df, datetime_col)
    return _filter_rows(
        df,
        outlier_trajectory_indexed,
        OutlierConfig(method=method_name, **params),
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        is_sorted=is_sorted,
    )


filter.__module__ = "fastmob.preprocessing"
