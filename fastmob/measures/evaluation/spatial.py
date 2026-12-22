"""Spatial comparisons: spatio-temporal Wasserstein distance (STVD-EMD)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa

from fastmob.utils._common import _as_arrow, _detect_required_column

try:
    from fastmob._core import stvd_emd as _stvd_emd
except ImportError:  # Built without the optional SIMD/wass backend.
    _stvd_emd = None

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

_TIME_CANDIDATES = ["time_bin", "time", "hour", "timestamp"]
_WEIGHT_CANDIDATES = ["mean_volume", "volume", "weight", "count", "density"]
_LAT_CANDIDATES = ["center_lat", "lat", "latitude"]
_LNG_CANDIDATES = ["center_lng", "lng", "lon", "longitude"]


def _kernel_columns(
    df: nw.DataFrame,
    time_col: str,
    lat_col: str,
    lng_col: str,
    weight_col: str,
) -> tuple[pa.Array, pa.Array, pa.Array, pa.Array]:
    """Return one distribution's columns in the order the kernel takes them.

    1. Turn each ``"HH:MM"`` time into minutes since midnight.
    2. Cast coordinates and weights to ``Float64``.

    Parameters
    ----------
    df : narwhals.DataFrame
        The distribution.
    time_col : str
        Column of ``"HH:MM"`` strings.
    lat_col : str
        Latitude column.
    lng_col : str
        Longitude column.
    weight_col : str
        Weight column.

    Returns
    -------
    tuple of pyarrow.Array
        Latitudes, longitudes, times in minutes and weights.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"t": ["01:30"], "lat": [0], "lng": [0], "w": [1]}), eager_only=True)
    >>> _kernel_columns(df, "t", "lat", "lng", "w")[2].to_pylist()
    [90.0]
    """
    time = df.get_column(time_col)
    minutes = time.str.slice(0, 2).cast(nw.Float64) * 60 + time.str.slice(3, 5).cast(nw.Float64)
    lats = df.get_column(lat_col).cast(nw.Float64)
    lngs = df.get_column(lng_col).cast(nw.Float64)
    weights = df.get_column(weight_col).cast(nw.Float64)
    return _as_arrow(lats), _as_arrow(lngs), _as_arrow(minutes), _as_arrow(weights)


def stvd_emd(
    dist_a: IntoDataFrame,
    dist_b: IntoDataFrame,
    alpha: float = 10.0,
    cyclical_period: float = 1440.0,
    *,
    time_col: str | None = None,
    weight_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    reg: float = 0.01,
    max_iter: int = 200,
    tol: float | None = None,
) -> float:
    """Compute the spatio-temporal Wasserstein distance between two distributions.

    Each input is a DataFrame representing a spatial-temporal distribution with
    columns for a time bin (HH:MM string), a weight/volume value, and a WGS84
    latitude/longitude centroid — the exact shape produced by
    `fastmob.measures.collective.build_stvd`.

    Distances are computed as an entropy-regularised (Sinkhorn) Earth Mover's
    Distance over an explicit cost matrix combining the great-circle
    (Haversine) distance between centroids with a cyclical-time term: two
    points at times ``t1``/``t2`` contribute ``2 * r * sin(d_theta / 2)``
    metres, where ``r = alpha * cyclical_period / (2*pi)``,
    ``theta = 2*pi*(t / cyclical_period)``, and ``d_theta`` is the shortest
    angular difference between the two times. The cost of a pair is the
    hypotenuse of the two distances, and only nearby pairs are considered.

    1. Resolve the four columns on ``dist_a``; ``dist_b`` must use the same names.
    2. Turn the time bins into minutes since midnight.
    3. Solve the transport problem in Rust, with the weights of each side normalised to sum to 1.

    Parameters
    ----------
    dist_a : dataframe
        Any Narwhals-compatible eager DataFrame (pandas, polars, …).
    dist_b : dataframe
        The other distribution, with the same column names.
    alpha : float, optional
        Space-time tradeoff: 1 minute equals ``alpha`` metres. Default ``10.0``.
    cyclical_period : float, optional
        Wrap-around period in minutes. Default ``1440`` (one day).
    time_col : str, optional
        Explicit time column name. Auto-detected when ``None``.
    weight_col : str, optional
        Explicit weight column name. Auto-detected when ``None``.
    lat_col : str, optional
        Explicit latitude column name. Auto-detected when ``None``.
    lng_col : str, optional
        Explicit longitude column name. Auto-detected when ``None``.
    reg : float, optional
        Sinkhorn entropic regularization strength (same units as the cost
        matrix, metres). Smaller values approximate exact optimal transport
        more closely but are more prone to numerical underflow. Default
        ``0.01``.
    max_iter : int, optional
        Maximum number of Sinkhorn dual-update iterations. Default ``200``.
    tol : float, optional
        Marginal-constraint convergence tolerance. When set, the solver stops
        early once the error is below ``tol``, and fails if it never is.
        Default ``None``: run exactly ``max_iter`` rounds.

    Returns
    -------
    float
        Spatio-temporal Wasserstein distance in metres.

    Raises
    ------
    ImportError
        If fastmob was built without the ``stvd-emd`` feature.
    ValueError
        If a column is missing, a distribution is empty or has invalid values, or ``tol`` is not reached.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.evaluation import stvd_emd
    >>> dist_a = pd.DataFrame(
    ...     {
    ...         "time_bin": ["08:00", "08:10"],
    ...         "mean_volume": [2.0, 1.0],
    ...         "center_lat": [0.0, 0.0],
    ...         "center_lng": [0.0, 0.001],
    ...     }
    ... )
    >>> dist_b = pd.DataFrame(
    ...     {
    ...         "time_bin": ["08:00", "08:10"],
    ...         "mean_volume": [1.0, 2.0],
    ...         "center_lat": [0.0, 0.0],
    ...         "center_lng": [0.0, 0.002],
    ...     }
    ... )
    >>> print(round(stvd_emd(dist_a, dist_b), 3))
    74.156
    """
    nw_a = nw.from_native(dist_a, eager_only=True)
    nw_b = nw.from_native(dist_b, eager_only=True)

    time_col = _detect_required_column(nw_a, time_col, _TIME_CANDIDATES)
    weight_col = _detect_required_column(nw_a, weight_col, _WEIGHT_CANDIDATES)
    lat_col = _detect_required_column(nw_a, lat_col, _LAT_CANDIDATES)
    lng_col = _detect_required_column(nw_a, lng_col, _LNG_CANDIDATES)
    for column, role in [(time_col, "time"), (weight_col, "weight"), (lat_col, "latitude"), (lng_col, "longitude")]:
        if column not in nw_b.columns:
            raise ValueError(f"Column {column!r} ({role}) not found in dist_b")

    columns_a = _kernel_columns(nw_a, time_col, lat_col, lng_col, weight_col)
    columns_b = _kernel_columns(nw_b, time_col, lat_col, lng_col, weight_col)
    if _stvd_emd is None:
        raise ImportError("stvd_emd requires fastmob to be built with the optional stvd-emd feature")
    return _stvd_emd(*columns_a, *columns_b, alpha, cyclical_period, reg, max_iter, tol)
