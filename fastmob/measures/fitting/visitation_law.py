"""H3-first data preparation, binning, and fitting for the universal visitation law."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import (
    aggregate_visitation_cells_arrow,
    bin_visitation_law_arrow,
    latlng_to_h3_centered_arrow,
    visitation_distances,
)
from fastmob.constants import USER_ID_CANDIDATES
from fastmob.core.staypoints_dataframe import Staypoints
from fastmob.measures.individual.home_location import home_location
from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _detect_required_column,
    _drop_null_datetimes,
    _empty_like,
    _factorize_arrow_values,
    _in_backend_of,
    _plain_ids,
    _strip_time_zone,
    _timestamp_arrow,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.locations_dataframe import Locations

_VISITATION_YLABEL = r"$\rho_i(r,f)$ (visitors km$^{-2}$)"
_H3_CELL_COL = "h3_cell"
# The dense user codes made while counting cell visits, kept so that `_bin_visitation_law` does not factorize the
# user IDs a second time. `fit_visitation_law` drops the column before returning the data.
_USER_CODE_COL = "__user_code__"
# Columns of the prepared data, after the user-ID column.
_DATA_COLUMNS = [_H3_CELL_COL, "r_km", "f", "rf", "n_staypoints"]


@dataclass(frozen=True)
class VisitationLawFit:
    """Fitted universal visitation law and the data used to estimate it.

    Parameters
    ----------
    data : dataframe
        One row per user and H3 cell (or global location).
    spectrum : dataframe
        The binned ``rf`` and ``rho`` points that were fitted.
    eta : float
        Scaling exponent of ``rho = mu * rf**(-eta)``.
    mu : float
        Prefactor of the law.
    r2 : float
        Coefficient of determination of the fit in log-log space.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.fitting import VisitationLawFit
    >>> spectrum = pd.DataFrame({"rf": [1.0, 2.0], "rho": [8.0, 4.0]})
    >>> fit = VisitationLawFit(data=spectrum, spectrum=spectrum, eta=1.0, mu=8.0, r2=1.0)
    >>> fit.mu * 2.0 ** -fit.eta
    4.0
    """

    data: IntoDataFrame
    spectrum: IntoDataFrame
    eta: float
    mu: float
    r2: float


def _h3_centered_staypoints(
    df: nw.DataFrame,
    *,
    lat_col: str,
    lng_col: str,
    h3_resolution: int,
) -> nw.DataFrame:
    """Assign H3 cells and replace coordinates with each cell's fixed center, dropping rows without a cell."""
    cells, center_lats, center_lngs = latlng_to_h3_centered_arrow(
        _as_arrow(df.get_column(lat_col)),
        _as_arrow(df.get_column(lng_col)),
        h3_resolution,
    )
    return df.with_columns(
        _arrow_series(df, _H3_CELL_COL, cells).alias(_H3_CELL_COL),
        _arrow_series(df, lat_col, center_lats).alias(lat_col),
        _arrow_series(df, lng_col, center_lngs).alias(lng_col),
    ).drop_nulls(subset=[_H3_CELL_COL, lat_col, lng_col])


def _staypoints_at_locations(df: nw.DataFrame, locations: Locations, lat_col: str, lng_col: str) -> nw.DataFrame:
    """Give each staypoint its global location's ID, as ``h3_cell``, and centroid, as its coordinates.

    Parameters
    ----------
    df : narwhals.DataFrame
        Staypoints holding the catalogue's location-ID column.
    locations : Locations
        Global location catalogue.
    lat_col : str
        Latitude column to replace.
    lng_col : str
        Longitude column to replace.

    Returns
    -------
    narwhals.DataFrame
        The staypoints whose location is in the catalogue.

    Raises
    ------
    ValueError
        If ``df`` has no location-ID column.

    Examples
    --------
    >>> located = _staypoints_at_locations(frame, global_locations, "lat", "lng")  # doctest: +SKIP
    """
    location_id_col = locations.location_id_col
    if location_id_col not in df.columns:
        raise ValueError(f"Staypoints is missing global location-ID column {location_id_col!r}")
    catalogue = (
        nw.from_native(locations.df, eager_only=True)
        .select([location_id_col, locations.center_lat_col, locations.center_lng_col])
        .rename(
            {
                location_id_col: _H3_CELL_COL,
                locations.center_lat_col: lat_col,
                locations.center_lng_col: lng_col,
            }
        )
    )
    catalogue = _in_backend_of(catalogue, df)
    placed = df.drop(lat_col, lng_col).join(catalogue, left_on=location_id_col, right_on=_H3_CELL_COL, how="inner")
    # Polars and PyArrow keep only the left key of a join.
    return placed.with_columns(nw.col(location_id_col).alias(_H3_CELL_COL))


def _count_cell_visits(
    staypoints: nw.DataFrame,
    *,
    user_id_col: str,
    timestamp_col: str,
    lat_col: str,
    lng_col: str,
) -> nw.DataFrame:
    """Reduce located staypoints to one row per user and cell.

    1. Replace the user IDs by dense codes.
    2. In Rust, count the staypoints and the distinct calendar days of each (user, cell) pair and keep the
       coordinates of its first staypoint.
    3. Map the codes back to user IDs.

    The aggregation is in Rust because a group-by mixing ``n_unique``, ``len`` and ``first`` has no vectorized form
    for pandas through Narwhals, which then silently runs a slow per-group path (see
    narwhals-dev.github.io/narwhals/concepts/improve_group_by_operation).

    Parameters
    ----------
    staypoints : narwhals.DataFrame
        Staypoints with a ``h3_cell`` column and cell-center coordinates.
    user_id_col : str
        User-ID column.
    timestamp_col : str
        Stay start column, in local clock time.
    lat_col : str
        Latitude column.
    lng_col : str
        Longitude column.

    Returns
    -------
    narwhals.DataFrame
        The user-ID column, ``__user_code__``, ``h3_cell``, ``n_staypoints``, ``f``, ``loc_lat`` and ``loc_lng``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> stays = nw.from_native(
    ...     pd.DataFrame(
    ...         {"uid": ["a", "a"], "t": pd.to_datetime(["2020-01-01", "2020-01-02"]), "h3_cell": [7, 7],
    ...          "lat": [0.0, 0.0], "lng": [1.0, 1.0]}
    ...     ),
    ...     eager_only=True,
    ... )
    >>> counts = _count_cell_visits(stays, user_id_col="uid", timestamp_col="t", lat_col="lat", lng_col="lng")
    >>> counts["n_staypoints"].to_list(), counts["f"].to_list()
    ([2], [2.0])
    """
    staypoints = staypoints.with_columns(nw.col(_H3_CELL_COL).cast(nw.UInt64))
    user_codes, user_labels = _factorize_arrow_values(
        pa.array(_as_arrow(staypoints.get_column(user_id_col))), sort=False
    )
    group_user_codes, group_cells, n_staypoints, f_values, loc_lat, loc_lng = (
        _as_arrow(values)
        for values in aggregate_visitation_cells_arrow(
            user_codes,
            _as_arrow(staypoints.get_column(_H3_CELL_COL)),
            _timestamp_arrow(staypoints, timestamp_col, as_ms=True),
            _as_arrow(staypoints.get_column(lat_col)),
            _as_arrow(staypoints.get_column(lng_col)),
        )
    )
    return nw.from_arrow(
        pa.table(
            {
                user_id_col: pc.take(user_labels, group_user_codes),
                _USER_CODE_COL: group_user_codes,
                _H3_CELL_COL: group_cells,
                "n_staypoints": n_staypoints,
                "f": f_values,
                "loc_lat": loc_lat,
                "loc_lng": loc_lng,
            }
        ),
        backend=staypoints.implementation,
    )


def _prepare_visitation_law_data(
    staypoints: IntoDataFrame | Staypoints,
    *,
    locations: Locations | None = None,
    h3_resolution: int = 9,
    user_id_col: str | None = None,
    timestamp_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    start_night: int = 22,
    end_night: int = 7,
) -> IntoDataFrame:
    """Prepare per-user H3-cell observations for the universal visitation law.

    1. Resolve the columns and turn time-zone-aware timestamps into local naive time, as the daily motifs do.
    2. Place each staypoint: at the center of its H3 cell, or at its global location when ``locations`` is given.
    3. Infer each user's home with `home_location`, from the placed coordinates.
    4. Count the staypoints and distinct days of each (user, cell) pair with `_count_cell_visits`.
    5. Add the home-to-cell distance ``r_km`` and ``rf = r_km * f``.

    Cell centers give one cell the same coordinate for every user.

    Parameters
    ----------
    staypoints : dataframe or Staypoints
        User, timestamp, latitude and longitude of each stay.
    locations : Locations, optional
        Global location catalogue to use instead of H3 cells.
    h3_resolution : int, optional
        H3 resolution of the cells, from 0 through 15.
    user_id_col : str, optional
        User-ID column; taken from a ``Staypoints`` or auto-detected when None.
    timestamp_col : str, optional
        Stay start column; taken or detected as above.
    lat_col : str, optional
        Latitude column; taken or detected as above.
    lng_col : str, optional
        Longitude column; taken or detected as above.
    start_night : int, optional
        Hour at which the nighttime window of `home_location` begins.
    end_night : int, optional
        Hour at which it ends, excluded; see `home_location`. It must differ from ``start_night``.

    Returns
    -------
    dataframe
        Columns: the user ID, ``__user_code__`` (absent when there are no rows), ``h3_cell`` (the location ID when
        ``locations`` is given), ``r_km``, ``f`` (distinct local calendar days), ``rf`` and ``n_staypoints``,
        sorted by user and cell, in the backend of the input.

    Raises
    ------
    ValueError
        If ``h3_resolution`` is invalid, the night bounds are equal, ``locations`` is not global, or a column is
        missing.

    Examples
    --------
    >>> data = _prepare_visitation_law_data(staypoints, h3_resolution=9)  # doctest: +SKIP
    """
    if isinstance(h3_resolution, bool) or not isinstance(h3_resolution, int) or not 0 <= h3_resolution <= 15:
        raise ValueError("h3_resolution must be an integer between 0 and 15")
    if start_night == end_night:  # `home_location` is not reached when there are no rows
        raise ValueError("start_night and end_night must differ, or the night window is empty")

    if locations is not None:
        if locations.scope != "global":
            raise ValueError("fit_visitation_law requires global Locations when locations is supplied")
        if isinstance(staypoints, Staypoints):
            staypoints = staypoints.associate_global_locations(locations)

    df, user_id_col, timestamp_col, lat_col, lng_col = Staypoints.resolve_dataframe(
        staypoints,
        user_id_col=user_id_col,
        timestamp_col=timestamp_col,
        lat_col=lat_col,
        lng_col=lng_col,
        require_coordinates=True,
    )
    df = _plain_ids(_strip_time_zone(_drop_null_datetimes(df, timestamp_col), timestamp_col), user_id_col)
    df = df.with_columns(nw.col(lat_col, lng_col).cast(nw.Float64))  # the kernels read float64
    if locations is None:
        placed = _h3_centered_staypoints(df, lat_col=lat_col, lng_col=lng_col, h3_resolution=h3_resolution)
    else:
        placed = _staypoints_at_locations(df, locations, lat_col, lng_col)
    placed = placed.drop_nulls(subset=[user_id_col, lat_col, lng_col])
    empty_columns = [user_id_col, *_DATA_COLUMNS]
    if len(placed) == 0:
        return _empty_like(df, empty_columns)

    homes = nw.from_native(
        home_location(
            placed.to_native(),
            start_night=start_night,
            end_night=end_night,
            datetime_col=timestamp_col,
            lat_col=lat_col,
            lng_col=lng_col,
            uid_col=user_id_col,
        ),
        eager_only=True,
    ).rename({lat_col: "home_lat", lng_col: "home_lng"})

    counts = _count_cell_visits(
        placed, user_id_col=user_id_col, timestamp_col=timestamp_col, lat_col=lat_col, lng_col=lng_col
    )
    if len(counts) == 0:
        return _empty_like(df, empty_columns)

    merged = counts.join(homes, on=user_id_col, how="inner").with_columns(
        nw.col("n_staypoints").cast(nw.Int64),
        nw.col("home_lat").cast(nw.Float64),
        nw.col("home_lng").cast(nw.Float64),
        nw.col("loc_lat").cast(nw.Float64),
        nw.col("loc_lng").cast(nw.Float64),
    )
    if len(merged) == 0:
        return _empty_like(df, empty_columns)

    r_km = visitation_distances(
        _as_arrow(merged.get_column("home_lat")),
        _as_arrow(merged.get_column("home_lng")),
        _as_arrow(merged.get_column("loc_lat")),
        _as_arrow(merged.get_column("loc_lng")),
    )
    return (
        merged.with_columns(nw.new_series("r_km", r_km, backend=df.implementation))
        .with_columns((nw.col("r_km") * nw.col("f")).alias("rf"))
        .select([user_id_col, _USER_CODE_COL, *_DATA_COLUMNS])
        .sort([user_id_col, _H3_CELL_COL])
        .to_native()
    )


def _bin_visitation_law(
    vl_df: IntoDataFrame,
    *,
    user_id_col: str | None = None,
    h3_cell_col: str = _H3_CELL_COL,
    n_bins: int = 30,
    distance_bin_width_km: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Bin prepared visitation rows into the ``(rf, rho)`` fit inputs.

    1. Resolve the user-ID column and check the others.
    2. In Rust, count the distinct users per cell, radial-distance annulus and visitation frequency, divide by the
       annulus area, and average these densities in logarithmic ``rf`` bins.

    Parameters
    ----------
    vl_df : dataframe
        Rows returned by `_prepare_visitation_law_data`.
    user_id_col : str, optional
        User-ID column; auto-detected when None.
    h3_cell_col : str, optional
        Cell column.
    n_bins : int, optional
        Number of logarithmic ``rf`` bins.
    distance_bin_width_km : float, optional
        Width of the radial-distance annuli in kilometres.

    Returns
    -------
    rf : numpy.ndarray
        ``rf`` of each bin that has data.
    rho : numpy.ndarray
        Mean density of visitors of each, per km².
    ylabel : str
        Axis label for ``rho``.

    Raises
    ------
    ValueError
        If ``n_bins`` or ``distance_bin_width_km`` is not positive, or a column is missing.

    Examples
    --------
    >>> import pandas as pd
    >>> rows = pd.DataFrame(
    ...     {"uid": [1, 2], "h3_cell": [7, 7], "r_km": [0.25, 0.75], "f": [3.0, 3.0], "rf": [0.75, 2.25]}
    ... )
    >>> rf, rho, _ = _bin_visitation_law(rows)
    >>> rf.tolist(), rho.round(3).tolist()
    ([1.5], [0.637])
    """
    if distance_bin_width_km <= 0:
        raise ValueError("distance_bin_width_km must be positive.")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive.")

    df = nw.from_native(vl_df, eager_only=True)
    user_id_col = _detect_required_column(df, user_id_col, USER_ID_CANDIDATES)
    required = [h3_cell_col, "r_km", "f", "rf"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Columns are required: {missing}.")

    # The kernel does not factorize a column that already holds uint32 codes.
    user_column = _USER_CODE_COL if _USER_CODE_COL in df.columns else user_id_col
    rf_values, rho_values = bin_visitation_law_arrow(
        _as_arrow(df.get_column(user_column)),
        _as_arrow(df.get_column(h3_cell_col)),
        _as_arrow(df.get_column("r_km")),
        _as_arrow(df.get_column("f")),
        n_bins,
        distance_bin_width_km,
    )
    return np.asarray(rf_values, dtype=float), np.asarray(rho_values, dtype=float), _VISITATION_YLABEL


def _visitation_law_curve(
    rf_values: np.ndarray,
    eta: float,
    mu: float,
    n_points: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth curve for ``rho(r, f) = mu * (r*f)^(-eta)``.

    1. Keep the positive, finite ``rf`` values.
    2. Space ``n_points`` logarithmically over their range and evaluate the law there.

    Parameters
    ----------
    rf_values : numpy.ndarray
        ``r*f`` values defining the range of the curve.
    eta : float
        Scaling exponent.
    mu : float
        Prefactor.
    n_points : int, optional
        Number of curve points, at least 2. A single point is returned when all ``rf`` values are equal.

    Returns
    -------
    rf : numpy.ndarray
        Points of the curve.
    rho : numpy.ndarray
        The law at those points.

    Raises
    ------
    ValueError
        If there is no positive finite ``rf`` value, or ``n_points`` is below 2.

    Examples
    --------
    >>> import numpy as np
    >>> rf, rho = _visitation_law_curve(np.array([1.0, 100.0]), eta=1.0, mu=10.0, n_points=3)
    >>> rf.tolist(), rho.round(6).tolist()
    ([1.0, 10.0, 100.0], [10.0, 1.0, 0.1])
    """
    rf_values = np.asarray(rf_values, dtype=float)
    mask = np.isfinite(rf_values) & (rf_values > 0)
    if not mask.any():
        raise ValueError("rf_values must contain at least one positive finite value.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    rf_min = float(rf_values[mask].min())
    rf_max = float(rf_values[mask].max())
    if rf_min == rf_max:
        rf_fit = np.array([rf_min], dtype=float)
    else:
        rf_fit = np.logspace(np.log10(rf_min), np.log10(rf_max), n_points)
    rho_fit = float(mu) * np.power(rf_fit, -float(eta))
    return rf_fit, rho_fit


@overload
def _fit_visitation_law_spectrum(
    rf_values: np.ndarray,
    rho_values: np.ndarray,
    *,
    min_rf: float | None = ...,
    max_rf: float | None = ...,
    return_curve: Literal[False] = ...,
    n_curve_points: int = ...,
) -> tuple[float, float, float]: ...


@overload
def _fit_visitation_law_spectrum(
    rf_values: np.ndarray,
    rho_values: np.ndarray,
    *,
    min_rf: float | None = ...,
    max_rf: float | None = ...,
    return_curve: Literal[True],
    n_curve_points: int = ...,
) -> tuple[float, float, float, np.ndarray, np.ndarray]: ...


def _fit_visitation_law_spectrum(
    rf_values: np.ndarray,
    rho_values: np.ndarray,
    *,
    min_rf: float | None = None,
    max_rf: float | None = None,
    return_curve: bool = False,
    n_curve_points: int = 200,
) -> tuple[float, float, float] | tuple[float, float, float, np.ndarray, np.ndarray]:
    """Fit the universal visitation law to binned ``(rf, rho)`` values.

    1. Keep the positive finite points, restricted to ``[min_rf, max_rf]`` when given.
    2. Fit ``log rho = log mu - eta log rf`` by ordinary least squares.
    3. Compute ``r2`` of that line.

    Parameters
    ----------
    rf_values : numpy.ndarray
        ``rf`` of each point, typically from `_bin_visitation_law`.
    rho_values : numpy.ndarray
        ``rho`` of each point.
    min_rf : float, optional
        Smallest ``rf`` used in the fit; positive.
    max_rf : float, optional
        Largest ``rf`` used in the fit; positive.
    return_curve : bool, optional
        Whether to also return the fitted curve.
    n_curve_points : int, optional
        Number of points of that curve.

    Returns
    -------
    tuple
        ``(eta, mu, r2)``, followed by ``rf_fit`` and ``rho_fit`` with ``return_curve=True``.

    Raises
    ------
    ValueError
        If the two arrays differ in shape, a bound is not positive, or fewer than two points are usable.

    Examples
    --------
    >>> import numpy as np
    >>> eta, mu, r2 = _fit_visitation_law_spectrum(np.array([1.0, 2.0, 4.0]), np.array([8.0, 4.0, 2.0]))
    >>> round(eta, 6), round(mu, 6), round(r2, 6)
    (1.0, 8.0, 1.0)
    """
    rf_values = np.asarray(rf_values, dtype=float)
    rho_values = np.asarray(rho_values, dtype=float)
    if rf_values.shape != rho_values.shape:
        raise ValueError("rf_values and rho_values must have the same shape.")

    mask = np.isfinite(rf_values) & np.isfinite(rho_values) & (rf_values > 0) & (rho_values > 0)
    if min_rf is not None:
        if min_rf <= 0:
            raise ValueError("min_rf must be positive when provided.")
        mask &= rf_values >= min_rf
    if max_rf is not None:
        if max_rf <= 0:
            raise ValueError("max_rf must be positive when provided.")
        mask &= rf_values <= max_rf

    x = np.log(rf_values[mask])
    y = np.log(rho_values[mask])
    if len(x) < 2:
        raise ValueError("At least two positive finite data points are required to fit.")

    slope, intercept = np.polyfit(x, y, 1)
    eta = float(-slope)
    mu = float(np.exp(intercept))

    y_pred = intercept + slope * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 if ss_tot == 0 else float(1.0 - ss_res / ss_tot)

    if return_curve:
        rf_fit, rho_fit = _visitation_law_curve(
            rf_values[mask],
            eta=eta,
            mu=mu,
            n_points=n_curve_points,
        )
        return eta, mu, r2, rf_fit, rho_fit
    return eta, mu, r2


def fit_visitation_law(
    staypoints: IntoDataFrame | Staypoints,
    *,
    locations: Locations | None = None,
    h3_resolution: int = 9,
    user_id_col: str | None = None,
    timestamp_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    start_night: int = 22,
    end_night: int = 7,
    min_rf: float | None = None,
    max_rf: float | None = None,
    n_bins: int = 30,
    distance_bin_width_km: float = 1.0,
) -> VisitationLawFit:
    """Fit the universal visitation law from staypoints.

    The law says that the density of visitors ``rho`` of a place depends on the distance from home ``r`` and the
    visit frequency ``f`` only through their product: ``rho = mu * (r*f)**(-eta)``.

    1. Prepare one row per user and place with `_prepare_visitation_law_data`: global locations when supplied,
       otherwise shared H3 cells.
    2. Bin the rows into ``(rf, rho)`` points with `_bin_visitation_law`.
    3. Fit the law to the points with `_fit_visitation_law_spectrum`.

    Parameters
    ----------
    staypoints : dataframe or Staypoints
        User, timestamp, latitude and longitude of each stay.
    locations : Locations, optional
        Global location catalogue to use instead of H3 cells.
    h3_resolution : int, optional
        H3 resolution of the cells, from 0 through 15.
    user_id_col : str, optional
        User-ID column; taken from a ``Staypoints`` or auto-detected when None.
    timestamp_col : str, optional
        Stay start column; taken or detected as above.
    lat_col : str, optional
        Latitude column; taken or detected as above.
    lng_col : str, optional
        Longitude column; taken or detected as above.
    start_night : int, optional
        Hour at which the nighttime window used to infer homes begins.
    end_night : int, optional
        Hour at which it ends, excluded; see `home_location`. It must differ from ``start_night``.
    min_rf : float, optional
        Smallest ``rf`` used in the fit.
    max_rf : float, optional
        Largest ``rf`` used in the fit.
    n_bins : int, optional
        Number of logarithmic ``rf`` bins.
    distance_bin_width_km : float, optional
        Width of the radial-distance annuli in kilometres.

    Returns
    -------
    VisitationLawFit
        ``data`` has one row per user and H3 cell with ``r_km``, distinct-day
        frequency ``f``, ``rf``, and ``n_staypoints``. ``spectrum`` contains
        the fitted ``rf``/``rho`` points; ``eta``, ``mu``, and ``r2`` are the
        fitted parameters.

    Raises
    ------
    ValueError
        If an argument is invalid, a column is missing, or fewer than two points can be fitted.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.fitting import fit_visitation_law
    >>> stays = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u2", "u2"],
    ...         "timestamp": pd.to_datetime(
    ...             ["2020-01-01 23:00", "2020-01-02 09:00", "2020-01-03 09:00",
    ...              "2020-01-01 23:00", "2020-01-02 09:00"]
    ...         ),
    ...         "lat": [0.0, 0.0, 0.0, 1.0, 1.0],
    ...         "lng": [0.0, 1.0, 1.0, 0.0, 1.0],
    ...     }
    ... )
    >>> fit = fit_visitation_law(stays, h3_resolution=5)
    >>> list(fit.data.columns)
    ['user_id', 'h3_cell', 'r_km', 'f', 'rf', 'n_staypoints']
    """
    data = _prepare_visitation_law_data(
        staypoints,
        locations=locations,
        h3_resolution=h3_resolution,
        user_id_col=user_id_col,
        timestamp_col=timestamp_col,
        lat_col=lat_col,
        lng_col=lng_col,
        start_night=start_night,
        end_night=end_night,
    )
    rf_values, rho_values, _label = _bin_visitation_law(
        data,
        # The user column is the first one, under the name it was resolved to.
        user_id_col=nw.from_native(data, eager_only=True).columns[0],
        n_bins=n_bins,
        distance_bin_width_km=distance_bin_width_km,
    )
    eta, mu, r2 = _fit_visitation_law_spectrum(
        rf_values,
        rho_values,
        min_rf=min_rf,
        max_rf=max_rf,
    )
    data_df = nw.from_native(data, eager_only=True)
    spectrum = nw.from_dict(
        {"rf": rf_values, "rho": rho_values},
        backend=data_df.implementation,
    ).to_native()
    if _USER_CODE_COL in data_df.columns:
        data = data_df.drop(_USER_CODE_COL).to_native()
    return VisitationLawFit(data=data, spectrum=spectrum, eta=eta, mu=mu, r2=r2)
