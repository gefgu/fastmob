"""PyMove-style trajectory/POI spatial joins.

Mirrors ``pymove.utils.integration.join_with_pois`` /
``join_with_pois_by_category``: augments a trajectory dataframe with
columns describing its nearest point(s) of interest, rather than
aggregating the trajectory into a per-user summary like the measures under
``fastmob.measures``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import coordinates_all_finite
from fastmob.core.base import unwrap_native
from fastmob.integration._columns import _coordinate_arrow, _numpy_series
from fastmob.utils._common import _arrow_series, _detect_trajectory_columns

from ..network._nearest import nearest_candidate

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame


def _query_points(
    traj: IntoDataFrame | BaseDataFrame, lat_col: str | None, lng_col: str | None
) -> tuple[nw.DataFrame, pa.Array, pa.Array]:
    """Return the trajectory as a Narwhals dataframe with its latitudes and longitudes (NaN where missing)."""
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    _, lat_col, lng_col, _ = _detect_trajectory_columns(
        df, lat_col=lat_col, lng_col=lng_col, require_datetime=False, source=traj
    )
    return df, _coordinate_arrow(df, lat_col), _coordinate_arrow(df, lng_col)


def _missing_points(query_lat: pa.Array, query_lng: pa.Array) -> np.ndarray:
    """True for the points without finite coordinates, which get no POI and no distance."""
    if coordinates_all_finite(query_lat, query_lng):
        return np.zeros(len(query_lat), dtype=bool)
    return ~pc.and_(pc.is_finite(query_lat), pc.is_finite(query_lng)).to_numpy(zero_copy_only=False)


def _matched_series(df: nw.DataFrame, name: str, values: np.ndarray, rows: pa.Array) -> nw.Series:
    """Return ``values[rows]`` as a series of ``df``'s backend, null where ``rows`` is null.

    1. Without any POI value, every row is None.
    2. Otherwise picks the values with NumPy, which keeps their type (see `_numpy_series`).
    3. Nulls the unmatched rows in the backend, so that no other value changes type.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe the series will be added to.
    name : str
        Name of the new column.
    values : numpy.ndarray
        One value per POI.
    rows : pyarrow.Array
        ``int64`` POI row of each point, null where there is none.

    Returns
    -------
    narwhals.Series
        One value per point.

    Examples
    --------
    >>> import narwhals as nw, numpy as np, polars as pl, pyarrow as pa
    >>> df = nw.from_native(pl.DataFrame({"a": [1, 2]}), eager_only=True)
    >>> _matched_series(df, "id", np.array([7, 8]), pa.array([1, None])).to_list()
    [8, None]
    """
    if not len(values):
        return _numpy_series(df, name, np.full(len(rows), None, dtype=object))
    positions = pc.fill_null(rows, 0) if rows.null_count else rows
    matched = _numpy_series(df, name, values[positions.to_numpy(zero_copy_only=False)])
    if not rows.null_count:
        return matched
    found = rows.is_valid()
    if df.implementation is nw.Implementation.PYARROW:
        # PyArrow has no if-else for extension types (UUIDs), but it can take a null row.
        positions = pa.array(np.arange(len(rows)), mask=~found.to_numpy(zero_copy_only=False))
        return _arrow_series(df, name, pc.take(matched.to_native(), positions))
    keep = _arrow_series(df, "keep", found)
    return matched.to_frame().with_columns(keep).select(nw.when(nw.col("keep")).then(nw.col(name))).get_column(name)


def _distance_series(df: nw.DataFrame, name: str, distances_m: pa.Array, missing: np.ndarray) -> nw.Series:
    """Return the distances as a series of ``df``'s backend, null for the points without coordinates."""
    if missing.any():
        distances_m = pc.if_else(pa.array(missing), pa.scalar(None, pa.float64()), distances_m)
    return _arrow_series(df, name, distances_m)


def join_with_pois(
    traj: IntoDataFrame | BaseDataFrame,
    pois_df: IntoDataFrame,
    *,
    lat_col: str | None = None,
    lng_col: str | None = None,
    poi_lat_col: str = "lat",
    poi_lng_col: str = "lng",
    poi_id_col: str = "id",
    poi_name_col: str = "name_poi",
) -> IntoDataFrame:
    """Join each trajectory point with its single nearest point of interest.

    Mirrors PyMove's ``join_with_pois``: an unconditional single-nearest
    lookup with no distance cutoff (contrast with
    `fastmob.network.snap_locations_to_graph`, which reports
    "unsnapped" past `max_distance_m`).

    1. Reads both sets of coordinates as Arrow arrays, and the ids and names as NumPy arrays.
    2. Finds each point's nearest POI in Rust.
    3. Adds ``id_poi``, ``dist_poi`` and ``name_poi`` columns. A point with missing (null, NaN or infinite)
       coordinates gets null in all three. With no POI to match, the id and name are null and the distance is
       ``inf``.

    Parameters
    ----------
    traj : dataframe
        Trajectory dataframe; any Narwhals-compatible eager backend.
    pois_df : dataframe
        Points of interest; any Narwhals-compatible eager backend.
    lat_col : str or None, optional
        Trajectory latitude column; auto-detected when None.
    lng_col : str or None, optional
        Trajectory longitude column; auto-detected when None.
    poi_lat_col : str, optional
        Latitude column of ``pois_df``.
    poi_lng_col : str, optional
        Longitude column of ``pois_df``.
    poi_id_col : str, optional
        Id column of ``pois_df``.
    poi_name_col : str, optional
        Name column of ``pois_df``.

    Returns
    -------
    DataFrame
        ``traj``'s columns plus ``id_poi``, ``dist_poi``, ``name_poi``, in
        the same backend as ``traj``.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"lat": [0.0], "lng": [0.0]})
    >>> pois = pd.DataFrame({"lat": [1.0, 0.0], "lng": [0.0, 0.0], "id": [1, 2], "name_poi": ["far", "here"]})
    >>> join_with_pois(traj, pois)[["id_poi", "dist_poi", "name_poi"]].values.tolist()
    [[2, 0.0, 'here']]
    """
    df, query_lat, query_lng = _query_points(traj, lat_col, lng_col)

    pois = nw.from_native(pois_df, eager_only=True)
    poi_lat = _coordinate_arrow(pois, poi_lat_col)
    poi_lng = _coordinate_arrow(pois, poi_lng_col)
    poi_ids = pois.get_column(poi_id_col).to_numpy()
    poi_names = pois.get_column(poi_name_col).to_numpy()

    rows, distances_m = nearest_candidate(query_lat, query_lng, poi_lat, poi_lng)
    missing = _missing_points(query_lat, query_lng)
    result = df.with_columns(
        _matched_series(df, "id_poi", poi_ids, rows),
        _distance_series(df, "dist_poi", distances_m, missing),
        _matched_series(df, "name_poi", poi_names, rows),
    )
    return result.to_native()


def join_with_pois_by_category(
    traj: IntoDataFrame | BaseDataFrame,
    pois_df: IntoDataFrame,
    *,
    lat_col: str | None = None,
    lng_col: str | None = None,
    poi_lat_col: str = "lat",
    poi_lng_col: str = "lng",
    poi_id_col: str = "id",
    category_col: str = "type_poi",
) -> IntoDataFrame:
    """Join each trajectory point with its nearest POI in each category.

    Mirrors PyMove's ``join_with_pois_by_category``; unlike `join_with_pois`,
    which only reports the single nearest POI overall.

    1. Reads both sets of coordinates as Arrow arrays.
    2. For each distinct value of ``pois_df[category_col]``, in sorted order, searches only the POIs of that category.
       A NaN or NaT category matches no POI, so its id column is None and its distance ``inf``.
    3. Adds an ``id_<category>``/``dist_<category>`` column pair per category. A point with missing (null, NaN or
       infinite) coordinates gets null in both.

    Parameters
    ----------
    traj : dataframe
        Trajectory dataframe; any Narwhals-compatible eager backend.
    pois_df : dataframe
        Points of interest; any Narwhals-compatible eager backend.
    lat_col : str or None, optional
        Trajectory latitude column; auto-detected when None.
    lng_col : str or None, optional
        Trajectory longitude column; auto-detected when None.
    poi_lat_col : str, optional
        Latitude column of ``pois_df``.
    poi_lng_col : str, optional
        Longitude column of ``pois_df``.
    poi_id_col : str, optional
        Id column of ``pois_df``.
    category_col : str, optional
        Category column of ``pois_df``.

    Returns
    -------
    DataFrame
        ``traj``'s columns plus one ``id_<category>``/``dist_<category>``
        column pair per distinct category value present in ``pois_df``, in
        the same backend as ``traj``.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"lat": [0.0], "lng": [0.0]})
    >>> pois = pd.DataFrame({"lat": [1.0, 0.0], "lng": [0.0, 0.0], "id": [1, 2], "type_poi": ["shop", "park"]})
    >>> join_with_pois_by_category(traj, pois)[["id_park", "id_shop"]].values.tolist()
    [[2, 1]]
    """
    df, query_lat, query_lng = _query_points(traj, lat_col, lng_col)

    pois = nw.from_native(pois_df, eager_only=True)
    poi_lat = _coordinate_arrow(pois, poi_lat_col)
    poi_lng = _coordinate_arrow(pois, poi_lng_col)
    poi_ids = pois.get_column(poi_id_col).to_numpy()
    categories = pois.get_column(category_col).to_numpy()

    missing = _missing_points(query_lat, query_lng)
    columns = []
    for category in np.unique(categories):
        # A missing category (NaN, NaT) equals nothing, itself included, so its pair of columns stays empty.
        members = np.flatnonzero(categories == category)
        rows, distances_m = nearest_candidate(
            query_lat, query_lng, pc.take(poi_lat, members), pc.take(poi_lng, members)
        )
        columns.append(_matched_series(df, f"id_{category}", poi_ids[members], rows))
        columns.append(_distance_series(df, f"dist_{category}", distances_m, missing))

    result = df.with_columns(*columns)
    return result.to_native()


join_with_pois.__module__ = "fastmob.integration"
join_with_pois_by_category.__module__ = "fastmob.integration"
