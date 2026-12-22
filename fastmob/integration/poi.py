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

from fastmob.core.base import unwrap_native
from fastmob.integration._columns import _coordinate_arrow, _numpy_series
from fastmob.utils._common import _detect_trajectory_columns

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


def _nearest_poi_rows(
    query_lat: pa.Array, query_lng: pa.Array, poi_lat: pa.Array, poi_lng: pa.Array
) -> tuple[pa.Array, pa.Array]:
    """`nearest_candidate`, except that a point without coordinates is given the last POI.

    Such a point matches nothing and keeps its ``inf`` distance, but it has always received the last POI's id and
    name, and the outputs are kept as they were.

    Parameters
    ----------
    query_lat : pyarrow.Array
        ``float64`` latitudes of the trajectory points, NaN where missing.
    query_lng : pyarrow.Array
        ``float64`` longitudes of the trajectory points, NaN where missing.
    poi_lat : pyarrow.Array
        ``float64`` latitudes of the POIs.
    poi_lng : pyarrow.Array
        ``float64`` longitudes of the POIs.

    Returns
    -------
    rows : pyarrow.Array
        ``int64`` POI row for each point, null only when there are no POIs.
    distances_m : pyarrow.Array
        ``float64`` distance in metres, ``inf`` where nothing matched.

    Examples
    --------
    >>> import pyarrow as pa
    >>> rows, distances = _nearest_poi_rows(
    ...     pa.array([float("nan")]), pa.array([0.0]), pa.array([1.0, 0.0]), pa.array([0.0, 0.0])
    ... )
    >>> rows.to_pylist(), distances.to_pylist()
    ([1], [inf])
    """
    rows, distances_m = nearest_candidate(query_lat, query_lng, poi_lat, poi_lng)
    if len(poi_lat) and rows.null_count:
        rows = pc.fill_null(rows, len(poi_lat) - 1)
    return rows, distances_m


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
    3. Adds ``id_poi``, ``dist_poi`` and ``name_poi`` columns. With no POIs they are null and the distance is
       ``inf``. A point with missing coordinates also gets an ``inf`` distance, but the last POI's id and name.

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

    rows, distances_m = _nearest_poi_rows(query_lat, query_lng, poi_lat, poi_lng)
    if len(pois) == 0:
        matched_ids = matched_names = np.full(len(df), None, dtype=object)
    else:
        rows = rows.to_numpy(zero_copy_only=False)
        matched_ids, matched_names = poi_ids[rows], poi_names[rows]

    result = df.with_columns(
        _numpy_series(df, "id_poi", matched_ids),
        _numpy_series(df, "dist_poi", distances_m),
        _numpy_series(df, "name_poi", matched_names),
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
    3. Adds an ``id_<category>``/``dist_<category>`` column pair per category.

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

    columns = []
    for category in np.unique(categories):
        # A missing category (NaN, NaT) equals nothing, itself included, so its pair of columns stays empty.
        members = np.flatnonzero(categories == category)
        rows, distances_m = _nearest_poi_rows(
            query_lat, query_lng, pc.take(poi_lat, members), pc.take(poi_lng, members)
        )
        if len(members):
            matched_ids = poi_ids[members][rows.to_numpy(zero_copy_only=False)]
        else:
            matched_ids = np.full(len(df), None, dtype=object)
        columns.append(_numpy_series(df, f"id_{category}", matched_ids))
        columns.append(_numpy_series(df, f"dist_{category}", distances_m))

    result = df.with_columns(*columns)
    return result.to_native()


join_with_pois.__module__ = "fastmob.integration"
join_with_pois_by_category.__module__ = "fastmob.integration"
