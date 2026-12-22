"""Nearest reference point of each query point, shared by graph snapping and the POI joins."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fastmob.utils._common import _as_arrow


def nearest_candidate(
    query_lat: pa.Array,
    query_lng: pa.Array,
    ref_lat: pa.Array,
    ref_lng: pa.Array,
    max_distance_m: float = float("inf"),
) -> tuple[pa.Array, pa.Array]:
    """Find each query point's nearest reference point by exact Haversine distance.

    1. With no query or no reference points, matches nothing.
    2. Otherwise builds the spatial index and runs the queries in Rust.
    3. Turns the kernel's ``-1`` (no match, for example a NaN query point) into a null.

    Parameters
    ----------
    query_lat : pyarrow.Array
        ``float64`` latitudes to look up, without nulls.
    query_lng : pyarrow.Array
        ``float64`` longitudes to look up, without nulls.
    ref_lat : pyarrow.Array
        ``float64`` latitudes of the reference points (e.g. POIs), without nulls.
    ref_lng : pyarrow.Array
        ``float64`` longitudes of the reference points, without nulls.
    max_distance_m : float, optional
        Longest distance to match over, in metres. Default: no limit.

    Returns
    -------
    rows : pyarrow.Array
        ``int64`` row of each query point's nearest reference point, null where there is none. Ready for `pc.take`.
    distances_m : pyarrow.Array
        ``float64`` distance to that point in metres, ``inf`` where there is none.

    Examples
    --------
    >>> import pyarrow as pa
    >>> rows, distances = nearest_candidate(
    ...     pa.array([0.0, float("nan")]), pa.array([0.0, 0.0]), pa.array([1.0, 0.0]), pa.array([0.0, 0.0])
    ... )
    >>> rows.to_pylist(), distances.to_pylist()
    ([1, None], [0.0, inf])
    """
    from fastmob._core import nearest_nodes_arrow

    n_queries = len(query_lat)
    if len(ref_lat) == 0 or n_queries == 0:
        return pa.nulls(n_queries, pa.int64()), pa.repeat(pa.scalar(float("inf")), n_queries)

    rows, distances_m = nearest_nodes_arrow(query_lat, query_lng, ref_lat, ref_lng, max_distance_m)
    rows = _as_arrow(rows)
    return pc.if_else(pc.greater_equal(rows, 0), rows, pa.scalar(None, pa.int64())), _as_arrow(distances_m)
