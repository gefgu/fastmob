"""Road/rail-network distance mirrors of jump_lengths/radius_of_gyration.

`jump_lengths` and `radius_of_gyration` measure straight-line Haversine distance between
points. This module recomputes the two metrics as route length over a prepared
`fastmob.network.RoadNetwork`, falling back to Haversine for each pair where a point is
unsnapped or the graph is disconnected between the two points.
"""

from __future__ import annotations

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import haversine_m_batch
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _from_native,
    _grouping_array,
    _merge_signed_zeros,
    _plain_ids,
    _prepare_trajectory,
    _restore_ids,
)

from ...network.road_graph import RoadNetwork
from ...network.snap import snap_locations_to_graph


def _drop_nan_coordinates(df: nw.DataFrame, lat_col: str, lng_col: str) -> nw.DataFrame:
    """Drop NaN coordinates, which cannot be snapped and which Polars keeps through ``drop_nulls``."""
    return df.filter(~nw.col(lat_col).is_nan(), ~nw.col(lng_col).is_nan())


def _snap_to_nodes(
    network: RoadNetwork,
    df: nw.DataFrame,
    lat_col: str,
    lng_col: str,
    max_distance_m: float,
) -> np.ndarray:
    """Return the graph node of each row's coordinates, -1 where none is within ``max_distance_m``."""
    coords = df.select([lat_col, lng_col]).to_pandas()
    return np.asarray(
        snap_locations_to_graph(coords, network.nodes_df, max_distance_m, lat_col=lat_col, lng_col=lng_col)
    )


def _road_or_haversine_km(
    network: RoadNetwork,
    from_node: np.ndarray,
    to_node: np.ndarray,
    from_lat: np.ndarray,
    from_lng: np.ndarray,
    to_lat: np.ndarray,
    to_lng: np.ndarray,
) -> np.ndarray:
    """Measure many pairs along the network, in a straight line where there is no route.

    1. Asks the network for the route length between each pair of nodes.
    2. Computes the Haversine distance between the pair's coordinates.
    3. Keeps the route length where the nodes are connected, the Haversine distance elsewhere.

    Parameters
    ----------
    network : RoadNetwork
        The prepared network.
    from_node : numpy.ndarray
        Origin node ids, -1 for an unsnapped point.
    to_node : numpy.ndarray
        Destination node ids.
    from_lat : numpy.ndarray
        Origin latitudes.
    from_lng : numpy.ndarray
        Origin longitudes.
    to_lat : numpy.ndarray
        Destination latitudes.
    to_lng : numpy.ndarray
        Destination longitudes.

    Returns
    -------
    numpy.ndarray
        One distance in kilometres per pair.

    Examples
    --------
    >>> import numpy as np, pyarrow as pa
    >>> from fastmob.network import RoadNetwork
    >>> nodes = pa.table({"node_idx": [0, 1], "lat": [0.0, 0.0], "lng": [0.0, 0.001]})
    >>> edges = pa.table({"from_node": [0], "to_node": [1], "weight_ds": [100], "length_m": [500.0]})
    >>> _road_or_haversine_km(
    ...     RoadNetwork.build(edges, nodes), np.array([0]), np.array([1]),
    ...     np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.001]),
    ... ).tolist()
    [0.5]
    """
    distances_m, connected = network.batch_distances(from_node, to_node)
    fallback_km = haversine_m_batch(from_lat, from_lng, to_lat, to_lng) / 1000.0
    road_km = np.asarray(distances_m) / 1000.0
    return np.where(np.asarray(connected), road_km, fallback_km)


def jump_lengths_road(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    network: RoadNetwork,
    uid_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    datetime_col: str | None = None,
    snap_max_distance_m: float = 750.0,
) -> np.ndarray:
    """Jump lengths (km) measured along the road network.

    As in `jump_lengths`, a jump is the distance between consecutive fixes of the same user,
    ordered by datetime, and zero-length jumps are kept. Here the distance is the length of the
    fastest route on ``network``, and a jump falls back to the straight-line (Haversine)
    distance when a fix is not snapped to the network or the two fixes are not connected.

    1. Drops rows without datetime or coordinates and sorts by user and time.
    2. Snaps every fix to its nearest graph node.
    3. Routes between each pair of consecutive fixes of the same user.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend.
    network : RoadNetwork
        A prepared `fastmob.network.RoadNetwork`.
    uid_col : str, optional
        User-ID column; auto-detected when None. Without one the whole frame is one individual.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    snap_max_distance_m : float, optional
        Longest distance to snap a fix to the network, in metres. Jumps touching a farther fix
        use Haversine. Default 750.

    Returns
    -------
    numpy.ndarray
        One value in kilometres per pair of consecutive fixes of the same user.

    Examples
    --------
    >>> import pandas as pd, pyarrow as pa
    >>> from fastmob.measures.individual import jump_lengths_road
    >>> from fastmob.network import RoadNetwork
    >>> nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
    >>> edges = pa.table(
    ...     {"from_node": [0, 1], "to_node": [1, 2], "weight_ds": [100, 100], "length_m": [500.0, 500.0]}
    ... )
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00"]),
    ...     "lat": [0.0, 0.0],
    ...     "lng": [0.0, 0.002],
    ... })
    >>> jump_lengths_road(traj, network=RoadNetwork.build(edges, nodes)).tolist()
    [1.0]
    """
    df, _, lat_col, lng_col, uid_col = _prepare_trajectory(
        traj, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col
    )
    df = _drop_nan_coordinates(df, lat_col, lng_col)

    nodes = _snap_to_nodes(network, df, lat_col, lng_col, snap_max_distance_m)

    uids = None
    if uid_col is not None:
        column = _as_arrow(df.get_column(uid_col))
        if pa.types.is_nested(column.type):
            # NumPy would spread structs and lists over two dimensions. Their codes compare one per row, with a missing
            # id made equal to another missing one, as it is among strings.
            uids = _grouping_array(column).fill_null(len(column)).to_numpy(zero_copy_only=False)
        else:
            uids = df.get_column(uid_col).to_numpy()
    lats = df.get_column(lat_col).to_numpy().astype(np.float64)
    lngs = df.get_column(lng_col).to_numpy().astype(np.float64)

    if lats.size < 2:
        return np.empty(0, dtype=np.float64)

    same_uid = uids[1:] == uids[:-1] if uids is not None else np.ones(lats.size - 1, dtype=bool)

    from_node = nodes[:-1][same_uid]
    to_node = nodes[1:][same_uid]
    if from_node.size == 0:
        return np.empty(0, dtype=np.float64)

    return _road_or_haversine_km(
        network,
        from_node,
        to_node,
        lats[:-1][same_uid],
        lngs[:-1][same_uid],
        lats[1:][same_uid],
        lngs[1:][same_uid],
    )


def radius_of_gyration_road(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    network: RoadNetwork,
    uid_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    snap_max_distance_m: float = 750.0,
) -> IntoDataFrame:
    """Radius of gyration (km) per user, measured along the road network.

    The root-mean-square distance from each of a user's fixes to the arithmetic-mean centroid of
    their fixes, ``r_g(u) = sqrt(mean(d(r_i, r_cm)^2))`` as in `radius_of_gyration`, with ``d``
    the length of the fastest route on ``network``.

    1. Drops rows without user or coordinates.
    2. Takes each user's mean coordinates as their centroid.
    3. Snaps the centroids and the fixes to the network and routes from each fix to its user's
       centroid, falling back to Haversine where there is no route.
    4. Takes the root mean square of each user's distances.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend. No datetime column is needed.
    network : RoadNetwork
        A prepared `fastmob.network.RoadNetwork`.
    uid_col : str, optional
        User-ID column; auto-detected when None. It is required.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    snap_max_distance_m : float, optional
        Longest distance to snap a point to the network, in metres. Default 750.

    Returns
    -------
    dataframe
        One row per user with columns ``[uid_col, "radius_of_gyration"]``, in the input's
        backend.

    Raises
    ------
    ValueError
        When no user-ID column is found.

    Examples
    --------
    >>> import pandas as pd, pyarrow as pa
    >>> from fastmob.measures.individual import radius_of_gyration_road
    >>> from fastmob.network import RoadNetwork
    >>> nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
    >>> edges = pa.table(  # two road segments, each in both directions
    ...     {"from_node": [0, 1, 2, 1], "to_node": [1, 2, 1, 0], "weight_ds": [100] * 4, "length_m": [500.0] * 4}
    ... )
    >>> traj = pd.DataFrame({"uid": [1, 1], "lat": [0.0, 0.0], "lng": [0.0, 0.002]})
    >>> print(radius_of_gyration_road(traj, network=RoadNetwork.build(edges, nodes)).to_string(index=False))
     uid  radius_of_gyration
       1                 0.5
    """
    df = _from_native(unwrap_native(traj))
    _, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col, require_datetime=False, source=traj
    )
    if uid_col is None:
        raise ValueError(
            f"Could not detect a user-id column. Available columns: {df.columns}. Pass uid_col explicitly."
        )

    source = df
    df = (
        _plain_ids(_merge_signed_zeros(df, uid_col), uid_col)
        .drop_nulls(subset=[uid_col, lat_col, lng_col])
        .with_columns(nw.col(lat_col).cast(nw.Float64), nw.col(lng_col).cast(nw.Float64))
    )
    df = _drop_nan_coordinates(df, lat_col, lng_col)
    if len(df) == 0:
        return nw.from_dict(
            {uid_col: [], "radius_of_gyration": []},
            backend=df.implementation,
        ).to_native()

    centroid = df.group_by(uid_col).agg(nw.col(lat_col).mean(), nw.col(lng_col).mean())
    centroid_node = _snap_to_nodes(network, centroid, lat_col, lng_col, snap_max_distance_m)
    centroid = centroid.with_columns(
        nw.new_series("__centroid_node__", centroid_node, backend=df.implementation).alias("__centroid_node__")
    ).rename({lat_col: "__centroid_lat__", lng_col: "__centroid_lng__"})

    merged = df.join(centroid, on=uid_col, how="left")
    stop_node = _snap_to_nodes(network, merged, lat_col, lng_col, snap_max_distance_m)

    dist_km = _road_or_haversine_km(
        network,
        stop_node,
        merged.get_column("__centroid_node__").to_numpy().astype(np.int64),
        merged.get_column(lat_col).to_numpy().astype(np.float64),
        merged.get_column(lng_col).to_numpy().astype(np.float64),
        merged.get_column("__centroid_lat__").to_numpy().astype(np.float64),
        merged.get_column("__centroid_lng__").to_numpy().astype(np.float64),
    )

    result = nw.from_dict(
        {uid_col: merged.get_column(uid_col).to_list(), "__dist_km__": dist_km},
        backend=df.implementation,
    ).with_columns((nw.col("__dist_km__") ** 2).alias("__dist_km_sq__"))
    # Squared in its own column: Narwhals warns that pandas cannot push down `(col**2).mean()`.
    result = result.group_by(uid_col).agg(nw.col("__dist_km_sq__").mean().alias("__mean_sq__"))
    result = result.with_columns((nw.col("__mean_sq__") ** 0.5).alias("radius_of_gyration")).select(
        [uid_col, "radius_of_gyration"]
    )
    return _restore_ids(result.to_native(), source, uid_col)


# Compatibility aliases retained for callers that adopted the first network
# API.  The public names make the distance mode explicit rather than merely
# changing the unit suffix.
jump_lengths_km = jump_lengths_road
radius_of_gyration_km = radius_of_gyration_road
jump_lengths_road.__module__ = "fastmob.measures.individual"
radius_of_gyration_road.__module__ = "fastmob.measures.individual"
