"""Clustering trajectories by shape (as opposed to `fastmob.preprocessing.
cluster`, which clusters *stop-location points* within one user's own
trajectory).

Ported from tracktable's `cluster_trajectories_shape` /
`distance_geometry_by_distance`: each trajectory is reduced to a compact,
rotation/translation-invariant distance-geometry signature (see
`fastmob-core/src/trajectory/shape_signature.rs`), then those signature
vectors are clustered with a Euclidean-eps DBSCAN (deliberately not
tracktable's own box/Chebyshev-metric DBSCAN, since signature values are
already normalized to `[0,1]`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

from fastmob._core import cluster_trajectory_shape_signatures, trajectory_shape_signatures
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.trajectory._distance import _single_sequence
from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _from_native,
    _grouping_array,
    _plain_ids,
    _restore_ids,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


def cluster_trajectory_shapes(
    trajectories: Sequence[IntoDataFrame | BaseDataFrame],
    depth: int = 4,
    epsilon: float = 0.05,
    min_cluster_size: int = 2,
    *,
    lat_col: str | None = None,
    lng_col: str | None = None,
    datetime_col: str | None = None,
) -> np.ndarray:
    """Cluster a list of independent trajectories by their overall shape.

    1. Clean and time-sort each trajectory.
    2. Reduce it to a distance-geometry signature that ignores position, rotation and size.
    3. Cluster the signatures with DBSCAN (Euclidean distance).

    Parameters
    ----------
    trajectories : sequence of dataframe or TrajDataFrame
        One trajectory per element (one user's or one trip's points), each with at least 2 points.
    depth : int, optional
        Number of distance-geometry levels; the signature has ``depth * (depth + 1) // 2`` values. Higher values
        capture finer shape detail. Default 4.
    epsilon : float, optional
        DBSCAN neighbourhood radius over the signature space, whose values are in ``[0, 1]``. Default 0.05.
    min_cluster_size : int, optional
        DBSCAN minimum points per cluster, at least 2. Default 2.
    lat_col : str, optional
        Latitude column; auto-detected per trajectory when None.
    lng_col : str, optional
        Longitude column; auto-detected per trajectory when None.
    datetime_col : str, optional
        Datetime column; auto-detected per trajectory when None.

    Returns
    -------
    numpy.ndarray
        One cluster label per input trajectory, in input order. ``-1``
        marks DBSCAN noise (an outlier shape), matching
        `fastmob.preprocessing.cluster`'s convention.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> from fastmob.trajectory import cluster_trajectory_shapes
    >>> line_a = pd.DataFrame({
    ...     "lat": [0.0, 1.0, 2.0], "lng": [0.0, 0.0, 0.0],
    ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
    ... })
    >>> line_b = pd.DataFrame({
    ...     "lat": [10.0, 11.0, 12.0], "lng": [10.0, 10.0, 10.0],
    ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
    ... })
    >>> labels = cluster_trajectory_shapes([line_a, line_b], depth=2, epsilon=0.1)
    >>> bool(labels[0] == labels[1])
    True
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if len(trajectories) == 0:
        return np.empty(0, dtype=np.int64)

    requirement = "cluster_trajectory_shapes requires each list element to be a single user's trajectory"
    prepared = []
    for traj in trajectories:
        df, lat, lng = _single_sequence(
            traj,
            requirement=requirement,
            datetime_col=datetime_col,
            lat_col=lat_col,
            lng_col=lng_col,
        )
        prepared.append((df.get_column(lat).to_numpy(), df.get_column(lng).to_numpy()))

    signature_len = depth * (depth + 1) // 2
    flat_signatures = trajectory_shape_signatures(prepared, depth)
    labels = cluster_trajectory_shape_signatures(flat_signatures, signature_len, epsilon, min_cluster_size)
    return np.asarray(labels)


cluster_trajectory_shapes.__module__ = "fastmob.trajectory"


def cluster_trajectory_shapes_from_segments(
    traj: IntoDataFrame | BaseDataFrame,
    segment_col: str = "segment_id",
    uid_col: str | None = None,
    depth: int = 4,
    epsilon: float = 0.05,
    min_cluster_size: int = 2,
    *,
    lat_col: str | None = None,
    lng_col: str | None = None,
    datetime_col: str | None = None,
) -> IntoDataFrame:
    """Cluster the shapes of the segments of a frame, such as `segment` output or `Triplegs.points`.

    1. Split the rows by ``segment_col`` (and ``uid_col`` when given).
    2. Cluster the segments with `cluster_trajectory_shapes`.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Points with a segment id column (for example the output of `fastmob.preprocessing.segment`).
    segment_col : str, optional
        Column identifying the rows of one trajectory. Default ``"segment_id"``.
    uid_col : str, optional
        When given, a segment is a ``(uid_col, segment_col)`` pair; segment ids usually restart per user. It is
        not auto-detected.
    depth : int, optional
        See `cluster_trajectory_shapes`. Default 4.
    epsilon : float, optional
        See `cluster_trajectory_shapes`. Default 0.05.
    min_cluster_size : int, optional
        See `cluster_trajectory_shapes`. Default 2.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    datetime_col : str, optional
        Datetime column; auto-detected when None.

    Returns
    -------
    DataFrame
        The distinct ``(uid_col?, segment_col)`` keys with an added
        ``shape_cluster`` column (``-1`` for noise), in the same backend as input.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.trajectory import cluster_trajectory_shapes_from_segments
    >>> traj = pd.DataFrame({
    ...     "segment_id": [0, 0, 0, 1, 1, 1],
    ...     "lat": [0.0, 1.0, 2.0, 10.0, 11.0, 12.0], "lng": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
    ...     "datetime": pd.date_range("2020-01-01", periods=6, freq="h"),
    ... })
    >>> cluster_trajectory_shapes_from_segments(traj, depth=2, epsilon=0.1)["shape_cluster"].tolist()
    [0, 0]
    """
    nw_df = _from_native(unwrap_native(traj))
    group_cols = [uid_col, segment_col] if uid_col else [segment_col]
    source = nw_df
    nw_df = _plain_ids(nw_df, *group_cols)
    # Polars compares a column with few list or struct values: match those users by code instead.
    match_col = uid_col
    if uid_col and isinstance(nw_df.schema[uid_col], (nw.Struct, nw.List, nw.Array)):
        match_col = "__uid_code__"
        codes = _grouping_array(_as_arrow(nw_df.get_column(uid_col)))
        nw_df = nw_df.with_columns(_arrow_series(nw_df, match_col, codes))
    match_cols = [match_col, segment_col] if uid_col else [segment_col]
    keys = nw_df.select(list(dict.fromkeys([*group_cols, *match_cols]))).unique(subset=match_cols, maintain_order=True)

    trajectories = []
    for row in keys.iter_rows(named=True):
        mask = nw.col(segment_col) == row[segment_col]
        if uid_col:
            mask = mask & (nw.col(match_col) == row[match_col])
        trajectories.append(nw_df.filter(mask).to_native())

    labels = cluster_trajectory_shapes(
        trajectories,
        depth=depth,
        epsilon=epsilon,
        min_cluster_size=min_cluster_size,
        lat_col=lat_col,
        lng_col=lng_col,
        datetime_col=datetime_col,
    )
    result = keys.with_columns(nw.new_series("shape_cluster", np.asarray(labels), backend=keys.implementation))
    return _restore_ids(result.select([*group_cols, "shape_cluster"]).to_native(), source, *group_cols)


cluster_trajectory_shapes_from_segments.__module__ = "fastmob.trajectory"
