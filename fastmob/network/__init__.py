"""Distances and flows along road and rail networks.

The usual steps:

1. Build a graph: `build_road_graph` or `build_rail_graph`.
2. Prepare it for routing: `RoadNetwork.build`.
3. Attach points to it: `snap_locations_to_graph`.
4. Ask for route distances, geometries or flows, or map-match a trace with `match_trajectory`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastmob.constants import (
    CAR_SPEED_FACTOR,
    DEFAULT_RAIL_CLASSES,
    DEFAULT_RAIL_SPEED_KMH_BY_CLASS,
    DEFAULT_SPEED_KMH_BY_CLASS,
    DRIVABLE_CLASSES,
)

from .builder import build_rail_graph, build_road_graph, fetch_rail_network, fetch_road_network
from .match import match_trajectory
from .od_flow import od_desire_lines
from .road_graph import RoadNetwork
from .snap import snap_locations_to_graph

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def haversine_m_batch(lat1: ArrayLike, lng1: ArrayLike, lat2: ArrayLike, lng2: ArrayLike) -> np.ndarray:
    """Compute straight-line distances in metres; prefer ``fastmob.utils.haversine``.

    Kept only so that code importing this public name from ``fastmob.network`` keeps working.

    Parameters
    ----------
    lat1 : array-like of float
        Origin latitudes in degrees.
    lng1 : array-like of float
        Origin longitudes in degrees.
    lat2 : array-like of float
        Destination latitudes in degrees.
    lng2 : array-like of float
        Destination longitudes in degrees.

    Returns
    -------
    numpy.ndarray
        One distance per pair.

    Examples
    --------
    >>> from fastmob.network import haversine_m_batch
    >>> round(float(haversine_m_batch([0.0], [0.0], [0.0], [1.0])[0]))
    111195
    """
    from fastmob.utils import haversine

    return haversine(lat1, lng1, lat2, lng2)


__all__ = [
    "CAR_SPEED_FACTOR",
    "DEFAULT_RAIL_CLASSES",
    "DEFAULT_RAIL_SPEED_KMH_BY_CLASS",
    "DEFAULT_SPEED_KMH_BY_CLASS",
    "DRIVABLE_CLASSES",
    "RoadNetwork",
    "build_rail_graph",
    "build_road_graph",
    "fetch_rail_network",
    "fetch_road_network",
    "haversine_m_batch",
    "match_trajectory",
    "od_desire_lines",
    "snap_locations_to_graph",
]
