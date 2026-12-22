"""Network-constrained distance: road/rail graph construction and routing."""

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


def haversine_m_batch(lat1, lng1, lat2, lng2):
    """Compute distances in metres; prefer ``fastmob.utils.haversine``."""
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
