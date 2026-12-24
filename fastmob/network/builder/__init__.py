"""Build a routable road or rail graph from Overture Maps transportation data.

Fetches ``theme=transportation/type=segment`` for a bounding box, splits each segment's geometry into pieces
between consecutive connectors (the points where a route can turn), and turns those pieces into directed graph
edges weighted by travel time (car roads: 80% of the speed limit, falling back to a default per road class;
walking: a fixed pace; rail: a fixed speed per class).

Node coordinates are interpolated on each segment's own geometry at the connector's ``at`` fraction, so the
``type=connector`` data does not have to be fetched.

The package is split by role:

- ``_road`` and ``_rail``: the public ``fetch_*`` and ``build_*`` functions.
- ``_overture``: the DuckDB query for segment pieces.
- ``_access``: speed limits and access restrictions.
- ``_tables``: the node and edge tables.
- ``_cache``: the saved road graph on disk.
"""

from ._rail import build_rail_graph, fetch_rail_network
from ._road import build_road_graph, fetch_road_network

# Public names are documented and recorded under the package, not under the private module that defines them
# (``scripts/update_reference_tables.py`` matches examples to reference entries by these names).
for _public in (build_rail_graph, build_road_graph, fetch_rail_network, fetch_road_network):
    _public.__module__ = __name__
del _public

__all__ = ["build_rail_graph", "build_road_graph", "fetch_rail_network", "fetch_road_network"]
