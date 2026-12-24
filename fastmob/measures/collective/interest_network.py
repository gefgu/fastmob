"""Collective location interest networks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import interest_network as _interest_network
from fastmob.utils._common import (
    _as_arrow,
    _factorize_arrow_values,
    _from_native,
    _plain_ids,
    _to_native,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.locations_dataframe import Locations
    from fastmob.core.staypoints_dataframe import Staypoints


def interest_network(staypoints: Staypoints | IntoDataFrame, locations: Locations) -> IntoDataFrame:
    """Return pairs of global locations visited by the same people.

    Each output row is an undirected edge. ``n_people`` is the number of
    distinct users that visited both endpoint locations at least once;
    repeated staypoints do not increase an edge's weight. Endpoint orientation
    and output rows follow the supplied global Locations catalogue order.

    1. Check the staypoints' location IDs against the catalogue.
    2. Keep one row per distinct (user, location) pair.
    3. Replace users by codes and locations by their position in the catalogue.
    4. Count, in Rust, the users shared by each pair of locations, and map the positions back to IDs.

    Parameters
    ----------
    staypoints : Staypoints or dataframe
        Staypoints assigned to ``locations``. Raw dataframe-like input is
        validated through `Staypoints.coerce`.
    locations : Locations
        Global location catalogue linked to the staypoint ``location_id``
        column.

    Returns
    -------
    dataframe
        Same backend as ``staypoints`` with columns ``location_id_a``,
        ``location_id_b``, and ``n_people``.

    Raises
    ------
    TypeError
        If ``locations`` is not a `Locations` instance.
    ValueError
        If ``locations`` is user-scoped, the staypoints have no user-ID column, or they reference a location
        absent from the catalogue.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.measures.collective import interest_network
    >>> staypoints = Staypoints(
    ...     pd.DataFrame(
    ...         {
    ...             "uid": ["u1", "u1", "u2", "u2"],
    ...             "started_at": pd.to_datetime(["2020-01-01 08:00"] * 4),
    ...             "finished_at": pd.to_datetime(["2020-01-01 09:00"] * 4),
    ...             "location_id": [1, 2, 1, 2],
    ...         }
    ...     )
    ... )
    >>> locations = Locations(
    ...     pd.DataFrame({"location_id": [1, 2], "center_lat": [0.0, 0.0], "center_lng": [0.0, 1.0]}),
    ...     scope="global",
    ... )
    >>> print(interest_network(staypoints, locations).to_string(index=False))
     location_id_a  location_id_b  n_people
                 1              2         2
    """
    from fastmob.core.locations_dataframe import Locations
    from fastmob.core.staypoints_dataframe import Staypoints

    if not isinstance(locations, Locations):
        raise TypeError("interest_network requires a Locations instance")
    locations.require_global()
    sp = Staypoints.coerce(staypoints)
    if sp.uid_col is None:
        raise ValueError("interest_network requires Staypoints with a user-ID column")

    assigned = sp.associate_global_locations(locations, location_id_col=locations.location_id_col)
    frame = _plain_ids(_from_native(assigned.df), assigned.uid_col)
    catalogue = _from_native(locations.df)
    location_id_col = locations.location_id_col
    if location_id_col != "location_id":
        catalogue = catalogue.rename({location_id_col: "location_id"})

    memberships = frame.select([assigned.uid_col, "location_id"]).drop_nulls().unique()
    catalogue_ids = pa.array(_as_arrow(catalogue.get_column("location_id")))
    if len(memberships) == 0:
        no_ids = catalogue_ids.slice(0, 0)
        no_counts = pa.array([], type=pa.uint64())
        return _to_native({"location_id_a": no_ids, "location_id_b": no_ids, "n_people": no_counts}, frame)

    user_codes, _ = _factorize_arrow_values(memberships.get_column(assigned.uid_col), sort=False, labels=False)
    ranks = pc.index_in(pa.array(_as_arrow(memberships.get_column("location_id"))), value_set=catalogue_ids)
    if ranks.null_count:
        raise ValueError("Staypoints contains location IDs absent from the global Locations catalogue")
    ranks_a, ranks_b, n_people = _interest_network(user_codes, pc.cast(ranks, pa.uint32()))
    return _to_native(
        {
            "location_id_a": pc.take(catalogue_ids, _as_arrow(ranks_a)),
            "location_id_b": pc.take(catalogue_ids, _as_arrow(ranks_b)),
            "n_people": n_people,
        },
        frame,
    )
