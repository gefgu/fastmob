"""Turn the columns returned by the Rust model kernels into fastmob dataframes."""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.core import FlowDataFrame, Locations, TrajDataFrame
from fastmob.utils._common import _as_arrow

if TYPE_CHECKING:
    from fastmob.core.locations_dataframe import ModelLocations


def _trajectory_frame(
    uids: pa.Array | list[Hashable],
    lats: pa.Array,
    lngs: pa.Array,
    timestamps: pa.Array,
    backend: nw.Implementation,
    *,
    parameters: dict[str, Any] | None = None,
) -> TrajDataFrame:
    """Build the trajectory returned by a generation model, sorted by user and time.

    Parameters
    ----------
    uids : pyarrow.Array or list
        User of each row.
    lats : pyarrow.Array
        ``float64`` latitude of each row.
    lngs : pyarrow.Array
        ``float64`` longitude of each row.
    timestamps : pyarrow.Array
        ``int64`` seconds since the Unix epoch of each row.
    backend : narwhals.Implementation
        Dataframe library of the result: the one of the input locations.
    parameters : dict, optional
        Stored on the trajectory's ``parameters``.

    Returns
    -------
    TrajDataFrame
        Columns ``uid``, ``datetime``, ``lat`` and ``lng``.

    Examples
    --------
    >>> import narwhals as nw
    >>> import pyarrow as pa
    >>> trajectory = _trajectory_frame(
    ...     pa.array([1, 1]),
    ...     pa.array([0.0, 1.0]),
    ...     pa.array([0.0, 0.0]),
    ...     pa.array([60, 0]),
    ...     nw.Implementation.PYARROW,
    ... )
    >>> trajectory.df.column("lat").to_pylist()
    [1.0, 0.0]
    """
    frame = nw.from_dict(
        {
            "uid": uids,
            "lat": pa.array(lats),
            "lng": pa.array(lngs),
            "datetime": pc.cast(pa.array(timestamps), pa.timestamp("s")),
        },
        backend=backend,
    )
    return TrajDataFrame(
        frame.sort(["uid", "datetime"]).select(["uid", "datetime", "lat", "lng"]).to_native(),
        parameters=parameters,
    )


def _flow_frame(
    locations: Locations,
    prepared: ModelLocations,
    origins: pa.Array,
    destinations: pa.Array,
    values: pa.Array | pa.ChunkedArray,
) -> FlowDataFrame:
    """Build flows labelled with location ids from the row positions a flow kernel returns.

    Parameters
    ----------
    locations : Locations
        Catalogue the flows run between; kept on the result.
    prepared : ModelLocations
        ``locations.model_input()``, whose rows the positions refer to.
    origins : pyarrow.Array
        Row position of the origin of each pair.
    destinations : pyarrow.Array
        Row position of the destination of each pair.
    values : pyarrow.Array or pyarrow.ChunkedArray
        Flow or probability of each pair.

    Returns
    -------
    FlowDataFrame
        Columns ``origin``, ``destination`` and ``flow``.

    Examples
    --------
    >>> import pandas as pd
    >>> import pyarrow as pa
    >>> places = pd.DataFrame({"tile_id": ["a", "b"], "lat": [0.0, 0.0], "lng": [0.0, 1.0]})
    >>> locations = Locations.from_tessellation(places)
    >>> flows = _flow_frame(locations, locations.model_input(), pa.array([0]), pa.array([1]), pa.array([2.0]))
    >>> flows.df.to_dict("records")
    [{'origin': 'a', 'destination': 'b', 'flow': 2.0}]
    """
    ids = _as_arrow(prepared.location_ids())
    frame = nw.from_dict(
        {
            "origin": pc.take(ids, pa.array(origins)),
            "destination": pc.take(ids, pa.array(destinations)),
            "flow": pa.array(values),
        },
        backend=prepared.frame.implementation,
    ).to_native()
    return FlowDataFrame(frame, locations=locations, tile_id=locations.location_id_col)
