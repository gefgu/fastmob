from __future__ import annotations

from typing import NamedTuple

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import (
    individual_mobility_network_indexed,
    individual_mobility_network_presorted,
)
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _skip_missing_coordinates,
    _take_uid_values,
    _timestamp_arrow,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


class _EdgeRows(NamedTuple):
    """What the mobility-network kernels return: one row per user and directed edge."""

    lat_origins: pa.Array
    lng_origins: pa.Array
    lat_dests: pa.Array
    lng_dests: pa.Array
    n_trips: pa.Array
    user_indices: np.ndarray


def individual_mobility_network(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    self_loops: bool = False,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the individual mobility network as a directed edge-list DataFrame.

    An Individual Mobility Network (IMN) of an individual :math:`u` is a
    directed weighted graph :math:`G_u = (V, E)` where :math:`V` is the set
    of distinct visited locations and :math:`E` is the set of directed trips
    between locations [RGNPPG2014], [BL2012], [SQBB2010].  The edge weight
    function

    .. math::

        \\omega: E \\to \\mathbb{N}

    returns the number of times :math:`u` travelled that edge.

    1. Resolves the column names, drops rows with a null datetime and casts the coordinates to
       ``Float64``. Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Groups the rows by user in time order, in place when they are already stored that way with
       finite coordinates, else through an index that skips rows without a valid coordinate.
    3. In Rust, counts each move between consecutive points; a location is an exact
       ``(lat, lng)`` pair.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    self_loops : bool, optional
        When False (default), a step that stays at the same location adds no edge. When True, it
        counts towards a ``(loc, loc)`` edge.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        One row per directed edge with columns
        ``[uid_col, "lat_origin", "lng_origin", "lat_dest", "lng_dest", "n_trips"]`` (without the
        uid column for a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import individual_mobility_network
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
    ...     "lat": [0.0, 1.0, 0.0, 1.0],
    ...     "lng": [0.0, 1.0, 0.0, 1.0],
    ... })
    >>> print(individual_mobility_network(traj).to_string(index=False))
     uid  lat_origin  lng_origin  lat_dest  lng_dest  n_trips
       1         0.0         0.0       1.0       1.0        2
       1         1.0         1.0       0.0       0.0        1

    References
    ----------
    - [RGNPPG2014] Rinzivillo, S., Gabrielli, L., Nanni, M., Pappalardo, L., Pedreschi, D. & Giannotti, F. (2012) The purpose of motion: Learning activities from Individual Mobility Networks. Proceedings of the 2014 IEEE International Conference on Data Science and Advanced Analytics, 312-318, https://ieeexplore.ieee.org/document/7058090
    - [BL2012] Bagrow, J. P. & Lin, Y.-R. (2012) Mesoscopic Structure and Social Aspects of Human Mobility. PLOS ONE 7(5): e37676. https://doi.org/10.1371/journal.pone.0037676
    - [SQBB2010] Song, C., Qu, Z., Blumm, N. & Barabasi, A. L. (2010) Limits of Predictability in Human Mobility. Science 327(5968), 1018-1021, https://science.sciencemag.org/content/327/5968/1018
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _drop_null_datetimes(_with_datetime_column(df, datetime_col), datetime_col)
    df = _skip_missing_coordinates(df, lat_col, lng_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), _timestamp_arrow(df, datetime_col), coordinates=(lats, lngs)
    )
    if indices is None:
        raw = individual_mobility_network_presorted(lats, lngs, ends, self_loops)
    else:
        raw = individual_mobility_network_indexed(lats, lngs, indices, ends, self_loops)
    edges = _EdgeRows(*raw)

    return _to_user_frame(
        df,
        uid_col,
        _take_uid_values(uid_values, edges.user_indices),
        {
            "lat_origin": _as_arrow(edges.lat_origins),
            "lng_origin": _as_arrow(edges.lng_origins),
            "lat_dest": _as_arrow(edges.lat_dests),
            "lng_dest": _as_arrow(edges.lng_dests),
            "n_trips": _as_arrow(edges.n_trips),
        },
    )
