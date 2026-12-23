"""The code path behind the privacy risk measures that know a number of places.

Each of those public functions in `fastmob.privacy` only names its attack and calls `assess_risk`, which prepares the columns,
runs the Rust kernel ``privacy_assess_risk`` and builds the result with `_risk_table` or `_instance_table`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import latlng_to_h3_numpy, privacy_assess_risk
from fastmob.constants import NO_CELL
from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _decoded_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _factorize_arrow_values,
    _from_dict,
    _from_native,
    _hashable,
    _is_nested,
    _nested_keys,
    _parsed_datetimes,
    _plain_ids,
    _restore_ids,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from collections.abc import Hashable

    from narwhals.typing import IntoDataFrame

    from fastmob._core import PrivacyRiskResult
    from fastmob.core.base import BaseDataFrame
    from fastmob.core.locations_dataframe import Locations
    from fastmob.utils._common import ColumnLike

AttackName = Literal["location", "sequence", "time", "unique_location", "frequency", "probability", "proportion"]

# Row index the kernel gives to an element that stands for a place rather than for one input row.
_NO_ROW = (1 << 64) - 1

_TIME_KEY_FORMATS = {
    "year": "%Y",
    "month": "%Y%m",
    "day": "%Y%m%d",
    "hour": "%Y%m%d%H",
    "minute": "%Y%m%d%H%M",
    "second": "%Y%m%d%H%M%S",
}


def _target_indices(
    df: nw.DataFrame,
    uid_col: str | None,
    uid_values: pa.Array | pa.ChunkedArray | None,
    targets: list[Hashable] | IntoDataFrame | None,
    source: nw.DataFrame,
) -> pa.Array:
    """Turn the requested users into their positions in ``uid_values``; unknown ids are dropped.

    ``source`` is the input before `_plain_ids`: the requested ids are written the way that function wrote its ids.
    """
    if uid_col is None:
        return pa.array([0] if len(df) else [], type=pa.uint64())
    if targets is None:
        target_uids = df.select(uid_col).unique().sort(uid_col).get_column(uid_col).to_list()
    elif isinstance(targets, list):
        target_uids = targets
        if source.implementation is nw.Implementation.PYARROW:
            kind = source.to_native().schema.field(uid_col).type
            if _is_nested(kind):
                target_uids = _nested_keys(pa.array(targets, kind)).to_pylist()
    else:
        wanted = _plain_ids(_from_native(targets), uid_col).select(uid_col).unique().sort(uid_col)
        target_uids = wanted.get_column(uid_col).to_list()
    positions = {_hashable(value): index for index, value in enumerate(uid_values.to_pylist())}
    found = [positions[key] for key in map(_hashable, target_uids) if key in positions]
    return pa.array(found, type=pa.uint64())


def _time_keys(df: nw.DataFrame, datetime_col: str, precision: str) -> pa.Array:
    """Encode each row's time, truncated to ``precision``, as an integer code the kernel can compare."""
    normalized = precision.lower()
    if normalized not in _TIME_KEY_FORMATS:
        raise ValueError("time_precision must be one of: Year, Month, Day, Hour, Minute, Second")
    values = (
        _parsed_datetimes(df.select(datetime_col), datetime_col)
        .select(nw.col(datetime_col).dt.to_string(_TIME_KEY_FORMATS[normalized]))
        .get_column(datetime_col)
    )
    codes, _ = _factorize_arrow_values(values, sort=False, labels=False)
    return codes


def _uids(uid_values: pa.Array | pa.ChunkedArray | None, indices: ColumnLike) -> list[int] | pa.Array | pa.ChunkedArray:
    """Look up the user id of each position; without a user column everybody is user 1."""
    if uid_values is None:
        return [1] * len(indices)
    return pc.take(uid_values, pa.array(indices, type=pa.uint64()))


def _stand_in_cells(df: nw.DataFrame, location_id_col: str, locations: Locations) -> pa.Array:
    """Return one H3 cell per row that stands for its location in the global catalogue.

    The kernel reads external location ids as H3 cells (it orders equally visited ones by cell centre) and aborts on
    anything else, so the ids, of any type, are not passed to it. Each location gets a cell of its own instead, and
    the cells' centres are in the order of the catalogue's centres. A row without a location gets the kernel's
    invalid cell, which leaves it out.

    Parameters
    ----------
    df : narwhals.DataFrame
        Rows with a location id column.
    location_id_col : str
        That column.
    locations : Locations
        Global catalogue holding every id of the column.

    Returns
    -------
    pyarrow.Array
        ``uint64`` cells.

    Raises
    ------
    ValueError
        If an id is not in the catalogue.

    Examples
    --------
    >>> cells = _stand_in_cells(df, "location_id", locations)  # doctest: +SKIP
    """
    catalogue = _from_native(locations.df).sort(
        locations.center_lat_col, locations.center_lng_col, locations.location_id_col
    )
    known = _decoded_arrow(catalogue.get_column(locations.location_id_col))
    ids = _decoded_arrow(df.get_column(location_id_col))
    if pa.types.is_floating(ids.type):
        ids = pc.if_else(pc.is_nan(ids), None, ids)  # pandas keeps missing integers as NaN
    absent = "Input contains location IDs absent from the global Locations catalogue"
    try:
        rows = pc.index_in(ids.cast(known.type), value_set=known, skip_nulls=True)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        raise ValueError(absent) from error
    if rows.null_count != ids.null_count:
        raise ValueError(absent)
    # Resolution-15 cells are about a metre wide, so points 1e-4 degrees apart are in different ones.
    lats = -80.0 + np.arange(len(known), dtype=np.float64) * 1e-4
    cells = _as_arrow(latlng_to_h3_numpy(lats, np.zeros_like(lats), 15)).cast(pa.uint64())
    return pc.fill_null(pc.take(cells, rows), pa.scalar(NO_CELL, type=pa.uint64()))


def _check_h3_resolution(h3_resolution: int) -> None:
    """Raise a ValueError unless ``h3_resolution`` is an integer from 0 to 15."""
    if isinstance(h3_resolution, bool) or not isinstance(h3_resolution, int) or not 0 <= h3_resolution <= 15:
        raise ValueError("h3_resolution must be an integer between 0 and 15")


def _location_cells(df: nw.DataFrame, locations: Locations, location_id_col: str, force_instances: bool) -> pa.Array:
    """Check an external catalogue and the ids of ``df``, and return the `_stand_in_cells` of its rows."""
    if locations.scope != "global":
        raise ValueError("privacy risk assessment requires global Locations")
    if location_id_col not in df.columns:
        raise ValueError(f"Input data is missing global location-ID column {location_id_col!r}")
    cells = _stand_in_cells(df, location_id_col, locations)
    if force_instances:
        raise ValueError("force_instances is not supported with externally assigned global locations")
    return cells


def _risk_table(
    df: nw.DataFrame,
    result: PrivacyRiskResult,
    uid_values: pa.Array | pa.ChunkedArray | None,
    uid_col: str | None,
) -> IntoDataFrame:
    """Build the one-row-per-user result (``force_instances=False``), sorted by user."""
    output_uid = uid_col or "uid"
    columns = {output_uid: _uids(uid_values, result.user_indices), "risk": result.risks}
    return _from_dict(columns, df.implementation).sort(output_uid).to_native()


def _instance_table(
    df: nw.DataFrame,
    result: PrivacyRiskResult,
    uid_values: pa.Array | pa.ChunkedArray | None,
    uid_col: str | None,
    lat_col: str,
    lng_col: str,
    datetime_col: str | None,
) -> IntoDataFrame:
    """Build the one-row-per-instance-element result (``force_instances=True``).

    ``datetime_col`` is None for the attacks that do not use time; otherwise each element gets the time of the input
    row it came from.
    """
    output_uid = uid_col or "uid"
    columns = {
        lat_col: result.force_lats,
        lng_col: result.force_lngs,
    }
    if datetime_col is not None:
        values = df.get_column(datetime_col).to_list()
        columns[datetime_col] = [None if row == _NO_ROW else values[row] for row in result.row_indices.to_pylist()]
    columns.update(
        {
            output_uid: _uids(uid_values, result.force_user_indices),
            "instance": result.instances,
            "instance_elem": result.elems,
            "prob": result.probs,
        }
    )
    return _from_dict(columns, df.implementation).sort([output_uid, "instance", "instance_elem"]).to_native()


def assess_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    attack: AttackName,
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    tolerance: float = 0.0,
    time_precision: str | None = None,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    require_datetime: bool = False,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Run one re-identification attack and return its result table.

    1. Check the numeric arguments and resolve the column names.
    2. With ``locations``, check the trajectory's location ids against the catalogue.
    3. Group the rows by user, in time order for the ``"sequence"`` attack, and encode the visit times when
       ``time_precision`` is given.
    4. Call the Rust kernel, which turns coordinates into H3 cells (unless ids were given), lists what an attacker
       could know about each target and counts the users compatible with it.
    5. Build the table with `_risk_table` or `_instance_table`.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    knowledge_length : int
        How many items the attacker knows (at least 1).
    attack : str
        What an item is; one of `AttackName`.
    targets : list or dataframe, optional
        Users to assess; None assesses every user.
    force_instances : bool, optional
        Return every knowledge instance instead of one risk per user.
    tolerance : float, optional
        Relative error allowed on counts, probabilities or proportions.
    time_precision : str, optional
        Truncation of the visit times, for the ``"time"`` attack.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    require_datetime : bool, optional
        Whether the attack needs a datetime column.
    h3_resolution : int, optional
        H3 resolution of a place.
    locations : Locations, optional
        Global catalogue whose ids replace the H3 cells.
    location_id_col : str, optional
        Column of ``traj`` with those ids.

    Returns
    -------
    DataFrame
        See `fastmob.privacy.location_risk`.

    Raises
    ------
    ValueError
        For an out-of-range argument, or location ids or a catalogue that cannot be used.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"uid": ["a", "a", "b"], "lat": [0.0, 1.0, 0.0], "lng": [0.0, 1.0, 0.0]})
    >>> assess_risk(traj, 2, attack="location")["risk"].tolist()
    [1.0, 0.5]
    """
    if knowledge_length < 1:
        raise ValueError("knowledge_length must be greater than zero")
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError("tolerance must be in the interval [0.0, 1.0]")
    _check_h3_resolution(h3_resolution)
    df = _from_native(unwrap_native(traj))
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        require_datetime=require_datetime,
        source=traj,
    )
    if require_datetime or time_precision is not None or attack == "sequence":
        df = _drop_null_datetimes(df, datetime_col)
    source = df
    df = _plain_ids(df, uid_col)
    location_ids = None if locations is None else _location_cells(df, locations, location_id_col, force_instances)
    time_keys = _time_keys(df, datetime_col, time_precision) if time_precision is not None else None
    timestamps = _timestamp_arrow(df, datetime_col) if attack == "sequence" else None
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df),
        _uid_arrow(df, uid_col),
        timestamps,
        coordinates=(_as_arrow(df.get_column(lat_col)), _as_arrow(df.get_column(lng_col))),
    )
    result = privacy_assess_risk(
        _as_arrow(df.get_column(lat_col)),
        _as_arrow(df.get_column(lng_col)),
        ends,
        _target_indices(df, uid_col, uid_values, targets, source),
        attack,
        knowledge_length,
        time_keys=time_keys,
        indices=indices,
        tolerance=tolerance,
        force_instances=force_instances,
        h3_resolution=h3_resolution,
        location_ids=location_ids,
    )
    if force_instances:
        table = _instance_table(
            df, result, uid_values, uid_col, lat_col, lng_col, datetime_col if require_datetime else None
        )
    else:
        table = _risk_table(df, result, uid_values, uid_col)
    return _restore_ids(table, source, uid_col)
