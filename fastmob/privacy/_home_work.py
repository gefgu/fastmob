"""The home-work attack: the attacker knows where a person lives and where they work.

Home and work are what `home_location` and `work_location` detect, over places (H3 cells, or the location ids of a
catalogue) instead of raw coordinates, so this attack does not run in the kernel of the others.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob._core import h3_to_latlng_arrow, latlng_to_h3_numpy
from fastmob.core.base import unwrap_native
from fastmob.measures.individual.home_location import home_location
from fastmob.measures.individual.work_location import work_location
from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _detect_trajectory_columns,
    _factorize_arrow_values,
    _hour_of_day,
    _parsed_datetimes,
    _plain_ids,
    _require_column,
    _restore_ids,
    _warn_user,
)
from fastmob.utils._user_ranges import _uid_arrow

from ._engine import _check_h3_resolution, _location_cells, _target_indices, _uids

if TYPE_CHECKING:
    from collections.abc import Hashable

    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame
    from fastmob.core.locations_dataframe import Locations

# The windows of `home_location` and `work_location`, passed to them so both sides of the fallback rule agree.
_NIGHT = (22, 7)
_WORK_HOURS = (8, 18)

# The H3 index of a row without a place, as the kernels mark it.
_NO_CELL = 2**64 - 1

# Columns of the frame handed to the detection functions.
_USER, _PLACE, _ZERO = "__user__", "__place__", "__zero__"


def _most_visited_pairs(users: np.ndarray, places: np.ndarray, n_users: int) -> np.ndarray:
    """Return each user's two most visited places; a user with one place has it twice.

    Places with equal counts are taken in the order of their codes.

    Parameters
    ----------
    users : numpy.ndarray
        ``int64`` user code of each visit, every code below ``n_users`` present.
    places : numpy.ndarray
        ``int64`` place code of each visit.
    n_users : int
        Number of users.

    Returns
    -------
    numpy.ndarray
        ``(n_users, 2)`` place codes: the most visited, then the second.

    Examples
    --------
    >>> import numpy as np
    >>> _most_visited_pairs(np.array([0, 0, 0, 1]), np.array([5, 7, 7, 5]), 2).tolist()
    [[7, 5], [5, 5]]
    """
    visited, counts = np.unique(np.stack([users, places], axis=1), axis=0, return_counts=True)
    order = np.lexsort((visited[:, 1], -counts, visited[:, 0]))
    visited = visited[order]
    first = np.searchsorted(visited[:, 0], np.arange(n_users))
    second = first + 1
    second = np.where(
        (second < len(visited)) & (visited[np.minimum(second, len(visited) - 1), 0] == visited[first, 0]), second, first
    )
    return np.stack([visited[first, 1], visited[second, 1]], axis=1)


def _detected_pairs(df: nw.DataFrame, datetime_col: str, pairs: np.ndarray) -> np.ndarray:
    """Replace the pair of every user with night and working-hours records by their detected home and work.

    Parameters
    ----------
    df : narwhals.DataFrame
        Visits with a datetime, holding the user code, place code and a column of zeros.
    datetime_col : str
        Datetime column.
    pairs : numpy.ndarray
        ``(n_users, 2)`` fallback pairs, indexed by user code.

    Returns
    -------
    numpy.ndarray
        ``pairs``, updated.

    Examples
    --------
    >>> pairs = _detected_pairs(visits, "datetime", pairs)  # doctest: +SKIP
    """
    hours = _hour_of_day(df, datetime_col).to_numpy()
    users = df.get_column(_USER).to_numpy()
    start_night, end_night = _NIGHT
    nocturnal = users[(hours >= start_night) | (hours < end_night)]

    visits = df.to_native()
    columns = {"datetime_col": datetime_col, "lat_col": _PLACE, "lng_col": _ZERO, "uid_col": _USER}
    home = nw.from_native(
        home_location(visits, start_night=start_night, end_night=end_night, **columns), eager_only=True
    )
    work = nw.from_native(
        work_location(visits, start_work=_WORK_HOURS[0], end_work=_WORK_HOURS[1], **columns), eager_only=True
    )

    homes, works = (np.full(len(pairs), -1, dtype=np.int64) for _ in range(2))
    for found, table in ((homes, home), (works, work)):
        # A table without rows has no dtype to speak of, hence the casts.
        rows = table.get_column(_USER).to_numpy().astype(np.int64)
        found[rows] = table.get_column(_PLACE).to_numpy().astype(np.int64)
    homes[np.setdiff1d(np.arange(len(pairs)), nocturnal)] = -1  # `home_location` falls back by itself

    detected = (homes >= 0) & (works >= 0)
    pairs[detected] = np.stack([homes, works], axis=1)[detected]
    return pairs


def home_work_table(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    targets: list[Hashable] | IntoDataFrame | None,
    force_instances: bool,
    datetime_col: str | None,
    lat_col: str | None,
    lng_col: str | None,
    uid_col: str | None,
    h3_resolution: int,
    locations: Locations | None,
    location_id_col: str,
) -> IntoDataFrame:
    """Run the home-work attack and return its result table.

    1. Resolves the columns and turns each row into a place: its H3 cell, or its location id in ``locations``.
       Rows without coordinates (or without a location id) are left out.
    2. With a datetime column, drops with a warning the null-datetime rows of users who have other datetimes.
    3. Takes each user's two most visited places, then replaces them by the detected (home, work) pair for the
       users who have both night and working-hours records.
    4. Counts, over all users, those with the same ordered pair.

    Parameters
    ----------
    traj, targets, force_instances, datetime_col, lat_col, lng_col, uid_col, h3_resolution, locations, location_id_col
        See `fastmob.privacy.home_work_risk`.

    Returns
    -------
    DataFrame
        See `fastmob.privacy.home_work_risk`.

    Raises
    ------
    ValueError
        For an out-of-range resolution, or a column, location id or catalogue that cannot be used.

    Examples
    --------
    >>> table = home_work_table(traj, targets=None, ...)  # doctest: +SKIP
    """
    _check_h3_resolution(h3_resolution)
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    named_datetime_col = datetime_col
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        require_datetime=False,
        source=traj,
    )
    if named_datetime_col is not None:
        _require_column(df.columns, named_datetime_col)
    source = df
    df = _plain_ids(df, uid_col)

    lats, lngs = (df.get_column(column).to_numpy().astype(np.float64) for column in (lat_col, lng_col))
    if locations is None:
        cells = _as_arrow(latlng_to_h3_numpy(lats, lngs, h3_resolution))
    else:
        cells = _location_cells(df, locations, location_id_col, force_instances)
    cells = cells.to_numpy(zero_copy_only=False).astype(np.uint64)

    if uid_col is None:
        users, labels = np.zeros(len(df), dtype=np.int64), None
    else:
        codes, labels = _factorize_arrow_values(_uid_arrow(df, uid_col), sort=False)
        users = codes.to_numpy(zero_copy_only=False).astype(np.int64)

    keep = (cells != _NO_CELL) & np.isfinite(lats) & np.isfinite(lngs)
    timed = np.zeros(len(df), dtype=bool)
    if datetime_col is not None:
        df = _parsed_datetimes(df, datetime_col)
        timed = ~df.get_column(datetime_col).is_null().to_numpy()
        user_is_timed = np.zeros(users.max(initial=-1) + 1, dtype=bool)
        user_is_timed[users[timed]] = True
        stray = keep & ~timed & user_is_timed[users]
        if stray.any():
            _warn_user(f"Dropped {stray.sum()} row(s) with a null datetime.")
        keep &= ~stray

    # Users are numbered again among those with a place; places by the latitude, then longitude, of their centre,
    # which is the order both detections and the fallback use to break ties.
    present, users_kept = np.unique(users[keep], return_inverse=True)
    unique_cells, places = np.unique(cells[keep], return_inverse=True)
    centre_lats, centre_lngs = (
        _as_arrow(values).to_numpy(zero_copy_only=False)
        for values in h3_to_latlng_arrow(pa.array(unique_cells, type=pa.uint64()))
    )
    order = np.lexsort((centre_lngs, centre_lats))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    places = rank[places]

    pairs = _most_visited_pairs(users_kept, places, len(present)) if len(present) else np.zeros((0, 2), np.int64)
    detect = timed[keep]
    if detect.any():
        visits = df.filter(_arrow_series(df, "__keep__", pa.array(keep & timed))).select(datetime_col)
        visits = visits.with_columns(
            _arrow_series(visits, _USER, pa.array(users_kept[detect])),
            _arrow_series(visits, _PLACE, pa.array(places[detect], type=pa.float64())),
            _arrow_series(visits, _ZERO, pa.array(np.zeros(detect.sum()))),
        )
        pairs = _detected_pairs(visits, datetime_col, pairs)

    _, same, sharing = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    risks = 1.0 / sharing[same.reshape(-1)] if len(pairs) else np.zeros(0)

    # Positions in ``labels`` of the assessed users that have a place.
    targeted = _target_indices(df, uid_col, labels, targets).to_numpy(zero_copy_only=False).astype(np.int64)
    targeted = targeted[np.isin(targeted, present)]
    ranks_of_targets = np.searchsorted(present, targeted)
    output_uid = uid_col or "uid"

    if force_instances:
        centres = np.stack([centre_lats[order], centre_lngs[order]], axis=1)
        known = centres[pairs[ranks_of_targets]].reshape(-1, 2)
        columns = {
            lat_col: known[:, 0],
            lng_col: known[:, 1],
            output_uid: _uids(labels, np.repeat(targeted, 2)),
            "instance": np.ones(len(known), dtype=np.int64),
            "instance_elem": np.tile([1, 2], len(targeted)),
            "prob": np.repeat(risks[ranks_of_targets], 2),
        }
        sort_by = [output_uid, "instance", "instance_elem"]
    else:
        columns = {output_uid: _uids(labels, targeted), "risk": risks[ranks_of_targets]}
        sort_by = [output_uid]
    table = nw.from_dict(columns, backend=df.implementation).sort(sort_by).to_native()
    return _restore_ids(table, source, uid_col)
