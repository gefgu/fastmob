"""The home-work attack: the attacker knows where a person lives and where they work.

Home and work follow the rules of `home_location` and `work_location`, over places (H3 cells, or the location ids of
a catalogue) instead of raw coordinates, so this attack does not run in the kernel of the others.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob._core import h3_to_latlng_arrow, latlng_to_h3_numpy
from fastmob.constants import NULL_I64
from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _as_local_time,
    _detect_trajectory_columns,
    _factorize_arrow_values,
    _plain_ids,
    _require_column,
    _restore_ids,
    _timestamp_arrow,
    _warn_user,
)
from fastmob.utils._user_ranges import _uid_arrow

from ._engine import _check_h3_resolution, _location_cells, _target_indices, _uids

if TYPE_CHECKING:
    from collections.abc import Hashable

    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame
    from fastmob.core.locations_dataframe import Locations

# The default windows of `home_location` and `work_location`.
_NIGHT = (22, 7)
_WORK_HOURS = (8, 18)

# The H3 index of a row without a place, as the kernels mark it.
_NO_CELL = 2**64 - 1

_MS_PER_HOUR = 3_600_000


def _dense_codes(values: np.ndarray, *, sort: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Number the distinct values, by hashing: return each row's ``int64`` code and the value of each code.

    >>> codes, distinct = _dense_codes(np.array([7, 5, 7]))
    >>> codes.tolist(), distinct.tolist()
    ([0, 1, 0], [7, 5])
    >>> _dense_codes(np.array([7, 5, 7]), sort=True)[1].tolist()
    [5, 7]
    """
    codes, distinct = _factorize_arrow_values(pa.array(values), sort=sort)
    return codes.to_numpy(zero_copy_only=False).astype(np.int64), distinct.to_numpy(zero_copy_only=False)


def _largest_per_user(pair_users: np.ndarray, counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Return the position of each user's largest count, the first one among equals.

    One pass over the pairs, instead of sorting them for every tally.

    Parameters
    ----------
    pair_users : numpy.ndarray
        User code of each (user, place) pair, ascending.
    counts : numpy.ndarray
        Count of each pair.
    starts : numpy.ndarray
        First pair of each user.

    Returns
    -------
    numpy.ndarray
        One position per user.

    Examples
    --------
    >>> import numpy as np
    >>> _largest_per_user(np.array([0, 0, 0, 1]), np.array([1, 3, 3, 0]), np.array([0, 3])).tolist()
    [1, 3]
    """
    largest = np.flatnonzero(counts == np.maximum.reduceat(counts, starts)[pair_users])
    return largest[np.searchsorted(largest, starts)]


def _home_work_pairs(users: np.ndarray, places: np.ndarray, local_ms: np.ndarray | None, n_users: int) -> np.ndarray:
    """Return the pair of places the attacker knows of each user.

    1. Take the two most visited places; a user with one place has it twice.
    2. With datetimes, replace them by the home and work that `home_location` and `work_location` would detect, for
       the users who have records in both windows: the most visited place at night, and on weekdays in working hours.

    Counting each (user, place) once and reusing it for the three tallies is several times faster than calling the
    two detections on a frame of places.

    Parameters
    ----------
    users : numpy.ndarray
        ``int64`` user code of each visit, every code below ``n_users`` present.
    places : numpy.ndarray
        ``int64`` place code of each visit; ties go to the smallest.
    local_ms : numpy.ndarray or None
        Local clock time of each visit in milliseconds, ``NULL_I64`` where there is none.
    n_users : int
        Number of users.

    Returns
    -------
    numpy.ndarray
        ``(n_users, 2)`` place codes.

    Examples
    --------
    >>> import numpy as np
    >>> hour = 3_600_000
    >>> users, places = np.array([0, 0, 0]), np.array([1, 1, 2])
    >>> _home_work_pairs(users, places, np.array([23 * hour, 12 * hour, 10 * hour]), 1).tolist()
    [[1, 1]]
    >>> _home_work_pairs(users, places, None, 1).tolist()
    [[1, 2]]
    """
    # One integer per (user, place), numbered in ascending order: sorted by user, then place.
    n_places = int(places.max()) + 1
    codes, keys = _dense_codes(users * n_places + places, sort=True)
    pair_users, pair_places = np.divmod(keys, n_places)
    starts = np.searchsorted(pair_users, np.arange(n_users))

    counts = np.bincount(codes)
    first = _largest_per_user(pair_users, counts, starts)
    counts[first] = 0
    second = _largest_per_user(pair_users, counts, starts)
    second = np.where(counts[second] > 0, second, first)
    pairs = np.stack([pair_places[first], pair_places[second]], axis=1)
    if local_ms is None:
        return pairs

    timed = local_ms != NULL_I64
    hours = local_ms // _MS_PER_HOUR % 24
    weekday = (local_ms // (24 * _MS_PER_HOUR) + 3) % 7  # Monday is 0: 1970-01-01 was a Thursday
    night = timed & ((hours >= _NIGHT[0]) | (hours < _NIGHT[1]))
    working = timed & (weekday < 5) & (hours >= _WORK_HOURS[0]) & (hours < _WORK_HOURS[1])
    detections = []
    for window in (night, working):
        counts = np.bincount(codes[window], minlength=len(keys))
        top = _largest_per_user(pair_users, counts, starts)
        detections.append(np.where(counts[top] > 0, pair_places[top], -1))
    home, work = detections
    detected = (home >= 0) & (work >= 0)
    pairs[detected] = np.stack([home, work], axis=1)[detected]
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
    3. Takes each user's pair of places (`_home_work_pairs`): home and work, or the two most visited ones.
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
    local_ms = None
    if datetime_col is not None:
        local = _as_local_time(df, datetime_col)
        local_ms = np.asarray(_timestamp_arrow(local, datetime_col, as_ms=True), dtype=np.int64)
        timed = local_ms != NULL_I64
        user_is_timed = np.zeros(users.max(initial=-1) + 1, dtype=bool)
        user_is_timed[users[timed]] = True
        stray = keep & ~timed & user_is_timed[users]
        if stray.any():
            _warn_user(f"Dropped {stray.sum()} row(s) with a null datetime.")
        keep &= ~stray

    # Users are numbered again among those with a place; places by the latitude, then longitude, of their centre,
    # which is the order both detections and the fallback use to break ties.
    has_place = np.bincount(users[keep]) > 0
    present = np.flatnonzero(has_place)
    users_kept = (np.cumsum(has_place) - 1)[users[keep]]
    places, unique_cells = _dense_codes(cells[keep])
    centre_lats, centre_lngs = (
        _as_arrow(values).to_numpy(zero_copy_only=False)
        for values in h3_to_latlng_arrow(pa.array(unique_cells, type=pa.uint64()))
    )
    order = np.lexsort((centre_lngs, centre_lats))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    places = rank[places]

    pairs, risks = np.zeros((0, 2), np.int64), np.zeros(0)
    if len(present):
        known_ms = None if local_ms is None else local_ms[keep]
        pairs = _home_work_pairs(users_kept, places, known_ms, len(present))
        same, _ = _dense_codes(pairs[:, 0] * (int(places.max()) + 1) + pairs[:, 1])
        risks = 1.0 / np.bincount(same)[same]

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
