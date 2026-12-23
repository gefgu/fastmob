"""Result assembly and visit-sequence preparation shared by several individual measures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _factorize_arrow_values,
    _from_native,
    _restore_ids,
    _timestamp_arrow,
    _to_native,
)
from fastmob.utils._user_ranges import _build_presorted_user_ends, _run_in_place_or_indexed, _uid_arrow

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastmob.utils._common import ColumnLike


def _to_user_frame(
    df: nw.DataFrame,
    uid_col: str | None,
    uid_values: pa.Array | pa.ChunkedArray | None,
    columns: dict[str, Any],
) -> IntoDataFrame:
    """Build a measure's result in ``df``'s backend, with the uid column first when there is one.

    1. With a uid column, puts ``uid_values`` in front of ``columns`` under the name ``uid_col``.
    2. Converts the columns with `_to_native`, so NaN stays a value.

    Parameters
    ----------
    df : narwhals.DataFrame
        The measure's input, whose backend the result uses.
    uid_col : str or None
        Name of the uid column, or None for a single user.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        One uid per result row. Ignored when ``uid_col`` is None.
    columns : dict
        Result columns by name, each an Arrow or NumPy array as returned by a kernel.

    Returns
    -------
    dataframe
        The native dataframe.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd, pyarrow as pa
    >>> df = nw.from_native(pd.DataFrame({"uid": [1]}), eager_only=True)
    >>> list(_to_user_frame(df, "uid", pa.array([1]), {"n": pa.array([3])}).columns)
    ['uid', 'n']
    """
    if uid_col is not None:
        columns = {uid_col: uid_values, **columns}
    return _to_native(columns, df)


def _per_user_distance(
    traj: IntoDataFrame | BaseDataFrame,
    name: str,
    try_presorted: Callable[..., ColumnLike | None],
    indexed: Callable[..., ColumnLike],
    *,
    datetime_col: str | None,
    lat_col: str | None,
    lng_col: str | None,
    uid_col: str | None,
) -> IntoDataFrame:
    """Run a kernel that reduces each user's time-ordered jumps to one distance.

    1. Resolves the column names and casts the coordinates to ``Float64``.
    2. Groups the rows by user in time order. Rows already stored that way, with finite coordinates, are read in
       place (``try_presorted``, which looks at the time order and the coordinates as it goes); otherwise they are read
       through an index (``indexed``).

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    name : str
        Name of the result column.
    try_presorted : callable
        Kernel taking ``(lats, lngs, timestamps, ends)``; None when the rows do not qualify.
    indexed : callable
        Kernel taking ``(lats, lngs, indices, ends)``.
    datetime_col : str or None
        Datetime column; auto-detected when None.
    lat_col : str or None
        Latitude column; auto-detected when None.
    lng_col : str or None
        Longitude column; auto-detected when None.
    uid_col : str or None
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        ``[uid_col, name]`` (without the uid column for a single user), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob._core import total_distance_try_presorted, total_distance_indexed
    >>> traj = pd.DataFrame({"datetime": pd.to_datetime(["2020-01-01", "2020-01-02"]), "lat": [0, 0], "lng": [0, 1]})
    >>> result = _per_user_distance(
    ...     traj, "km", total_distance_try_presorted, total_distance_indexed,
    ...     datetime_col=None, lat_col=None, lng_col=None, uid_col=None,
    ... )
    >>> result["km"].round().tolist()
    [111.0]
    """
    df = _from_native(unwrap_native(traj))
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _drop_null_datetimes(df, datetime_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    timestamps = _timestamp_arrow(df, datetime_col)
    uid_values, distances = _run_in_place_or_indexed(
        len(df),
        _uid_arrow(df, uid_col),
        timestamps,
        lambda ends: try_presorted(lats, lngs, timestamps, ends),
        lambda indices, ends: indexed(lats, lngs, indices, ends),
    )

    return _to_user_frame(df, uid_col, uid_values, {name: _as_arrow(distances)})


def _location_sequences(
    df: nw.DataFrame,
    user_id_col: str | None,
    location_id_col: str | None,
) -> tuple[pa.Array, pa.Array | pa.ChunkedArray | None, pa.Array]:
    """Encode the visited places and find where each user's visits end, for the sequence kernels.

    1. Factorizes ``location_id_col`` into integer codes (an empty array without a location column).
    2. Takes each run of equal user ids as one user, so ``df`` must already be grouped by user.

    Parameters
    ----------
    df : narwhals.DataFrame
        Visits, grouped by user and in the order the sequence should be read.
    user_id_col : str or None
        User-ID column, or None for a single user.
    location_id_col : str or None
        Location-ID column.

    Returns
    -------
    location_codes : pyarrow.Array
        One code per visit.
    user_ids : pyarrow.Array, pyarrow.ChunkedArray or None
        One id per user, or None for a single user.
    ends : pyarrow.Array
        Exclusive end of each user's visits.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"user_id": [1, 1, 2], "location_id": ["a", "b", "a"]}), eager_only=True)
    >>> codes, user_ids, ends = _location_sequences(df, "user_id", "location_id")
    >>> codes.to_pylist(), user_ids.to_pylist(), ends.to_pylist()
    ([0, 1, 0], [1, 2], [2, 3])
    """
    location_codes = (
        _factorize_arrow_values(_as_arrow(df.get_column(location_id_col)), sort=False, labels=False)[0]
        if location_id_col
        else pa.array([], type=pa.uint64())
    )
    user_ids, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, user_id_col))
    return location_codes, user_ids, ends


def _visit_user_frame(
    df: nw.DataFrame,
    user_id_col: str | None,
    user_ids: pa.Array | pa.ChunkedArray | None,
    columns: dict[str, np.ndarray],
) -> IntoDataFrame:
    """Build a visit measure's result from per-user NumPy arrays, with the user id first when there is one.

    Arrays rather than lists, so that the columns of an empty result keep their type: pandas makes an empty list
    ``object``.
    """
    if user_id_col:
        return _restore_ids(_to_native({user_id_col: user_ids, **columns}, df), df, user_id_col)
    return nw.from_dict(columns, backend=df.implementation).to_native()
