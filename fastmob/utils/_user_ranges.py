"""Per-user row ranges: how every kernel is told which rows belong to which user.

A kernel receives ``ends`` (the exclusive end offset of each user's range) and, when rows have to be visited in
another order than they are stored, ``indices`` (row numbers, grouped by user). Pick the builder by what you know
about the rows:

* `_build_user_ranges_auto` -- nothing is known. It checks the rows and returns ``indices=None`` when they can be
  read in place. This is the one measures use.
* `_build_indexed_user_ranges` -- you need ``indices`` whatever the row order.
* `_build_presorted_user_ends` -- rows are already grouped by user (for example, you have just sorted them).

All of them take the uid column's values, or None when the whole frame is one user; `_uid_arrow` gets those from
a dataframe.
"""

from __future__ import annotations

from typing import Any

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from ._common import _as_arrow, _factorize_arrow_values
from ._profiling import StageTimer


def _uid_arrow(df: nw.DataFrame, uid_col: str | None) -> pa.Array | pa.ChunkedArray | None:
    """Return the uid column as Arrow, or None when ``uid_col`` is None (a single user).

    Steps:

    1. Return None without touching the dataframe when there is no uid column.
    2. Otherwise convert the column with `_as_arrow`.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column.
    uid_col : str or None
        Name of the uid column.

    Returns
    -------
    pyarrow.Array, pyarrow.ChunkedArray or None
        The uid of each row.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"uid": [1, 1, 2]}), eager_only=True)
    >>> _uid_arrow(df, "uid").to_pylist()
    [1, 1, 2]
    >>> _uid_arrow(df, None) is None
    True
    """
    return None if uid_col is None else _as_arrow(df.get_column(uid_col))


def _build_indexed_user_ranges(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    timestamps: Any | None = None,
) -> tuple[pa.Array | pa.ChunkedArray | None, pa.Array, pa.Array]:
    """Group row numbers by user, optionally ordered by time within each user.

    1. With no uid column, every row belongs to one range.
    2. Otherwise factorize the uids; users keep their order of first appearance.
    3. List each user's row numbers together, ordered by ``timestamps`` when given (ties keep row order).

    Parameters
    ----------
    n_rows : int
        Number of rows.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        Uid of each row, or None for a single user.
    timestamps : array-like, optional
        Arrow timestamps of each row. Without them rows keep their stored order within a user.

    Returns
    -------
    labels : pyarrow.Array, pyarrow.ChunkedArray or None
        One uid per range, or None for a single user.
    indices : pyarrow.Array
        Row numbers, grouped by range.
    ends : pyarrow.Array
        Exclusive end of each range within ``indices``.

    Examples
    --------
    >>> import pyarrow as pa
    >>> labels, indices, ends = _build_indexed_user_ranges(3, pa.array(["b", "a", "b"]))
    >>> labels.to_pylist(), indices.to_pylist(), ends.to_pylist()
    (['b', 'a'], [0, 2, 1], [2, 3])
    """
    from fastmob._core import indexed_user_indices, single_user_indices, time_ordered_user_indices

    timer = StageTimer("FASTMOB_PROFILE_JUMP_LENGTHS", "[jump_lengths] user ranges")

    if uid_values is None:
        if timestamps is None:
            raw_indices, raw_ends = single_user_indices(n_rows)
        else:
            raw_indices, raw_ends = time_ordered_user_indices(None, timestamps)
        return None, pa.array(_as_arrow(raw_indices)), pa.array(_as_arrow(raw_ends))

    codes, representatives = _factorize_arrow_values(uid_values, sort=False)
    timer.checkpoint("user_id_factorization")
    if timestamps is None:
        raw_indices, raw_ends = indexed_user_indices(codes, len(representatives))
    else:
        raw_indices, raw_ends = time_ordered_user_indices(codes, timestamps, len(representatives))
    timer.checkpoint("ordering_and_ranges")
    labels = pc.take(uid_values, representatives)
    del codes
    timer.checkpoint("label_extraction")
    indices = pa.array(_as_arrow(raw_indices))
    ends = pa.array(_as_arrow(raw_ends))
    del raw_indices, raw_ends, representatives
    timer.emit()
    return labels, indices, ends


def _build_user_ranges_auto(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    timestamps: Any | None = None,
    *,
    coordinates: tuple[Any, Any] | None = None,
) -> tuple[pa.Array | pa.ChunkedArray | None, pa.Array | None, pa.Array]:
    """Build user ranges, reading the rows in place when the data allows it.

    1. With a uid column, find where each run of equal uids ends and check that no uid has two runs.
    2. If ``timestamps`` is given, check that time never goes backwards within a range.
    3. If ``coordinates`` is given, check that every latitude and longitude is finite.
    4. When all checks pass, return ``indices=None``: use the contiguous (``*_presorted``) kernel with ``ends``.
    5. Otherwise return the `_build_indexed_user_ranges` result for the ``*_indexed`` kernel.

    The checks run cheapest and most likely to fail first: row order is what varies between frames, so a frame that
    was never going to qualify does not pay for a scan of both coordinate columns.

    Parameters
    ----------
    n_rows : int
        Number of rows.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        Uid of each row, or None for a single user.
    timestamps : array-like, optional
        Arrow timestamps of each row. Pass them when the measure depends on row order (jump lengths); leave them out
        when it does not (radius of gyration).
    coordinates : tuple of array-like, optional
        ``(latitudes, longitudes)`` the kernel will read. The contiguous kernels sum coordinates without testing each
        row, while the indexed ones skip invalid rows, so a null or NaN coordinate forces the indexed result. Leave
        it out when the kernel reads no coordinates.

    Returns
    -------
    labels : pyarrow.Array, pyarrow.ChunkedArray or None
        One uid per range, or None for a single user.
    indices : pyarrow.Array or None
        None when the rows can be read in place, else row numbers grouped by range.
    ends : pyarrow.Array
        Exclusive end of each range (within ``indices``, or within the rows when ``indices`` is None).

    Examples
    --------
    >>> import pyarrow as pa
    >>> labels, indices, ends = _build_user_ranges_auto(3, pa.array(["a", "a", "b"]))
    >>> labels.to_pylist(), indices, ends.to_pylist()
    (['a', 'b'], None, [2, 3])
    >>> labels, indices, ends = _build_user_ranges_auto(3, pa.array(["b", "a", "b"]))
    >>> labels.to_pylist(), indices.to_pylist(), ends.to_pylist()
    (['b', 'a'], [0, 2, 1], [2, 3])
    """
    from fastmob._core import (
        coordinates_all_finite,
        validate_timestamps_sorted,
        validate_timestamps_within_ends,
    )

    def _coordinates_usable() -> bool:
        return coordinates is None or coordinates_all_finite(*coordinates)

    if uid_values is None:
        ordered = timestamps is None or validate_timestamps_sorted(timestamps)
        if ordered and _coordinates_usable():
            return None, None, pa.array([] if n_rows == 0 else [n_rows], type=pa.uint64())
        return _build_indexed_user_ranges(n_rows, None, timestamps)

    labels, ends, grouped = _presorted_user_ends_and_grouped(n_rows, uid_values, check_grouped=True)
    if grouped is None:
        grouped = len(pc.unique(labels)) == len(labels)
    if grouped and (timestamps is None or validate_timestamps_within_ends(timestamps, ends)) and _coordinates_usable():
        return labels, None, ends

    return _build_indexed_user_ranges(n_rows, uid_values, timestamps)


def _build_presorted_user_ends(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
) -> tuple[Any | None, Any]:
    """Build contiguous user group end indices for data already grouped by user."""
    labels, ends, _ = _presorted_user_ends_and_grouped(n_rows, uid_values)
    return labels, ends


def _presorted_user_ends_and_grouped(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    *,
    check_grouped: bool = False,
) -> tuple[Any | None, Any, bool | None]:
    """`_build_presorted_user_ends` plus, on request, whether the uids are grouped.

    With `check_grouped`, the same Rust scan that finds the run boundaries also
    checks that no uid leads two runs, which saves a separate uniqueness pass.
    The third element is ``None`` when that verdict was not produced -- it was
    not requested, or the scan declined the column (strings, dictionaries,
    nulls) -- and a caller that needs it must check uniqueness itself.
    A failed primitive check returns neither labels nor ends.
    """
    from fastmob._core import value_run_boundaries, value_run_boundaries_checked

    if uid_values is None:
        return None, pa.array([] if n_rows == 0 else [n_rows], type=pa.uint64()), None
    if n_rows == 0:
        return uid_values.slice(0, 0), pa.array([], type=pa.uint64()), None

    # Comparing adjacent elements of a flat primitive buffer in Rust measured
    # ~15x cheaper than `run_end_encode` at 4M rows.  It declines anything whose
    # runs are not simply "adjacent values compare equal" -- strings,
    # dictionaries, a column with nulls -- which then takes the Arrow route.
    if check_grouped:
        scanned = value_run_boundaries_checked(uid_values)
    else:
        boundaries = value_run_boundaries(uid_values)
        scanned = None if boundaries is None else (*boundaries, None)
    if scanned is not None:
        starts, ends, grouped = scanned
        if grouped is False:
            return None, None, False
        return pc.take(uid_values, pa.array(starts)), pa.array(ends), grouped

    encoded = pc.run_end_encode(uid_values)
    return encoded.values, pc.cast(encoded.run_ends, pa.uint64()), None


def _build_presorted_indices_and_ends(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
) -> tuple[Any | None, Any, Any]:
    """`_build_presorted_user_ends` plus identity indices, for kernels that only take indexed input."""
    from fastmob._core import single_user_indices

    labels, ends = _build_presorted_user_ends(n_rows, uid_values)
    identity_indices, _ = single_user_indices(n_rows)
    return labels, pa.array(_as_arrow(identity_indices)), ends
