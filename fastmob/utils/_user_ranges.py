"""Per-user row ranges: how every kernel is told which rows belong to which user.

A kernel receives ``ends`` (the exclusive end offset of each user's range) and, when rows have to be visited in
another order than they are stored, ``indices`` (row numbers, grouped by user). Pick the builder by what you know
about the rows:

* `_build_user_ranges_auto` -- nothing is known. It checks the rows and returns ``indices=None`` when they can be
  read in place. This is the one measures use.
* `_build_indexed_user_ranges` -- you need ``indices`` whatever the row order.
* `_build_presorted_user_ends` -- you only want ``ends``: either you have already grouped the rows (for example by
  sorting them), or you ask it to check and handle the None it returns for rows that do not qualify.

`_run_in_place_or_indexed` is for the kernels that check the rows themselves while computing.

All of them take the uid column's values, or None when the whole frame is one user; `_uid_arrow` gets those from
a dataframe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from ._common import _as_arrow, _factorize_arrow_values, _grouping_array, _is_nested, _timestamp_arrow

if TYPE_CHECKING:
    from collections.abc import Callable

_T = TypeVar("_T")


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


def _already_sorted(df: nw.DataFrame, uid_col: str | None, datetime_col: str) -> bool:
    """Tell whether sorting by ``[uid_col, datetime_col]``, ties kept in input order, would move no row.

    Without a uid column the sort is by ``datetime_col`` alone.

    A sort by two columns keeps tied rows of already sorted input where they are on pandas, Polars and PyArrow, so a
    caller can skip it. False whenever that is not certain: another backend, a datetime column that is not parsed, a
    uid type other than integers or strings, a null uid, or a column that does not exist.

    1. Checks that each user's rows are contiguous and in time order.
    2. Checks that the users come in ascending order, as the sort would put them.

    Parameters
    ----------
    df : narwhals.DataFrame
        Rows without null datetimes.
    uid_col : str or None
        User-ID column.
    datetime_col : str
        Datetime column.

    Returns
    -------
    bool
        True when the rows can be read as they are.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> rows = {"uid": [1, 1, 2], "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"])}
    >>> _already_sorted(nw.from_native(pd.DataFrame(rows), eager_only=True), "uid", "datetime")
    True
    >>> _already_sorted(nw.from_native(pd.DataFrame(rows)[::-1], eager_only=True), "uid", "datetime")
    False
    """
    backends = (nw.Implementation.POLARS, nw.Implementation.PANDAS, nw.Implementation.PYARROW)
    if df.implementation not in backends or datetime_col not in df.columns:
        return False
    if not isinstance(df.schema[datetime_col], nw.Datetime):
        return False
    uids = None
    if uid_col is not None:
        if uid_col not in df.columns:
            return False
        uids = df.get_column(uid_col)
        if not (uids.dtype.is_integer() or uids.dtype == nw.String) or uids.null_count():
            return False
        uids = _as_arrow(uids)
    grouped = _build_presorted_user_ends(len(df), uids, _timestamp_arrow(df, datetime_col), check_grouped=True)
    if grouped is None:
        return False
    labels = grouped[0]
    if labels is None or len(labels) < 2:
        return True
    return pc.all(pc.greater(labels.slice(1), labels.slice(0, len(labels) - 1))).as_py()


def _indices_or_identity(indices: pa.Array | None, n_rows: int) -> pa.Array:
    """Return ``indices``, or ``0..n_rows - 1`` when the rows are read in place, for kernels that only take indices.

    >>> _indices_or_identity(None, 3).to_pylist()
    [0, 1, 2]
    """
    from fastmob._core import single_user_indices

    return _as_arrow(single_user_indices(n_rows)[0]) if indices is None else indices


def _build_indexed_user_ranges(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    timestamps: pa.Array | pa.ChunkedArray | None = None,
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
    timestamps : pyarrow.Array or pyarrow.ChunkedArray, optional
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

    if uid_values is None:
        if timestamps is None:
            raw_indices, raw_ends = single_user_indices(n_rows)
        else:
            raw_indices, raw_ends = time_ordered_user_indices(None, timestamps)
        return None, pa.array(_as_arrow(raw_indices)), pa.array(_as_arrow(raw_ends))

    codes, labels = _factorize_arrow_values(uid_values, sort=False)
    if timestamps is None:
        raw_indices, raw_ends = indexed_user_indices(codes, len(labels))
    else:
        raw_indices, raw_ends = time_ordered_user_indices(codes, timestamps, len(labels))
    del codes
    indices = pa.array(_as_arrow(raw_indices))
    ends = pa.array(_as_arrow(raw_ends))
    del raw_indices, raw_ends
    return labels, indices, ends


def _float_keys(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Return float ids as integers that are equal where the factorizer calls the ids equal.

    Neither a run scan nor Arrow's kernels would: ``-0.0`` and ``0.0`` are one user, and so are all NaNs.

    >>> import pyarrow as pa
    >>> keys = _float_keys(pa.array([-0.0, 0.0, float("nan"), -float("nan")])).to_pylist()
    >>> keys[0] == keys[1], keys[2] == keys[3], keys[1] == keys[2]
    (True, True, False)
    """
    values = pc.add(values.cast(pa.float64()), 0.0)  # -0.0 + 0.0 is 0.0
    values = pc.if_else(pc.is_nan(values), float("nan"), values)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    return values.view(pa.int64())


def _read_by_value(values: pa.Array | pa.ChunkedArray | None) -> bool:
    """Tell whether `_build_presorted_user_ends` scans a dictionary uid column's values rather than its codes.

    It does when two codes can stand for one user: the dictionary repeats a value, or holds floats. The labels then
    have the value type, while `_build_indexed_user_ranges` keeps the column's dictionary type.

    >>> import pyarrow as pa
    >>> _read_by_value(pa.DictionaryArray.from_arrays(pa.array([0, 1]), pa.array(["a", "a"])))
    True
    >>> _read_by_value(pa.array(["a", "a"]).dictionary_encode())
    False
    """
    if values is None or not pa.types.is_dictionary(values.type):
        return False
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    dictionary = values.dictionary
    # PyArrow cannot look for repeated structs or lists in a dictionary: read those by value too.
    if pa.types.is_floating(dictionary.type) or _is_nested(dictionary.type):
        return True
    return len(pc.unique(dictionary)) != len(dictionary)


def _build_presorted_user_ends(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    timestamps: pa.Array | pa.ChunkedArray | None = None,
    *,
    coordinates: tuple[pa.Array | pa.ChunkedArray, pa.Array | pa.ChunkedArray] | None = None,
    check_grouped: bool = False,
) -> tuple[pa.Array | pa.ChunkedArray | None, pa.Array] | None:
    """Find where each user's run of rows ends, or return None when the rows cannot be read in place.

    1. With no uid column, every row belongs to one range.
    2. Otherwise find where each run of equal uids ends. With ``check_grouped``, return None if a uid has two runs.
    3. If ``timestamps`` is given, return None if time goes backwards within a range.
    4. If ``coordinates`` is given, return None if a latitude or longitude is not finite.

    The checks run cheapest and most likely to fail first: row order is what varies between frames, so a frame that
    was never going to qualify does not pay for a scan of both coordinate columns.

    Parameters
    ----------
    n_rows : int
        Number of rows.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        Uid of each row, or None for a single user.
    timestamps : pyarrow.Array or pyarrow.ChunkedArray, optional
        Arrow timestamps of each row. Pass them when the measure depends on row order.
    coordinates : tuple of pyarrow arrays, optional
        ``(latitudes, longitudes)`` the kernel will read. The contiguous kernels sum coordinates without testing each
        row, so pass them for kernels that read coordinates.
    check_grouped : bool, optional
        Whether to check that each uid has a single run. Leave it False when you have already grouped the rows (for
        example by sorting them): each run is then taken as one user.

    Returns
    -------
    tuple or None
        ``(labels, ends)``: one uid per range (None for a single user) and the exclusive end row of each range.
        None when a requested check fails; without ``timestamps``, ``coordinates`` or ``check_grouped`` it is never
        None.

    Examples
    --------
    >>> import pyarrow as pa
    >>> labels, ends = _build_presorted_user_ends(3, pa.array(["a", "a", "b"]))
    >>> labels.to_pylist(), ends.to_pylist()
    (['a', 'b'], [2, 3])
    >>> _build_presorted_user_ends(3, pa.array(["b", "a", "b"]), check_grouped=True) is None
    True
    """
    from fastmob._core import (
        coordinates_all_finite,
        validate_timestamps_sorted,
        validate_timestamps_within_ends,
        value_run_boundaries,
        value_run_boundaries_try_presorted,
    )

    if uid_values is None:
        labels, ends = None, pa.array([] if n_rows == 0 else [n_rows], type=pa.uint64())
    elif n_rows == 0:
        labels, ends = uid_values.slice(0, 0), pa.array([], type=pa.uint64())
    else:
        # Comparing adjacent elements of the column's buffers in Rust measured ~15x cheaper than `run_end_encode`
        # at 4M rows. The scan returns None for types it does not read and for nulls, which then take the Arrow
        # route. Floats are compared as the integers of `_float_keys`.
        scan = value_run_boundaries_try_presorted if check_grouped else value_run_boundaries
        # A dictionary (categorical) column is scanned by its codes, which Arrow has no run kernel for otherwise, and
        # the labels are taken from the column itself so they keep its type.
        keys = uid_values
        if pa.types.is_dictionary(uid_values.type):
            if isinstance(uid_values, pa.ChunkedArray):
                uid_values = uid_values.combine_chunks()
            if _read_by_value(uid_values):
                uid_values = uid_values.dictionary_decode()
                keys = uid_values
            else:
                keys = uid_values.indices
        if pa.types.is_floating(keys.type):
            keys = _float_keys(keys)
        # An extension column (a UUID) is compared by its storage, a struct or list column by codes; the labels are
        # taken from the column itself.
        keys = _grouping_array(keys)
        scanned = scan(keys)
        if scanned is None:
            encoded = pc.run_end_encode(keys)
            runs, ends = encoded.values, pc.cast(encoded.run_ends, pa.uint64())
            if check_grouped and len(pc.unique(runs)) != len(runs):
                return None
            if keys is uid_values:
                labels = runs
            else:
                starts = pa.concat_arrays([pa.array([0], type=pa.uint64()), ends.slice(0, len(ends) - 1)])
                labels = pc.take(uid_values, starts)
        else:
            # The `_try_presorted` scan stops at the first repeated uid and adds that verdict as a third element.
            if check_grouped and not scanned[2]:
                return None
            labels, ends = pc.take(uid_values, pa.array(scanned[0])), pa.array(scanned[1])

    if timestamps is not None:
        if uid_values is None:
            ordered = validate_timestamps_sorted(timestamps)
        else:
            ordered = validate_timestamps_within_ends(timestamps, ends)
        if not ordered:
            return None
    if coordinates is not None and not coordinates_all_finite(*coordinates):
        return None
    return labels, ends


def _build_user_ranges_auto(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    timestamps: pa.Array | pa.ChunkedArray | None = None,
    *,
    coordinates: tuple[pa.Array | pa.ChunkedArray, pa.Array | pa.ChunkedArray] | None = None,
    keep_dictionary: bool = False,
) -> tuple[pa.Array | pa.ChunkedArray | None, pa.Array | None, pa.Array]:
    """Build user ranges, reading the rows in place when the data allows it.

    1. Ask `_build_presorted_user_ends` whether the rows are grouped by user, in time order and finite.
    2. If they are, return ``indices=None``: use the contiguous (``*_presorted``) kernel with ``ends``.
    3. Otherwise return the `_build_indexed_user_ranges` result for the ``*_indexed`` kernel.

    Parameters
    ----------
    n_rows : int
        Number of rows.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        Uid of each row, or None for a single user.
    timestamps : pyarrow.Array or pyarrow.ChunkedArray, optional
        Arrow timestamps of each row. Pass them when the measure depends on row order (jump lengths); leave them out
        when it does not (radius of gyration).
    coordinates : tuple of pyarrow arrays, optional
        ``(latitudes, longitudes)`` the kernel will read. The contiguous kernels sum coordinates without testing each
        row, while the indexed ones skip invalid rows, so a null or NaN coordinate forces the indexed result. Leave
        it out when the kernel reads no coordinates.
    keep_dictionary : bool, optional
        Take the indexed route for a dictionary column whose type the in-place one would lose (see `_read_by_value`).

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
    presorted = None
    if not (keep_dictionary and _read_by_value(uid_values)):
        presorted = _build_presorted_user_ends(
            n_rows, uid_values, timestamps, coordinates=coordinates, check_grouped=True
        )
    if presorted is not None:
        labels, ends = presorted
        return labels, None, ends
    return _build_indexed_user_ranges(n_rows, uid_values, timestamps)


def _build_user_codes(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
) -> tuple[pa.Array | None, pa.Array | None, int]:
    """Number each row's user, for the ``*_grouped`` kernels, which need no row index.

    Parameters
    ----------
    n_rows : int
        Number of rows.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        Uid of each row, or None for a single user.

    Returns
    -------
    labels : pyarrow.Array or None
        One uid per code, in order of first appearance, or None for a single user.
    codes : pyarrow.Array or None
        ``uint32`` code of each row, or None for a single user.
    num_groups : int
        Number of users.

    Examples
    --------
    >>> import pyarrow as pa
    >>> labels, codes, num_groups = _build_user_codes(3, pa.array(["b", "a", "b"]))
    >>> labels.to_pylist(), codes.to_pylist(), num_groups
    (['b', 'a'], [0, 1, 0], 2)
    """
    if uid_values is None:
        return None, None, int(n_rows > 0)
    codes, labels = _factorize_arrow_values(uid_values, sort=False)
    return labels, codes, len(labels)


def _run_in_place_or_indexed(
    n_rows: int,
    uid_values: pa.Array | pa.ChunkedArray | None,
    timestamps: pa.Array | pa.ChunkedArray | None,
    in_place: Callable[[pa.Array], _T | None],
    indexed: Callable[[pa.Array, pa.Array], _T],
    *,
    keep_dictionary: bool = False,
) -> tuple[pa.Array | pa.ChunkedArray | None, _T]:
    """Run a kernel that checks the rows itself, falling back to the indexed one.

    Like `_build_user_ranges_auto` followed by the kernel, but the time order and the coordinates are checked by the
    ``*_try_presorted`` kernel as it reads them, so qualifying input is read once.

    1. If each uid has a single run, call ``in_place`` with where the runs end.
    2. If it returns None, or a uid has two runs, call ``indexed`` with the `_build_indexed_user_ranges` result.

    Parameters
    ----------
    n_rows : int
        Number of rows.
    uid_values : pyarrow.Array, pyarrow.ChunkedArray or None
        Uid of each row, or None for a single user.
    timestamps : pyarrow.Array, pyarrow.ChunkedArray or None
        Arrow timestamps that order each user's rows for ``indexed``; None when the measure ignores order.
    in_place : callable
        ``in_place(ends)``: a ``*_try_presorted`` kernel, which returns None when the rows do not qualify.
    indexed : callable
        ``indexed(indices, ends)``: the matching ``*_indexed`` kernel.
    keep_dictionary : bool, optional
        As in `_build_user_ranges_auto`.

    Returns
    -------
    labels : pyarrow.Array, pyarrow.ChunkedArray or None
        One uid per range, or None for a single user.
    result
        What the kernel that ran returned.

    Examples
    --------
    >>> import pyarrow as pa
    >>> labels, ran = _run_in_place_or_indexed(2, pa.array([1, 1]), None, lambda ends: None, lambda i, ends: "indexed")
    >>> labels.to_pylist(), ran
    ([1], 'indexed')
    """
    grouped = None
    if not (keep_dictionary and _read_by_value(uid_values)):
        grouped = _build_presorted_user_ends(n_rows, uid_values, check_grouped=True)
    if grouped is not None:
        labels, ends = grouped
        result = in_place(ends)
        if result is not None:
            return labels, result
    labels, indices, ends = _build_indexed_user_ranges(n_rows, uid_values, timestamps)
    return labels, indexed(indices, ends)
