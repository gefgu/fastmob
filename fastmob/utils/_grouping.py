"""Dense factorization and per-user range builders for the indexed Rust kernels."""

from __future__ import annotations

from typing import Any

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ._arrow import _as_arrow
from ._profiling import StageTimer


def _take_uid_values(uid_values: Any | None, user_indices: Any) -> Any:
    """Return one UID label per flat output row using vectorized positional take."""
    if uid_values is None:
        return None
    return pc.take(_as_arrow(uid_values), _as_arrow(user_indices))


def _uint32_series(df: nw.DataFrame, values: Any) -> nw.Series:
    return nw.from_arrow(
        pa.table(
            {"__fastmob_uid_codes__": pa.array(_as_arrow(values), type=pa.uint32())}
        ),
        backend=df.implementation,
    ).get_column("__fastmob_uid_codes__")


def _factorize_arrow_values(values: Any, *, sort: bool) -> tuple[Any, Any]:
    """Dense-code an Arrow array's values.

    The Rust kernel (``fastmob-py/src/measures/individual/factorization.rs``)
    automatically dispatches to its parallel implementation once the input
    clears an internal row-count threshold -- there is no caller-facing
    parallel switch to set here.
    """
    from fastmob._core import factorize_arrow

    values = _as_arrow(values)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    if pa.types.is_null(values.type):
        # An empty or all-missing object column arrives as Arrow `null`, which the kernel rejects; as int64 it
        # keeps its meaning (zero rows, or one missing group).
        values = values.cast(pa.int64())
    raw_codes, raw_representatives = factorize_arrow(values, sort)
    del values
    return _as_arrow(raw_codes), _as_arrow(raw_representatives)


def _joint_factorize_arrow_values(*values: Any) -> tuple[pa.Array, ...]:
    """Factorize Arrow-compatible columns with one shared codebook.

    Nulls retain their validity bitmap so callers can pass the resulting codes
    directly to a kernel that skips missing values.
    """
    arrays = []
    for value in values:
        array = _as_arrow(value)
        arrays.append(
            array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array
        )
    if len({array.type for array in arrays}) != 1:
        raise ValueError("jointly factorized columns must use the same Arrow data type")
    codes, _ = _factorize_arrow_values(pa.concat_arrays(arrays), sort=False)
    offset = 0
    results = []
    for array in arrays:
        encoded = codes.slice(offset, len(array))
        results.append(
            pc.if_else(pc.is_valid(array), encoded, pa.scalar(None, type=pa.uint32()))
        )
        offset += len(array)
    return tuple(results)


def _all_unsigned_integer_arrow(*values: Any) -> bool:
    """True when every Arrow-compatible value already has an unsigned integer type.

    Lets a caller skip `_joint_factorize_arrow_values`: equality among
    already-numeric ids (e.g. H3 cell ids) is well-defined without building a
    shared dense codebook, so factorization there is pure overhead. Signed
    integer columns still go through factorization -- narrower, but avoids
    sign/range edge cases for a first cut.
    """
    return all(pa.types.is_unsigned_integer(_as_arrow(value).type) for value in values)


def _factorize_uids_uint32(
    df: nw.DataFrame,
    uid_col: str | None,
    *,
    sort: bool = False,
) -> tuple[nw.Series, int] | None:
    """Return dense UInt32 UID codes and group count while preserving original UID labels separately."""
    if uid_col is None:
        return None

    codes, representatives = _factorize_arrow_values(df.get_column(uid_col), sort=sort)
    return _uint32_series(df, codes), len(representatives)


def _build_indexed_user_ranges(
    num_rows: int,
    uid_values: Any | None = None,
    timestamp_values: Any | None = None,
) -> tuple[pa.Array | None, pa.Array, pa.Array]:
    """Build stable grouped indices, optionally ordered by timestamp within each user."""
    from fastmob._core import (
        indexed_user_indices,
        single_user_indices,
        time_ordered_user_indices,
    )

    timer = StageTimer("FASTMOB_PROFILE_JUMP_LENGTHS", "[jump_lengths] user ranges")
    if timestamp_values is not None:
        timestamp_values = pa.array(_as_arrow(timestamp_values))
        if len(timestamp_values) != num_rows:
            raise ValueError("timestamps and dataframe must have the same length")

    if uid_values is None:
        if timestamp_values is None:
            raw_indices, raw_ends = single_user_indices(num_rows)
        else:
            raw_indices, raw_ends = time_ordered_user_indices(None, timestamp_values)
        return None, pa.array(_as_arrow(raw_indices)), pa.array(_as_arrow(raw_ends))

    uid_values = pa.array(_as_arrow(uid_values))
    if len(uid_values) != num_rows:
        raise ValueError("uids and dataframe must have the same length")
    codes, representatives = _factorize_arrow_values(uid_values, sort=False)
    timer.checkpoint("user_id_factorization")
    if timestamp_values is None:
        raw_indices, raw_ends = indexed_user_indices(codes, len(representatives))
    else:
        raw_indices, raw_ends = time_ordered_user_indices(
            codes, timestamp_values, len(representatives)
        )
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
    num_rows: int,
    uid_values: Any | None = None,
    timestamp_values: Any | None = None,
    *,
    coordinates: tuple[Any, Any] | None = None,
) -> tuple[pa.Array | None, pa.Array | None, pa.Array]:
    """Build user ranges, taking the contiguous fast path when the data allows.

    Same contract as `_build_indexed_user_ranges`, except that the returned
    `indices` is ``None`` when the rows already satisfy the `presorted` kernels'
    preconditions -- the caller should then use its contiguous kernel with
    `ends` alone.

    Pass `timestamp_values` when the measure is order-dependent (jump lengths and
    friends): the fast path then additionally requires non-decreasing time
    within each user.  Order-independent measures (radius of gyration) leave it
    ``None`` and only require grouping.

    `coordinates` is the ``(latitudes, longitudes)`` pair the caller is about to
    hand its kernel.  The contiguous kernels sum coordinates with no per-row
    validity test, whereas the indexed ones skip invalid rows, so a frame with a
    null or NaN coordinate must stay on the indexed path to keep the same
    answer. Callers whose kernels do not read coordinates leave it ``None``;
    in that case only grouping and optional timestamp ordering are checked.

    Each UID must occupy one run. The function returns labels, optional
    gather indices, and exclusive run ends.
    """
    from fastmob._core import coordinates_all_finite, validate_timestamps_sorted

    def _coordinates_usable() -> bool:
        return coordinates is None or coordinates_all_finite(*coordinates)

    if timestamp_values is not None:
        timestamp_values = pa.array(_as_arrow(timestamp_values))
        if len(timestamp_values) != num_rows:
            raise ValueError("timestamps and dataframe must have the same length")
    if uid_values is None:
        ordered = timestamp_values is None or validate_timestamps_sorted(timestamp_values)
        if ordered and _coordinates_usable():
            return None, None, pa.array([num_rows] if num_rows else [], type=pa.uint64())
        return _build_indexed_user_ranges(num_rows, None, timestamp_values)

    uid_values = pa.array(_as_arrow(uid_values))
    if len(uid_values) != num_rows:
        raise ValueError("uids and dataframe must have the same length")
    boundaries = _build_presorted_user_ends_with_timestamps(uid_values, timestamp_values)
    if boundaries is not None and _coordinates_usable():
        labels, ends = boundaries
        return labels, None, ends

    return _build_indexed_user_ranges(num_rows, uid_values, timestamp_values)


def _user_boundaries(
    uid_values: pa.Array | pa.ChunkedArray,
    timestamp_values: Any | None = None,
) -> tuple[pa.Array, pa.Array, bool]:
    from fastmob._core import (
        compute_presorted_user_ends,
        compute_presorted_user_ends_with_timestamps,
        validate_timestamps_within_ends,
    )

    uids = pa.array(uid_values)
    values = uids
    if pa.types.is_dictionary(uids.type):
        dictionary = uids.dictionary
        try:
            unique = (
                not pa.types.is_floating(dictionary.type)
                and not dictionary.null_count
                and len(pc.unique(dictionary)) == len(dictionary)
            )
        except pa.ArrowNotImplementedError:
            unique = False
        # Codes preserve run equality only for a one-to-one, non-null dictionary.
        values = uids.indices if unique else uids.dictionary_decode()
    timestamps = pa.array(_as_arrow(timestamp_values)) if timestamp_values is not None else None
    if timestamps is None:
        raw_ends = compute_presorted_user_ends(values)
        ordered = True
    else:
        if len(timestamps) != len(uids):
            raise ValueError("uids and timestamps must have the same length")
        scanned = compute_presorted_user_ends_with_timestamps(values, timestamps)
        raw_ends, ordered = scanned if scanned is not None else (None, True)

    if raw_ends is None:
        encoded = pc.run_end_encode(values)
        ends = pc.cast(encoded.run_ends, pa.uint64())
        if timestamps is not None:
            ordered = validate_timestamps_within_ends(timestamps, ends)
    else:
        ends = pa.array(raw_ends)

    if not len(ends):
        return uids.slice(0, 0), ends, ordered
    starts = pa.concat_arrays([pa.array([0], type=pa.uint64()), ends.slice(0, len(ends) - 1)])
    return pc.take(uids, starts), ends, ordered


def _build_presorted_user_ends(
    df: nw.DataFrame,
    uid_values: pa.Array | pa.ChunkedArray | None = None,
) -> tuple[pa.Array | None, pa.Array]:
    """Return labels and exclusive ends for contiguous UID runs."""
    n = len(df)
    if uid_values is None:
        return None, pa.array([n] if n else [], type=pa.uint64())
    if len(uid_values) != n:
        raise ValueError("uids and dataframe must have the same length")
    labels, ends, _ = _user_boundaries(uid_values)
    return labels, ends


def _build_presorted_user_ends_with_timestamps(
    uid_values: pa.Array | pa.ChunkedArray,
    timestamp_values: Any | None = None,
) -> tuple[pa.Array, pa.Array] | None:
    """Return boundaries when UIDs are grouped and times ascend within each run."""
    if timestamp_values is not None:
        timestamp_values = pa.array(_as_arrow(timestamp_values))
        if len(timestamp_values) != len(uid_values):
            raise ValueError("uids and timestamps must have the same length")
    if len(uid_values) >= 65_536 and pa.types.is_integer(uid_values.type):
        # Many unsorted frames repeat a UID in the first few runs. Reject them
        # before allocating offsets and labels for every run in the full column.
        prefix_labels, _, _ = _user_boundaries(uid_values.slice(0, 256))
        if len(pc.unique(prefix_labels)) != len(prefix_labels):
            return None

    labels, ends, ordered = _user_boundaries(uid_values, timestamp_values)
    if not ordered:
        return None
    values = labels.dictionary_decode() if pa.types.is_dictionary(labels.type) else labels
    # Factorization uses the same equality as the scan for NaNs and signed zero.
    if pa.types.is_floating(values.type):
        _, representatives = _factorize_arrow_values(values, sort=False)
    else:
        try:
            representatives = pc.unique(values)
        except pa.ArrowNotImplementedError:
            _, representatives = _factorize_arrow_values(values, sort=False)
    if len(representatives) != len(labels):
        return None
    return labels, ends


def _build_presorted_indices_and_ends(
    df: nw.DataFrame,
    uid_values: pa.Array | pa.ChunkedArray | None = None,
) -> tuple[pa.Array | None, pa.Array, pa.Array]:
    """Build contiguous user ranges and the identity gather indices."""
    from fastmob._core import single_user_indices

    labels, ends = _build_presorted_user_ends(df, uid_values)
    identity_indices, _ = single_user_indices(len(df))
    return labels, pa.array(_as_arrow(identity_indices)), ends


def _grouped_arrow_values(
    starts: Any,
    ends: Any,
    values: Any,
    *,
    value_offsets: bool = False,
) -> Any:
    """Group a flat Arrow values array into a ``pa.ListArray`` of per-user sub-arrays."""
    starts = np.asarray(starts, dtype=np.uint64)
    ends = np.asarray(ends, dtype=np.uint64)
    if not value_offsets:
        # Row-index spans -> half-open slices of the flat output: a group of n rows
        # produces n-1 values (jump lengths).
        lengths = np.maximum(ends - starts, 1) - 1
        ends = np.cumsum(lengths, dtype=np.uint64)
        starts = ends - lengths
    # PyArrow's ListArray constructor accepts int64 offsets; semantic row and
    # value offsets remain UInt64 throughout this path.
    offsets = np.empty(len(starts) + 1, dtype=np.int64)
    offsets[:-1] = starts
    offsets[-1] = ends[-1] if len(ends) else 0
    return pa.ListArray.from_arrays(offsets, _as_arrow(values))
