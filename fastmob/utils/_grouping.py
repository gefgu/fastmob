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
        pa.table({"__fastmob_uid_codes__": pa.array(_as_arrow(values), type=pa.uint32())}),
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
        arrays.append(array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array)
    if len({array.type for array in arrays}) != 1:
        raise ValueError("jointly factorized columns must use the same Arrow data type")
    codes, _ = _factorize_arrow_values(pa.concat_arrays(arrays), sort=False)
    offset = 0
    results = []
    for array in arrays:
        encoded = codes.slice(offset, len(array))
        results.append(pc.if_else(pc.is_valid(array), encoded, pa.scalar(None, type=pa.uint32())))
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
    df: nw.DataFrame,
    uid_col: str | None,
    timestamps: Any | None = None,
    uid_values: Any | None = None,
) -> tuple[Any | None, Any, Any]:
    """Build stable grouped indices, optionally ordered by timestamp within each user.

    `uid_values` lets a caller pass an Arrow uid column it already holds; see
    `_build_presorted_user_ends`.
    """
    from fastmob._core import (
        indexed_user_indices,
        single_user_indices,
        time_ordered_user_indices,
    )

    timer = StageTimer("FASTMOB_PROFILE_JUMP_LENGTHS", "[jump_lengths] user ranges")

    if uid_col is None:
        if timestamps is None:
            raw_indices, raw_ends = single_user_indices(len(df))
        else:
            raw_indices, raw_ends = time_ordered_user_indices(None, timestamps)
        return None, pa.array(_as_arrow(raw_indices)), pa.array(_as_arrow(raw_ends))

    if uid_values is None:
        uid_values = pa.array(df.get_column(uid_col).to_arrow())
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
    df: nw.DataFrame,
    uid_col: str | None,
    timestamps: Any | None = None,
    *,
    coordinates: tuple[Any, Any] | None = None,
    uid_values: Any | None = None,
) -> tuple[Any | None, Any | None, Any]:
    """Build user ranges, taking the contiguous fast path when the data allows.

    Same contract as `_build_indexed_user_ranges`, except that the returned
    `indices` is ``None`` when the rows already satisfy the `presorted` kernels'
    preconditions -- the caller should then use its contiguous kernel with
    `ends` alone.

    Pass `timestamps` when the measure is order-dependent (jump lengths and
    friends): the fast path then additionally requires non-decreasing time
    within each user.  Order-independent measures (radius of gyration) leave it
    ``None`` and only require grouping.

    `coordinates` is the ``(latitudes, longitudes)`` pair the caller is about to
    hand its kernel.  The contiguous kernels sum coordinates with no per-row
    validity test, whereas the indexed ones skip invalid rows, so a frame with a
    null or NaN coordinate must stay on the indexed path to keep the same
    answer. Callers whose kernels do not read coordinates leave it ``None``;
    in that case only grouping and optional timestamp ordering are checked.

    Contiguity requires that each uid lead at most one run. The primitive
    scan builds the boundaries needed by the contiguous kernels and stops at
    the first repeated run. Other uid types use Arrow's `run_end_encode` and
    check the resulting run labels for repeats.

    The ordering checks run before the coordinate one even though the coordinate
    one is simpler: row order is what actually varies between frames, so testing
    it first is what keeps a frame that was never going to qualify from paying
    for a scan of both coordinate columns.

    Output: [AI AGENT FILL THIS LATER AND MAKE IT MORE CLEAR IN HOW IT WORKS]
    """
    from fastmob._core import (
        coordinates_all_finite,
        single_user_indices,
        time_ordered_user_indices,
        validate_timestamps_sorted,
        validate_timestamps_within_ends,
    )

    def _coordinates_usable() -> bool:
        return coordinates is None or coordinates_all_finite(*coordinates)

    n = len(df)
    if uid_col is None:
        ordered = timestamps is None or validate_timestamps_sorted(timestamps)
        if ordered and _coordinates_usable():
            return None, None, pa.array([] if n == 0 else [n], type=pa.uint64())
        if timestamps is None:
            raw_indices, raw_ends = single_user_indices(n)
        else:
            raw_indices, raw_ends = time_ordered_user_indices(None, timestamps)
        return None, pa.array(_as_arrow(raw_indices)), pa.array(_as_arrow(raw_ends))

    # Materialized once and shared with whichever path wins, so guessing wrong
    # does not convert the uid column twice.
    uid_values = (
        pa.array(_as_arrow(uid_values)) if uid_values is not None else pa.array(df.get_column(uid_col).to_arrow())
    )
    labels, ends, grouped = _presorted_user_ends_and_grouped(df, uid_col, uid_values, check_grouped=True)
    if grouped is None:
        grouped = len(pc.unique(labels)) == len(labels)
    if grouped and (timestamps is None or validate_timestamps_within_ends(timestamps, ends)) and _coordinates_usable():
        return labels, None, ends

    return _build_indexed_user_ranges(df, uid_col, timestamps, uid_values)


def _build_presorted_user_ends(
    df: nw.DataFrame,
    uid_col: str | None,
    uid_values: Any | None = None,
) -> tuple[Any | None, Any]:
    """Build contiguous user group end indices for data already grouped by user.

    `uid_values` lets a caller that has already materialized the uid column as
    an Arrow array hand it over rather than have it converted again; converting
    a 4M-row column measured ~6ms.
    """
    labels, ends, _ = _presorted_user_ends_and_grouped(df, uid_col, uid_values)
    return labels, ends


def _presorted_user_ends_and_grouped(
    df: nw.DataFrame,
    uid_col: str | None,
    uid_values: Any | None = None,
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

    n = len(df)
    if uid_col is None:
        return None, pa.array([] if n == 0 else [n], type=pa.uint64()), None

    if uid_values is None:
        uid_values = pa.array(df.get_column(uid_col).to_arrow())
    if n == 0:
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
    df: nw.DataFrame,
    uid_col: str | None,
    uid_values: Any | None = None,
) -> tuple[Any | None, Any, Any]:
    """Cheap presorted-mode drop-in for `_build_indexed_user_ranges`.

    `_build_indexed_user_ranges` always pays for a hash-based factorize plus
    the ``indexed_user_indices``/``time_ordered_user_indices`` Rust kernels --
    work that makes sense when the caller's ordering can't be trusted, but is
    pure waste when the frame is already grouped by user and, within each
    user, already in the desired order: the "sorted indices" the kernel needs
    are then just the identity permutation, and the only real work left is
    finding each user's contiguous run boundary, which
    `_build_presorted_user_ends` already does via a single `pyarrow`
    `run_end_encode` scan -- no hashing, no Rust factorize call.

    ``cluster()`` gets the same saving a different way: it physically sorts
    the frame via ``_prepare_trajectory(sort=True)`` and then calls
    `_build_presorted_user_ends` directly, since its kernel needs only
    boundaries and no indices array. This helper carries that same
    "boundaries are cheap" idea to the indices-based, non-physically-resorted
    call sites, which still need an explicit ``sorted_indices`` array to hand
    the kernel.

    The remaining caller is `fastmob.preprocessing._filter`, whose ``filter``
    and outlier-detection entry points take an internal ``is_sorted`` flag.
    Measures that detect orderedness rather than being told about it go
    through `_build_user_ranges_auto` instead, which returns ``None`` indices
    on the contiguous path and lets the caller substitute
    ``single_user_indices`` only if its kernel needs them.
    """
    from fastmob._core import single_user_indices

    labels, ends = _build_presorted_user_ends(df, uid_col, uid_values)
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
