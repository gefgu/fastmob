"""Result assembly and visit-sequence preparation shared by several individual measures."""

from __future__ import annotations

from typing import Any

import narwhals as nw
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob.utils._common import _as_arrow, _factorize_arrow_values, _to_native
from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow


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
    columns: dict[str, list[float] | list[int]],
) -> IntoDataFrame:
    """Build a visit measure's result from per-user Python lists, with the user id first when there is one."""
    if user_id_col:
        columns = {user_id_col: user_ids.to_pylist(), **columns}
    return nw.from_dict(columns, backend=df.implementation).to_native()
