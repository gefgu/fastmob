"""Trajectory diversity measure using suffix-array entropy."""

from __future__ import annotations

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrame

from fastmob._core import diversity_users
from fastmob.constants import (
    DATETIME_CANDIDATES,
    LOCATION_CANDIDATES,
    ROW_ORDER_COL,
    TIMESTAMP_CANDIDATES,
    USER_ID_CANDIDATES,
)
from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _column_attribute,
    _drop_null_datetimes,
    _from_native,
    _parsed_datetimes,
    _pick_existing_column,
    _plain_ids,
    _require_column,
    _restore_ids,
)
from fastmob.utils._user_ranges import _already_sorted

from ._shared import _location_sequences, _visit_user_frame


def diversity(
    visits: IntoDataFrame,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    datetime_col: str | None = None,
) -> IntoDataFrame:
    """Compute trajectory diversity per user using suffix-array entropy.

    Diversity is the share of the substrings of a user's location sequence that are distinct;
    repetitive movement gives a low value.

    1. Resolves the column names and drops visits with a null location or, with a warning, a null datetime.
    2. Sorts by user id and datetime, rows that tie keeping their input order, and replaces the location ids by
       integer codes.
    3. Runs the Rust suffix-array kernel (``diversity_users``). A user with fewer than 2 visits
       gets 0.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str, optional
        User-ID column; auto-detected when None. Without one the whole frame is one individual.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    datetime_col : str, optional
        Column ordering each user's visits; auto-detected when None. Without one the visits are read in the order
        of the rows.

    Returns
    -------
    dataframe
        One row per user with columns ``[user_id_col, "diversity"]`` (without the user column for
        a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import diversity
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2"],
    ...         "location_id": ["home", "work", "home", "gym", "home", "shop", "home"],
    ...     }
    ... )
    >>> result = diversity(visits)
    >>> print(result.round(3).to_string(index=False))
    user_id  diversity
         u1      0.900
         u2      0.833
    """
    df = _from_native(unwrap_native(visits))
    user_id_col = user_id_col or _column_attribute(visits, "uid_col")
    datetime_col = (
        datetime_col or _column_attribute(visits, "datetime_col") or _column_attribute(visits, "started_at_col")
    )

    if user_id_col is None:
        user_id_col = _pick_existing_column(df.columns, USER_ID_CANDIDATES)
    if location_id_col is None:
        location_id_col = _pick_existing_column(df.columns, LOCATION_CANDIDATES)
    if datetime_col is None:
        datetime_col = _pick_existing_column(df.columns, [*TIMESTAMP_CANDIDATES, *DATETIME_CANDIDATES, "started_at"])
    else:
        _require_column(df.columns, datetime_col)
    if location_id_col is None:
        raise ValueError(f"A location id column is required (looked for {LOCATION_CANDIDATES}); pass location_id_col.")

    df = df.filter(~nw.col(location_id_col).is_null())
    plain = _plain_ids(df, user_id_col, location_id_col)
    order = [user_id_col] if user_id_col else []
    if datetime_col:
        plain = _parsed_datetimes(_drop_null_datetimes(plain, datetime_col), datetime_col)
        order.append(datetime_col)
    if len(order) == 2 and _already_sorted(plain, *order):
        order = []  # the sort would leave every row where it is
    if order and plain.implementation is nw.Implementation.POLARS:
        # Rows that tie keep their input order. A stable sort is 1.5x faster than a row number as last key.
        plain = _from_native(plain.to_native().sort(order, maintain_order=True))
    elif order:
        # No other backend promises a stable sort, so the row number decides ties.
        plain = plain.with_row_index(ROW_ORDER_COL).sort([*order, ROW_ORDER_COL])
    location_codes, user_ids, ends = _location_sequences(plain, user_id_col, location_id_col)
    values = np.asarray(diversity_users(location_codes, ends), dtype=np.float64)

    result = _visit_user_frame(plain, user_id_col, user_ids, {"diversity": values if user_id_col else values[:1]})
    return _restore_ids(result, df, user_id_col)
