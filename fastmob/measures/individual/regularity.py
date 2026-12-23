"""Regularity measure for visit trajectories."""

from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob.constants import LOCATION_CANDIDATES, LOCATION_TYPE_CANDIDATES, USER_ID_CANDIDATES
from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _column_attribute,
    _empty_like,
    _from_native,
    _pick_existing_column,
    _plain_ids,
    _restore_ids,
)


def regularity(
    visits: IntoDataFrame,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    location_type_col: str | None = None,
) -> IntoDataFrame:
    """Compute regularity per user.

    Regularity measures how repetitively a user visits the same places:

        regularity = 1 - (unique_locations / total_visits)

    1. Resolves the columns not named.
    2. Counts each user's visits (rows) and their distinct ``(location_id, location_type)``
       pairs, or distinct ``location_id`` values without a type column. Without a location column
       the distinct count is 0.
    3. Applies the formula and sorts by user.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str, optional
        User-ID column; auto-detected when None. Without one the whole frame is one individual.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    location_type_col : str, optional
        Location type or activity purpose column. Auto-detected when None, so a matching column
        in ``visits`` is always used.

    Returns
    -------
    dataframe
        One row per user with columns ``[user_id_col, "regularity"]`` (without the user column
        for a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import regularity
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2"],
    ...         "location_id": ["home", "work", "home", "gym", "home", "shop", "home"],
    ...     }
    ... )
    >>> result = regularity(visits)
    >>> print(result.round(3).to_string(index=False))
    user_id  regularity
         u1       0.250
         u2       0.333
    """
    df = _from_native(unwrap_native(visits))
    user_id_col = user_id_col or _column_attribute(visits, "uid_col")

    if user_id_col is None:
        user_id_col = _pick_existing_column(df.columns, USER_ID_CANDIDATES)
    if location_id_col is None:
        location_id_col = _pick_existing_column(df.columns, LOCATION_CANDIDATES)
    if location_type_col is None:
        location_type_col = _pick_existing_column(df.columns, LOCATION_TYPE_CANDIDATES)

    key_cols = [col for col in (location_id_col, location_type_col) if col] if location_id_col else []

    source = df
    df = _plain_ids(df, user_id_col, *key_cols)

    if len(df) == 0:
        columns = [user_id_col, "regularity"] if user_id_col else ["regularity"]
        return _empty_like(df, columns)

    if not user_id_col:
        unique = len(df.select(key_cols).unique()) if key_cols else 0
        return nw.from_dict({"regularity": [1.0 - unique / len(df)]}, backend=df.implementation).to_native()

    totals = df.group_by(user_id_col).agg(nw.len().alias("__total__"))
    if key_cols:
        uniques = df.select([user_id_col, *key_cols]).unique().group_by(user_id_col).agg(nw.len().alias("__unique__"))
        result = totals.join(uniques, on=user_id_col, how="left")
    else:
        result = totals.with_columns(nw.lit(0).alias("__unique__"))

    table = (
        result.with_columns((nw.lit(1.0) - nw.col("__unique__") / nw.col("__total__")).alias("regularity"))
        .select([user_id_col, "regularity"])
        .sort(user_id_col)
        .to_native()
    )
    return _restore_ids(table, source, user_id_col)
