"""Trajectory entropy and predictability measures (Kontoyiannis + Fano)."""

from __future__ import annotations

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrame

from fastmob._core import real_entropy_users as _real_entropy_users_rust
from fastmob._core import trajectory_predictability_batch as _trajectory_predictability_batch_rust
from fastmob.constants import LOCATION_CANDIDATES, TIMESTAMP_CANDIDATES, USER_ID_CANDIDATES
from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _column_attribute,
    _drop_null_datetimes,
    _from_native,
    _pick_existing_column,
    _plain_ids,
    _restore_ids,
    _sort_keeping_ties,
)
from fastmob.utils._user_ranges import _already_sorted

from ._shared import _location_sequences, _visit_user_frame


def _ordered_visits(
    visits: IntoDataFrame,
    user_id_col: str | None,
    location_id_col: str | None,
    timestamp_col: str | None,
) -> tuple[nw.DataFrame, str | None, str | None]:
    """Resolve the visit columns and put each user's visits together, in time order.

    1. Detects the columns not named.
    2. Sorts by ``[user, timestamp]``, or by the timestamp alone without a user column. Without a
       timestamp column the rows keep their order, so they must already be grouped by user.
    3. Drops visits with a null location.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str or None
        User-ID column; auto-detected when None.
    location_id_col : str or None
        Location-ID column; auto-detected when None.
    timestamp_col : str or None
        Column ordering the visits; auto-detected when None.

    Returns
    -------
    df : narwhals.DataFrame
        The ordered visits.
    user_id_col : str or None
        Resolved user-ID column.
    location_id_col : str or None
        Resolved location-ID column.

    Examples
    --------
    >>> import pandas as pd
    >>> visits = pd.DataFrame({"user_id": [2, 1], "location_id": ["a", "b"]})
    >>> df, user_id_col, location_id_col = _ordered_visits(visits, None, None, None)
    >>> df.get_column(user_id_col).to_list(), location_id_col
    ([2, 1], 'location_id')
    """
    df = _from_native(unwrap_native(visits))
    user_id_col = user_id_col or _column_attribute(visits, "uid_col")
    timestamp_col = timestamp_col or _column_attribute(visits, "datetime_col")

    user_id_col = user_id_col or _pick_existing_column(df.columns, USER_ID_CANDIDATES)
    location_id_col = location_id_col or _pick_existing_column(df.columns, LOCATION_CANDIDATES)
    timestamp_col = timestamp_col or _pick_existing_column(df.columns, TIMESTAMP_CANDIDATES)

    if location_id_col is None:
        raise ValueError(f"A location id column is required (looked for {LOCATION_CANDIDATES}); pass location_id_col.")
    df = _plain_ids(df, user_id_col, location_id_col)
    if timestamp_col:
        df = _drop_null_datetimes(df, timestamp_col)
        if not (user_id_col and _already_sorted(df, user_id_col, timestamp_col)):
            df = _sort_keeping_ties(df, [user_id_col, timestamp_col] if user_id_col else [timestamp_col])
    df = df.filter(~nw.col(location_id_col).is_null())
    return df, user_id_col, location_id_col


def trajectory_entropy(
    visits: IntoDataFrame,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    timestamp_col: str | None = None,
    normalized: bool = True,
) -> IntoDataFrame:
    """Compute Kontoyiannis entropy of mobility trajectories per user.

    1. Resolves the columns, orders each user's visits in time and drops null locations.
    2. Replaces the location ids by integer codes.
    3. Runs the Rust Kontoyiannis estimator (``real_entropy_users``) on each user's sequence.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str, optional
        User-ID column; auto-detected when None. Without one the whole frame is one individual.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    timestamp_col : str, optional
        Column ordering the visits; auto-detected when None. Without one the row order is kept.
    normalized : bool, optional
        When True (default), divide the entropy by ``log2`` of the user's number of visits and
        clip to ``[0, 1]``. When False, return bits.

    Returns
    -------
    dataframe
        One row per user with columns ``[user_id_col, "entropy"]`` (without the user column for a
        single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import trajectory_entropy
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2"],
    ...         "start_timestamp": pd.to_datetime(
    ...             [
    ...                 "2020-01-01 08:00",
    ...                 "2020-01-01 09:00",
    ...                 "2020-01-01 18:00",
    ...                 "2020-01-02 08:00",
    ...                 "2020-01-01 07:30",
    ...                 "2020-01-01 12:00",
    ...                 "2020-01-01 19:00",
    ...             ]
    ...         ),
    ...         "location_id": ["home", "work", "home", "gym", "home", "shop", "home"],
    ...     }
    ... )
    >>> result = trajectory_entropy(visits)
    >>> print(result.round(3).to_string(index=False))
    user_id  entropy
         u1     0.80
         u2     0.75
    """
    source = _from_native(unwrap_native(visits))
    df, user_id_col, location_id_col = _ordered_visits(visits, user_id_col, location_id_col, timestamp_col)
    location_codes, user_ids, ends = _location_sequences(df, user_id_col, location_id_col)
    entropies = _real_entropy_users_rust(location_codes, ends, normalized)
    result = _visit_user_frame(df, user_id_col, user_ids, {"entropy": np.asarray(entropies, dtype=np.float64)})
    return _restore_ids(result, source, user_id_col)


def trajectory_predictability(
    visits: IntoDataFrame,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    timestamp_col: str | None = None,
) -> IntoDataFrame:
    """Compute per-user maximum predictability via Fano's inequality.

    Follows Song et al. (2010): estimate the real entropy with the Kontoyiannis (1998)
    estimator, then solve Fano's inequality for the maximum predictability.

    1. Resolves the columns, orders each user's visits in time and drops null locations.
    2. Replaces the location ids by integer codes.
    3. Runs ``trajectory_predictability_batch`` in Rust, which does both steps of the method for
       each user.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    user_id_col : str, optional
        User-ID column; auto-detected when None. Without one the whole frame is one individual.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    timestamp_col : str, optional
        Column ordering the visits; auto-detected when None. Without one the row order is kept.

    Returns
    -------
    dataframe
        One row per user with columns ``[user_id_col, "real_entropy", "predictability",
        "n_unique_locations", "n_steps"]`` (without the user column for a single individual),
        in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import trajectory_predictability
    >>> visits = pd.DataFrame(
    ...     {
    ...         "user_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2"],
    ...         "start_timestamp": pd.to_datetime(
    ...             [
    ...                 "2020-01-01 08:00",
    ...                 "2020-01-01 09:00",
    ...                 "2020-01-01 18:00",
    ...                 "2020-01-02 08:00",
    ...                 "2020-01-01 07:30",
    ...                 "2020-01-01 12:00",
    ...                 "2020-01-01 19:00",
    ...             ]
    ...         ),
    ...         "location_id": ["home", "work", "home", "gym", "home", "shop", "home"],
    ...     }
    ... )
    >>> result = trajectory_predictability(visits)
    >>> print(result.round(3).to_string(index=False))
    user_id  real_entropy  predictability  n_unique_locations  n_steps
         u1         1.600           0.333                   3        4
         u2         1.189           0.500                   2        3
    """
    source = _from_native(unwrap_native(visits))
    df, user_id_col, location_id_col = _ordered_visits(visits, user_id_col, location_id_col, timestamp_col)
    location_codes, user_ids, ends = _location_sequences(df, user_id_col, location_id_col)
    real_entropies, predictabilities, n_unique_locations, n_steps = _trajectory_predictability_batch_rust(
        location_codes, ends
    )
    result = _visit_user_frame(
        df,
        user_id_col,
        user_ids,
        {
            "real_entropy": np.asarray(real_entropies, dtype=np.float64),
            "predictability": np.asarray(predictabilities, dtype=np.float64),
            "n_unique_locations": np.asarray(n_unique_locations, dtype=np.int64),
            "n_steps": np.asarray(n_steps, dtype=np.int64),
        },
    )
    return _restore_ids(result, source, user_id_col)
