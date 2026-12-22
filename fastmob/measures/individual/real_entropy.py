"""Real entropy of individual mobility trajectories (Kontoyiannis estimator)."""

from __future__ import annotations

import narwhals as nw
import pyarrow.compute as pc
from narwhals.typing import IntoDataFrame

from fastmob._core import real_entropy_users as _real_entropy_users_rust
from fastmob.constants import LOCATION_CANDIDATES, TIMESTAMP_CANDIDATES, USER_ID_CANDIDATES
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _column_attribute,
    _drop_null_datetimes,
    _factorize_arrow_values,
    _pick_existing_column,
    _timestamp_arrow,
    _with_datetime_column,
)
from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow


def real_entropy(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    location_id_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the real (true) entropy of mobility for each user.

    Real entropy is estimated using the Kontoyiannis (1998) Lempel-Ziv
    entropy rate estimator applied to the sequence of visited locations.
    Each location is represented by its exact ``location_id`` value.

    The estimator captures both the frequency and the order of visits,
    unlike random entropy (which ignores order) and uncorrelated entropy
    (which ignores temporal correlations).

    1. Resolves the column names and drops rows with a null datetime or location.
    2. Indexes the rows by user in time order and replaces the location ids by integer codes.
    3. Runs the Rust estimator (``real_entropy_users``) on each user's sequence, in bits and not
       normalized.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Visits in any eager Narwhals backend, with datetime and location-ID columns. Without a
        user-ID column the whole frame is one individual.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        One row per user with columns ``["real_entropy", uid_col]``, in that order (without the
        uid column for a single individual), in the input's backend.

    Raises
    ------
    ValueError
        When no datetime or location-ID column is found.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import real_entropy
    >>> visits = pd.DataFrame({
    ...     "uid": [1, 1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
    ...     "location_id": ["home", "work", "home", "gym"],
    ... })
    >>> print(real_entropy(visits).round(3).to_string(index=False))
     real_entropy  uid
              1.6    1

    References
    ----------
    - [SQBB2010] Song, C., Qu, Z., Blumm, N. & Barabasi, A. L. (2010) Limits of Predictability in Human Mobility. Science 327(5968), 1018-1021, https://science.sciencemag.org/content/327/5968/1018

    See Also
    --------
    random_entropy : Maximum possible entropy assuming uniform visitation.
    uncorrelated_entropy : Entropy weighted by visit frequency (ignores temporal order).
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col = datetime_col or _column_attribute(traj, "datetime_col")
    uid_col = uid_col or _column_attribute(traj, "uid_col")
    datetime_col = datetime_col or _pick_existing_column(df.columns, TIMESTAMP_CANDIDATES)
    location_id_col = location_id_col or _pick_existing_column(df.columns, LOCATION_CANDIDATES)
    uid_col = uid_col or _pick_existing_column(df.columns, USER_ID_CANDIDATES)
    if datetime_col is None or location_id_col is None:
        raise ValueError("real_entropy requires datetime and location_id columns")
    df = _drop_null_datetimes(_with_datetime_column(df, datetime_col), datetime_col)
    df = df.drop_nulls(subset=[location_id_col])

    timestamps = _timestamp_arrow(df, datetime_col)
    uid_values, indices, ends = _build_indexed_user_ranges(len(df), _uid_arrow(df, uid_col), timestamps)

    location_codes, _ = _factorize_arrow_values(_as_arrow(df.get_column(location_id_col)), sort=False, labels=False)
    entropies = _real_entropy_users_rust(pc.take(location_codes, indices), ends, False)

    columns = {"real_entropy": entropies}
    if uid_col is not None:
        columns[uid_col] = uid_values

    return nw.from_dict(columns, backend=df.implementation).to_native()
