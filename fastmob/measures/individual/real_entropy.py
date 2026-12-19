"""Real entropy of individual mobility trajectories (Kontoyiannis estimator)."""

from __future__ import annotations

from typing import Any

import narwhals as nw
import pyarrow.compute as pc

from fastmob._core import real_entropy_users as _real_entropy_users_rust
from fastmob.core.base import unwrap_native
from fastmob.utils._columns import LOCATION_CANDIDATES, TIMESTAMP_CANDIDATES, USER_ID_CANDIDATES, _pick_existing_column
from fastmob.utils._grouping import _build_indexed_user_ranges, _factorize_arrow_values
from fastmob.utils._time import _extract_timestamp_arrow, _with_datetime_column


def real_entropy(
    traj: Any,
    *,
    datetime_col: str | None = None,
    location_id_col: str | None = None,
    uid_col: str | None = None,
) -> Any:
    """Return the real (true) entropy of mobility for each user.

    Real entropy is estimated using the Kontoyiannis (1998) Lempel-Ziv
    entropy rate estimator applied to the sequence of visited locations.
    Each location is represented by its exact ``location_id`` value.

    The estimator captures both the frequency and the order of visits,
    unlike random entropy (which ignores order) and uncorrelated entropy
    (which ignores temporal correlations).

    Parameters
    ----------
    traj : dataframe
        Trajectory dataframe; any Narwhals-compatible eager backend (pandas,
        polars, …).  Must have datetime and location-ID columns.
        A user-ID column is optional; when absent the whole frame is treated
        as a single individual.
    datetime_col : str or None, optional
        Explicit datetime column name.  Auto-detected when None.
    location_id_col : str or None, optional
        Explicit location-ID column name.  Auto-detected when None.
    uid_col : str or None, optional
        Explicit user-ID column name.  Auto-detected when None.

    Returns
    -------
    pandas or Polars DataFrame
        One row per user with columns ``[uid_col, "real_entropy"]``.
        The returned backend matches the input backend.


    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> url = fastmob.data.BRIGHTKITE_SAMPLE
    >>> df = pd.read_csv(
    ...     url,
    ...     sep="\\t",
    ...     header=0,
    ...     nrows=5000,
    ...     names=["uid", "datetime", "lat", "lng", "location id"],
    ... )
    >>> df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    >>> df["location_id"] = df["location id"].astype("string")
    >>> df = df.dropna(subset=["uid", "datetime", "lat", "lng"])[
    ...     ["uid", "datetime", "lat", "lng", "location_id"]
    ... ]
    >>> print(df.head().to_string(index=False))
     uid                  datetime       lat         lng                              location_id
       0 2010-10-16 06:02:04+00:00 39.891383 -105.070814         7a0f88982aa015062b95e3b4843f9ca2
       0 2010-10-16 03:48:54+00:00 39.891077 -105.068532         dd7cd3d264c2d063832db506fba8bf79
       0 2010-10-14 18:25:51+00:00 39.750469 -104.999073 9848afcc62e500a01cf6fbf24b797732f8963683
       0 2010-10-14 00:21:47+00:00 39.752713 -104.996337         2ef143e12038c870038df53e0478cefc
       0 2010-10-13 23:31:51+00:00 39.752508 -104.996637         424eb3dd143292f9e013efa00486c907
    >>> from fastmob import real_entropy
    >>> result = real_entropy(df)
    >>> print(result.round({"real_entropy": 3}).head().to_string(index=False))
     uid  real_entropy
       0         4.905
       1         2.200
       2         4.683

    References
    ----------
    - [SQBB2010] Song, C., Qu, Z., Blumm, N. & Barabasi, A. L. (2010) Limits of Predictability in Human Mobility. Science 327(5968), 1018-1021, https://science.sciencemag.org/content/327/5968/1018

    See Also
    --------
    random_entropy : Maximum possible entropy assuming uniform visitation.
    uncorrelated_entropy : Entropy weighted by visit frequency (ignores temporal order).
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    datetime_col = datetime_col or _pick_existing_column(df.columns, TIMESTAMP_CANDIDATES)
    location_id_col = location_id_col or _pick_existing_column(df.columns, LOCATION_CANDIDATES)
    uid_col = uid_col or _pick_existing_column(df.columns, USER_ID_CANDIDATES)
    if datetime_col is None or location_id_col is None:
        raise ValueError("real_entropy requires datetime and location_id columns")
    df = _with_datetime_column(df, datetime_col)
    df = df.drop_nulls(subset=[datetime_col, location_id_col])

    timestamps = _extract_timestamp_arrow(df, datetime_col)
    uid_values, indices, ends = _build_indexed_user_ranges(
        len(df),
        df.get_column(uid_col).to_arrow() if uid_col is not None else None,
        timestamps,
    )

    location_codes, _ = _factorize_arrow_values(df.get_column(location_id_col).to_arrow(), sort=False)
    ordered_location_codes = pc.take(location_codes, indices)
    entropies = _real_entropy_users_rust(ordered_location_codes, ends, False)

    result_dict: dict[str, Any] = {"real_entropy": entropies}
    if uid_col is not None:
        result_dict[uid_col] = uid_values

    return nw.from_dict(result_dict, backend=df.implementation).to_native()
