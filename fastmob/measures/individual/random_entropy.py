from __future__ import annotations

import math

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import number_of_locations_indexed, number_of_locations_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _from_dict,
    _from_native,
    _narwhals_safe_value,
    _skip_missing_coordinates,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow


def random_entropy(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the random entropy of mobility for each user.

    Random entropy is defined as \\(\\log_2(n)\\), where \\(n\\) is the number of
    distinct locations visited by the user.  A location is a unique exact
    ``(lat, lng)`` pair — matching the skmob convention (float equality,
    no spatial clustering).

    This is the maximum possible entropy for a user who visits \\(n\\)
    distinct places, assuming all locations are equally likely.

    1. Resolves the column names, casts the coordinates to ``Float64`` and groups the rows by
       user. Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. Counts each user's distinct locations in Rust, reading rows already grouped in place
       (``number_of_locations_presorted``) and others through an index
       (``number_of_locations_indexed``).
    3. Drops users without a valid coordinate and takes ``log2`` of the count.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        One row per user with columns ``[uid_col, "random_entropy"]`` (without the uid column for
        a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import random_entropy
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
    ...     "lat": [0.0, 1.0, 0.0],
    ...     "lng": [0.0, 1.0, 0.0],
    ... })
    >>> print(random_entropy(traj).to_string(index=False))
     uid  random_entropy
       1             1.0

    References
    ----------
    - [EP2009] Eagle, N. & Pentland, A. S. (2009) Eigenbehaviors: identifying structure in routine. Behavioral Ecology and Sociobiology 63(7), 1057-1066, https://link.springer.com/article/10.1007/s00265-009-0830-6
    - [SQBB2010] Song, C., Qu, Z., Blumm, N. & Barabasi, A. L. (2010) Limits of Predictability in Human Mobility. Science 327(5968), 1018-1021, https://science.sciencemag.org/content/327/5968/1018

    See Also
    --------
    uncorrelated_entropy : Entropy weighted by visit frequency (ignores temporal order).
    real_entropy : Entropy that captures temporal order and frequency of visits.
    """
    df = _from_native(unwrap_native(traj))
    df, _, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _skip_missing_coordinates(df, lat_col, lng_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    uid_values, indices, ends = _build_user_ranges_auto(
        len(df), _uid_arrow(df, uid_col), coordinates=(lats, lngs), keep_dictionary=True
    )
    if indices is None:
        counts = number_of_locations_presorted(lats, lngs, ends)
    else:
        counts = number_of_locations_indexed(lats, lngs, indices, ends)

    columns = {"__n_locations__": _narwhals_safe_value(_as_arrow(counts))}
    if uid_col is not None:
        columns[uid_col] = uid_values

    result = (
        _from_dict(columns, df.implementation)
        .filter(nw.col("__n_locations__") > 0)
        .with_columns(
            nw.when(nw.col("__n_locations__") <= 1)
            .then(nw.lit(0.0))
            .otherwise(nw.col("__n_locations__").log() / math.log(2))
            .alias("random_entropy")
        )
    )

    if uid_col is None:
        return result.select(["random_entropy"]).to_native()
    return result.select([uid_col, "random_entropy"]).to_native()
