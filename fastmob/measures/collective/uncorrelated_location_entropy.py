from __future__ import annotations

import math
from typing import TYPE_CHECKING

import narwhals as nw

from ._location_entropy import _location_visits, _single_user_entropy

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.trajectory_dataframe import TrajDataFrame


def uncorrelated_location_entropy(
    traj: IntoDataFrame | TrajDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the uncorrelated entropy for each distinct location across all users.

    For each location ``l``, computes the Shannon entropy over the distribution
    of visit probabilities:

    \\[
    S_\\mathrm{unc}(l) = -\\sum_u p(u, l) \\log_2(p(u, l))
    \\]

    where \\(p(u, l)\\) is the fraction of all visits to \\(l\\) that belong to
    user \\(u\\).  A location is a unique exact ``(lat, lng)`` pair.

    1. Keep the rows with a datetime and a position, and cast the coordinates to ``Float64``. Rows with a missing
       (null or NaN) coordinate are skipped, with a warning.
    2. Count the visits of each user to each location.
    3. Divide by the location's total to get \\(p(u, l)\\), and sum \\(-p \\log_2 p\\) per location.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory dataframe; any Narwhals-compatible eager backend (pandas,
        polars, …).  Must have datetime, latitude, and longitude columns.
        A user-ID column is optional; when absent all rows are treated as
        coming from a single individual (entropy will be 0 everywhere).
    datetime_col : str or None, optional
        Explicit datetime column name.  Auto-detected when None.
    lat_col : str or None, optional
        Explicit latitude column name.  Auto-detected when None.
    lng_col : str or None, optional
        Explicit longitude column name.  Auto-detected when None.
    uid_col : str or None, optional
        Explicit user-ID column name.  Auto-detected when None.

    Returns
    -------
    dataframe
        One row per distinct ``(lat, lng)`` location, sorted by it, with columns
        ``[lat_col, lng_col, "uncorrelated_entropy"]``.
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
    >>> from fastmob import uncorrelated_location_entropy
    >>> result = uncorrelated_location_entropy(df)
    >>> print(result.round({"uncorrelated_entropy": 3}).head().to_string(index=False))
          lat        lng  uncorrelated_entropy
     0.000000   0.000000                 0.911
    29.532220 -98.300914                 0.000
    29.942673 -90.064455                 0.000
    29.948116 -90.063436                 0.000
    29.948125 -90.063510                 0.000

    References
    ----------
    - [CML2011] Cho, E., Myers, S. A. & Leskovec, J. (2011) Friendship and mobility: user movement in location-based social networks. In Proceedings of the 17th ACM SIGKDD international conference on Knowledge discovery and data mining, 1082-1090, https://dl.acm.org/citation.cfm?id=2020579

    See Also
    --------
    random_location_entropy : Baseline entropy assuming uniform visitation across users.
    """
    df, lat_col, lng_col, uid_col = _location_visits(
        traj, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col
    )
    if uid_col is None:
        return _single_user_entropy(df, lat_col, lng_col, "uncorrelated_entropy").to_native()

    visit_counts = (
        df.select([uid_col, lat_col, lng_col]).group_by([uid_col, lat_col, lng_col]).agg(nw.len().alias("__visits__"))
    )
    p = nw.col("__visits__") / nw.col("__visits__").sum().over([lat_col, lng_col])
    # `* -1` rather than a leading minus: Narwhals expressions have no unary negation.
    entropy_term = (p * (p.log() / math.log(2))) * -1
    return (
        visit_counts.with_columns(entropy_term.alias("__entropy_term__"))
        .group_by([lat_col, lng_col])
        .agg(nw.col("__entropy_term__").sum().alias("uncorrelated_entropy"))
        .sort([lat_col, lng_col])
        .select([lat_col, lng_col, "uncorrelated_entropy"])
        .to_native()
    )
