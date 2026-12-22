from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw

from fastmob.constants import LAT_CANDIDATES, LNG_CANDIDATES
from fastmob.utils._common import _column_attribute, _pick_existing_column

from ..individual.home_location import home_location

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.trajectory_dataframe import TrajDataFrame


def homes_per_location(
    traj: IntoDataFrame | TrajDataFrame,
    *,
    start_night: int = 22,
    end_night: int = 7,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the number of users whose home is at each distinct location.

    The number of home locations at location :math:`j` is computed as
    [PRS2016]:

    .. math::

        N_{\\text{homes}}(j) = \\bigl|\\{h_u \\mid h_u = j,\\, u \\in U\\}\\bigr|

    where :math:`h_u` indicates the home location of individual :math:`u`
    (see `home_location`) and :math:`U`
    is the set of all individuals.

    1. Infer one home per user with `home_location`, which skips rows with a missing coordinate and warns.
    2. Count the users of each distinct home position; a user without any position is not counted.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory dataframe; any Narwhals-compatible eager backend (pandas,
        polars, …).  Must have datetime, latitude, and longitude columns.
    start_night : int, optional
        Hour (0–23) at which the nighttime window begins.  Default: 22.
    end_night : int, optional
        Hour (0–23) at which the nighttime window ends (exclusive), as in `home_location`; it must differ from
        ``start_night``.  Default: 7.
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
        One row per distinct home location with columns
        ``[lat_col, lng_col, "n_homes"]``, sorted by descending count.
        The returned backend matches the input backend.

    Raises
    ------
    ValueError
        If the coordinate columns cannot be found, or their names are not among the recognised ones.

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
    >>> from fastmob import homes_per_location
    >>> result = homes_per_location(df)
    >>> print(result.round({"lat": 3, "lng": 3}).head().to_string(index=False))
       lat      lng  n_homes
    39.891 -105.069        1
    37.630 -122.411        1
    39.739 -104.985        1

    References
    ----------
    - [PRS2016] Pappalardo, L., Rinzivillo, S. & Simini, F. (2016) Human Mobility Modelling: exploration and preferential return meet the gravity model. Procedia Computer Science 83, 934-939, http://dx.doi.org/10.1016/j.procs.2016.04.188

    See Also
    --------
    visits_per_location : Total visit count per location across all users.
    home_location : Inferred home location from nighttime visits (individual measure).
    """
    homes = nw.from_native(
        home_location(
            traj,
            start_night=start_night,
            end_night=end_night,
            datetime_col=datetime_col,
            lat_col=lat_col,
            lng_col=lng_col,
            uid_col=uid_col,
        ),
        eager_only=True,
    )
    # `home_location` keeps the input's column names but does not report them, so they are detected again.
    home_lat = lat_col or _column_attribute(traj, "lat_col") or _pick_existing_column(homes.columns, LAT_CANDIDATES)
    home_lng = lng_col or _column_attribute(traj, "lng_col") or _pick_existing_column(homes.columns, LNG_CANDIDATES)
    if home_lat is None or home_lng is None:
        raise ValueError(
            f"Could not detect lat/lng columns in home_location result. "
            f"Looked for: lat={LAT_CANDIDATES}, lng={LNG_CANDIDATES}. "
            f"Available columns: {homes.columns}."
        )

    # A user without any position has no home to count.
    has_home = ~(nw.col(home_lat).is_null() | nw.col(home_lat).is_nan())
    return (
        homes.select([home_lat, home_lng])
        .filter(has_home)
        .group_by([home_lat, home_lng])
        .agg(nw.len().alias("n_homes"))
        .sort("n_homes", descending=True)
        .to_native()
    )
