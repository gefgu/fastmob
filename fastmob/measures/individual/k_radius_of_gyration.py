from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import k_radius_of_gyration_indexed, k_radius_of_gyration_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

from ._shared import _to_user_frame


def k_radius_of_gyration(
    traj: IntoDataFrame | BaseDataFrame,
    k: int = 2,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Compute the k-radius of gyration (km) for each user in the trajectory.

    The k-radius of gyration is the radius of gyration computed using only the
    k most-visited locations for each user. Formally:

    \\[
    r_g^{(k)}(u) =
    \\sqrt{
        \\frac{\\sum_{i \\in \\mathrm{top}\\text{-}k} w_i d_\\mathrm{haversine}(r_i, r_\\mathrm{cm})^2}
             {\\sum_{i \\in \\mathrm{top}\\text{-}k} w_i}
    }
    \\]

    where \\(r_\\mathrm{cm}\\) is the weighted center of mass over the top-k
    locations and \\(w_i\\) is the visit count of location \\(i\\).

    1. Resolves the column names, casts the coordinates to ``Float64`` and converts the datetimes
       to milliseconds.
    2. Groups the rows by user, in place when they are already grouped with finite coordinates,
       else through an index.
    3. In Rust, counts the visits to each exact ``(lat, lng)`` pair and keeps the ``k`` most
       visited; ties go to the place visited first.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    k : int, optional
        Number of most-visited locations to consider, at least 1; with 1 the radius is 0.
        Default 2.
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
        One row per user with columns ``[uid_col, "k_radius_of_gyration"]`` (without the uid
        column for a single individual), in the input's backend.

    Raises
    ------
    ValueError
        If ``k`` is below 1.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import k_radius_of_gyration
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-01 10:00"]),
    ...     "lat": [0.0, 0.0, 0.0],
    ...     "lng": [0.0, 2.0, 50.0],
    ... })
    >>> print(k_radius_of_gyration(traj, k=2).round(1).to_string(index=False))
     uid  k_radius_of_gyration
       1                 111.2

    References
    ----------
    - [PSRPGB2015] Pappalardo, L., Simini, F. Rinzivillo, S., Pedreschi, D. Giannotti, F. & Barabasi, A. L. (2015) Returners and Explorers dichotomy in human mobility. Nature Communications 6, https://www.nature.com/articles/ncomms9166

    See Also
    --------
    radius_of_gyration : Radius of gyration over all visited locations.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _drop_null_datetimes(df, datetime_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    timestamps_ms = _timestamp_arrow(df, datetime_col, as_ms=True)

    uid_values, indices, ends = _build_user_ranges_auto(len(df), _uid_arrow(df, uid_col), coordinates=(lats, lngs))
    if indices is None:
        radii = k_radius_of_gyration_presorted(lats, lngs, timestamps_ms, ends, k)
    else:
        radii = k_radius_of_gyration_indexed(lats, lngs, timestamps_ms, indices, ends, k)

    return _to_user_frame(df, uid_col, uid_values, {"k_radius_of_gyration": _as_arrow(radii)})
