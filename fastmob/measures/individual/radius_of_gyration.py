from __future__ import annotations

import warnings

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from narwhals.typing import IntoDataFrame

from fastmob._core import radius_of_gyration_checked, radius_of_gyration_grouped
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _filter_result_values,
    _to_native,
)
from fastmob.utils._user_ranges import _build_presorted_user_ends, _build_user_codes, _uid_arrow

from ._shared import _to_user_frame


def radius_of_gyration(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Compute the radius of gyration (km) for each user in the trajectory.

    The radius of gyration captures how far a user typically roams from their
    center of mass. Formally:

    \\[
    r_g(u) =
    \\sqrt{\\frac{1}{n_u} \\sum_i d_\\mathrm{haversine}(r_i, r_\\mathrm{cm})^2}
    \\]

    where \\(r_\\mathrm{cm}\\) is the arithmetic mean of the user's lat/lng
    coordinates.

    1. Resolves the column names and casts the coordinates to ``Float64``.
    2. Groups the rows by user; time order does not matter. Rows already grouped, with finite
       coordinates, are read in place (``radius_of_gyration_checked``); otherwise each row gets
       its user's code and is read once per pass, skipping rows without a valid coordinate
       (``radius_of_gyration_grouped``).
    3. Drops users with no valid row and warns about them. A single individual with no valid row
       gets 0 instead.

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
        One row per user with columns ``[uid_col, "radius_of_gyration"]`` (without the uid column
        for a single individual), in the input's backend.

    Warns
    -----
    RuntimeWarning
        When users are left without any valid coordinate row.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import radius_of_gyration
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00"]),
    ...     "lat": [0.0, 0.0],
    ...     "lng": [0.0, 2.0],
    ... })
    >>> print(radius_of_gyration(traj).round(1).to_string(index=False))
     uid  radius_of_gyration
       1               111.2

    References
    ----------
    - [GHB2008] Gonzalez, M. C., Hidalgo, C. A. & Barabasi, A. L. (2008) Understanding individual human mobility patterns. Nature, 453, 779-782, https://www.nature.com/articles/nature06958.
    - [PRQPG2013] Pappalardo, L., Rinzivillo, S., Qu, Z., Pedreschi, D. & Giannotti, F. (2013) Understanding the patterns of car travel. European Physics Journal Special Topics 215(1), 61-73, https://link.springer.com/article/10.1140%2Fepjst%2Fe2013-01715-5

    See Also
    --------
    k_radius_of_gyration : Radius of gyration restricted to the k most-visited locations.
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, _, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    # Order-independent, so the fast path only asks for grouping, and other rows are read with a code per row
    # instead of through an index.
    uid_arrow = _uid_arrow(df, uid_col)
    grouped = _build_presorted_user_ends(len(df), uid_arrow, check_grouped=True)
    result = None
    if grouped is not None:
        uid_values, ends = grouped
        result = radius_of_gyration_checked(lats, lngs, ends)
    if result is None:
        uid_values, codes, num_groups = _build_user_codes(len(df), uid_arrow)
        result = radius_of_gyration_grouped(lats, lngs, codes, num_groups)
    raw_values, raw_validity = result

    keep = np.asarray(raw_validity, dtype=bool)
    filtered_count = keep.size - int(keep.sum())
    if filtered_count:
        noun = "user" if filtered_count == 1 else "users"
        warnings.warn(
            f"radius_of_gyration filtered out {filtered_count} {noun} with no valid coordinate rows",
            RuntimeWarning,
            stacklevel=2,
        )

    if uid_col is None and not keep.any():
        return _to_native({"radius_of_gyration": [0.0]}, df)

    kept_uids = None if uid_col is None else pc.filter(pa.array(uid_values), pa.array(keep))
    kept_values = _filter_result_values(_as_arrow(raw_values), keep, dtype=np.float64)
    return _to_user_frame(df, uid_col, kept_uids, {"radius_of_gyration": kept_values})
