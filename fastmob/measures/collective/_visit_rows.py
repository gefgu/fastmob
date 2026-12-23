"""Row preparation shared by the location entropies and `visits_per_time_unit`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw

from fastmob.core.base import unwrap_native
from fastmob.utils._common import (
    _detect_trajectory_columns,
    _drop_null_datetimes,
    _from_native,
    _merge_signed_zeros,
    _skip_missing_coordinates,
    _with_datetime_column,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.trajectory_dataframe import TrajDataFrame


def _visit_rows(
    traj: IntoDataFrame | TrajDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    keep_uid: bool = True,
) -> tuple[nw.DataFrame, str, str, str, str | None]:
    """Keep the columns and rows of a trajectory that describe a visit: a time and a position.

    1. Unwrap a fastmob dataframe wrapper and resolve the column names not given.
    2. Select the datetime, latitude, longitude and (with ``keep_uid``) uid columns, so that the rest of a wide
       input is not processed.
    3. Ensure the datetime column has a datetime dtype.
    4. Drop rows with a null datetime or a missing (null or NaN) latitude or longitude, with a warning; a null uid
       is kept.

    Unlike `_prepare_trajectory`, this neither sorts nor casts the coordinates, and it takes no column names from
    a ``TrajDataFrame``.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.
    keep_uid : bool, optional
        Whether to carry the user-ID column along.

    Returns
    -------
    df : narwhals.DataFrame
        The visit rows.
    datetime_col : str
        Resolved datetime column.
    lat_col : str
        Resolved latitude column.
    lng_col : str
        Resolved longitude column.
    uid_col : str or None
        Resolved user-ID column, or None when there is none.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"datetime": ["2020-01-01", None], "lat": [0, 1], "lng": [0, 1], "speed": [3, 4]})
    >>> df, *_, uid_col = _visit_rows(traj)
    >>> df.columns, len(df), uid_col
    (['datetime', 'lat', 'lng'], 1, None)
    """
    df = _from_native(unwrap_native(traj))
    datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col, source=traj
    )
    columns = [datetime_col, lat_col, lng_col] + ([uid_col] if keep_uid and uid_col is not None else [])
    df = _merge_signed_zeros(_with_datetime_column(df.select(columns), datetime_col), uid_col)
    df = _skip_missing_coordinates(_drop_null_datetimes(df, datetime_col), lat_col, lng_col)
    df = df.drop_nulls(subset=[lat_col, lng_col])
    return df, datetime_col, lat_col, lng_col, uid_col
