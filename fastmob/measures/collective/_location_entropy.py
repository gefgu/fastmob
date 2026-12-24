"""Steps shared by the two per-location entropies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw

from ._visit_rows import _visit_rows

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.trajectory_dataframe import TrajDataFrame


def _location_visits(
    traj: IntoDataFrame | TrajDataFrame,
    *,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> tuple[nw.DataFrame, str, str, str | None]:
    """Return the visit rows with ``Float64`` coordinates, which identify the locations.

    1. Take the rows of `_visit_rows`.
    2. Cast the coordinates to ``Float64`` when they have another dtype.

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

    Returns
    -------
    df : narwhals.DataFrame
        One row per visit.
    lat_col : str
        Resolved latitude column.
    lng_col : str
        Resolved longitude column.
    uid_col : str or None
        Resolved user-ID column, or None when there is none.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"datetime": ["2020-01-01"], "lat": [1], "lng": [2]})
    >>> df, lat_col, lng_col, uid_col = _location_visits(traj)
    >>> df.get_column(lat_col).to_list()
    [1.0]
    """
    df, _, lat_col, lng_col, uid_col = _visit_rows(
        traj, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, uid_col=uid_col
    )
    if df.schema[lat_col] != nw.Float64 or df.schema[lng_col] != nw.Float64:
        df = df.with_columns(nw.col(lat_col).cast(nw.Float64), nw.col(lng_col).cast(nw.Float64))
    return df, lat_col, lng_col, uid_col


def _single_user_entropy(df: nw.DataFrame, lat_col: str, lng_col: str, entropy_col: str) -> nw.DataFrame:
    """Return every distinct location with entropy 0, the value when one user made all the visits."""
    locations = df.select([lat_col, lng_col]).unique().sort([lat_col, lng_col])
    return locations.with_columns(nw.lit(0.0).alias(entropy_col))
