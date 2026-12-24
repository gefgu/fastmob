from __future__ import annotations

import re
from importlib import import_module
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

from fastmob.utils._common import _as_local_time, _parsed_datetimes
from fastmob.utils._local_time import (
    _epoch_us,
    _instants_of_period_starts,
    _moved_to,
    _truncate_to_period,
    _zone_of,
)

from ._visit_rows import _visit_rows

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.trajectory_dataframe import TrajDataFrame

_FREQ_RE = re.compile(r"^\s*(?P<count>\d+)?\s*(?P<unit>[A-Za-z]+)\s*$")
_CASE_SENSITIVE_ALIASES = {
    "MS": "mo",  # pandas month-start = Narwhals month truncation
}

_FREQ_UNIT_ALIASES = {
    "ns": "ns",
    "nanosecond": "ns",
    "nanoseconds": "ns",
    "us": "us",
    "microsecond": "us",
    "microseconds": "us",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "t": "m",
    "m": "m",
    "min": "m",
    "mins": "m",
    "minute": "m",
    "minutes": "m",
    "h": "h",
    "hour": "h",
    "hours": "h",
    "d": "d",
    "day": "d",
    "days": "d",
    "mo": "mo",
    "month": "mo",
    "months": "mo",
    "q": "q",
    "quarter": "q",
    "quarters": "q",
    "y": "y",
    "year": "y",
    "years": "y",
}


def _normalize_frequency_for_narwhals(freq: str) -> str | None:
    """Translate a pandas offset alias into a Narwhals duration string.

    1. Split the alias into a count (1 when absent) and a unit.
    2. Look the unit up, keeping pandas' case rules: ``"MS"`` is a month, and of the other upper-case spellings
       only ``D``, ``H``, ``S`` and ``T`` are read.

    Parameters
    ----------
    freq : str
        Offset alias such as ``"15min"``.

    Returns
    -------
    str or None
        The duration, or None when Narwhals cannot truncate to it (the caller then resamples with pandas).

    Examples
    --------
    >>> _normalize_frequency_for_narwhals("15min"), _normalize_frequency_for_narwhals("H")
    ('15m', '1h')
    >>> _normalize_frequency_for_narwhals("1W") is None
    True
    """
    match = _FREQ_RE.match(freq)
    if match is None:
        return None

    count = match.group("count") or "1"
    if int(count) <= 0:
        return None

    unit = match.group("unit")
    if unit in _CASE_SENSITIVE_ALIASES:
        return f"{count}{_CASE_SENSITIVE_ALIASES[unit]}"
    if any(char.isupper() for char in unit) and unit not in {"D", "H", "S", "T"}:
        return None
    normalized_unit = _FREQ_UNIT_ALIASES.get(unit.lower())
    if normalized_unit is None:
        return None
    return f"{count}{normalized_unit}"


def _resample_with_pandas(df: nw.DataFrame, datetime_col: str, freq: str) -> nw.DataFrame:
    """Count rows per ``freq`` bin with pandas, for offsets Narwhals cannot truncate to (such as ``"1W"``).

    1. Convert the datetime column to pandas and resample it. Aware datetimes are binned by their local clock
       readings: resampling them raises when the clock jumps over a midnight. Without rows, pandas only checks
       ``freq``: resampling an empty column raises.
    2. Drop the empty bins.
    3. Rebuild the result in the backend of ``df``, sorted by time, and place the bin labels back in the zone.

    Parameters
    ----------
    df : narwhals.DataFrame
        Visit rows.
    datetime_col : str
        Name of the datetime column.
    freq : str
        Pandas offset alias.

    Returns
    -------
    narwhals.DataFrame
        Columns ``[datetime_col, "n_visits"]``.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"datetime": pd.to_datetime(["2020-01-01", "2020-01-02"])}), eager_only=True)
    >>> _resample_with_pandas(df, "datetime", "1W").get_column("n_visits").to_list()
    [2]
    """
    if len(df) == 0:
        import_module("pandas").tseries.frequencies.to_offset(freq)  # raises for an unknown alias
        return df.select(datetime_col).with_columns(nw.lit(0, nw.Int64).alias("n_visits"))
    backend = df.implementation
    zone = _zone_of(df, datetime_col)
    wall = df.select(datetime_col) if zone is None else _as_local_time(df.select(datetime_col), datetime_col)
    # Converted as a column: a PyArrow table would give the values back the time zone noted in its pandas metadata.
    pd_df = wall.get_column(datetime_col).to_pandas().to_frame()
    # The axis is named here because pandas loses the name of a pyarrow-backed datetime column when it resamples.
    resampled = pd_df.resample(freq, on=datetime_col).size().rename_axis(datetime_col).reset_index(name="n_visits")
    resampled = resampled[resampled["n_visits"] > 0]
    result = nw.from_dict(
        {
            datetime_col: resampled[datetime_col].tolist(),
            "n_visits": resampled["n_visits"].tolist(),
        },
        backend=backend,
    ).sort(datetime_col)
    if zone is None:
        return result
    instants = _instants_of_period_starts(zone, _epoch_us(result, datetime_col), None)
    # Any aware value gives the labels the zone and time unit of the input.
    anchors = df.select(datetime_col).filter(~nw.col(datetime_col).is_null())
    labels = _moved_to(anchors[np.zeros(len(result), dtype=np.int64)], datetime_col, instants)
    return result.with_columns(labels.get_column(datetime_col))


def visits_per_time_unit(
    traj: IntoDataFrame | TrajDataFrame,
    time_unit: str | None = None,
    *,
    freq: str = "1h",
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the number of trajectory points per time unit across all users.

    Groups all trajectory records by time bins of width ``freq`` and counts
    the number of records (visits) in each bin.  The result covers only bins
    that contain at least one record.

    The ``freq`` parameter follows pandas offset alias syntax (e.g. ``"1h"``,
    ``"1D"``, ``"15min"``).  Results are returned using the same dataframe
    backend as the input.

    1. Keep the rows with a datetime and a position; rows with a missing (null or NaN) coordinate are skipped, with
       a warning.
    2. Truncate each datetime to the start of its bin and count the rows per bin.
    3. For a ``freq`` that Narwhals cannot truncate to (for example ``"1W"``), resample with pandas instead,
       which must then be installed.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory dataframe; any Narwhals-compatible eager backend (pandas,
        polars, …).  Must have datetime, latitude, and longitude columns.
    time_unit : str or None, optional
        Alias for ``freq``, kept for compatibility with scikit-mobility.  When provided, overrides
        ``freq``.
    freq : str, optional
        Pandas-compatible offset alias for the time bin width.  Default: ``"1h"``.
    datetime_col : str or None, optional
        Explicit datetime column name.  Auto-detected when None.
    lat_col : str or None, optional
        Explicit latitude column name.  Auto-detected when None.
    lng_col : str or None, optional
        Explicit longitude column name.  Auto-detected when None.
    uid_col : str or None, optional
        Accepted for consistency with the other measures; the counts are over all users.

    Returns
    -------
    dataframe
        One row per non-empty time bin with columns
        ``[datetime_col, "n_visits"]``, sorted chronologically.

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
    >>> from fastmob import visits_per_time_unit
    >>> result = visits_per_time_unit(df)
    >>> print(result.head().to_string(index=False))
                     datetime  n_visits
    2008-06-21 17:00:00+00:00         1
    2008-06-22 01:00:00+00:00         1
    2008-06-22 05:00:00+00:00         1
    2008-06-22 17:00:00+00:00         1
    2008-06-22 18:00:00+00:00         1

    References
    ----------
    - [PRS2016] Pappalardo, L., Rinzivillo, S. & Simini, F. (2016) Human Mobility Modelling: exploration and preferential return meet the gravity model. Procedia Computer Science 83, 934-939, http://dx.doi.org/10.1016/j.procs.2016.04.188
    """
    if time_unit is not None:
        freq = time_unit

    df, datetime_col, *_ = _visit_rows(
        traj, datetime_col=datetime_col, lat_col=lat_col, lng_col=lng_col, keep_uid=False
    )
    df = df.select(datetime_col)

    normalized_freq = _normalize_frequency_for_narwhals(freq)
    if normalized_freq is None:
        return _resample_with_pandas(df, datetime_col, freq).to_native()

    return (
        _truncate_to_period(_parsed_datetimes(df, datetime_col), datetime_col, normalized_freq)
        .group_by(datetime_col)
        .agg(nw.len().alias("n_visits"))
        .sort(datetime_col)
        .to_native()
    )
