"""Local clock times of aware datetimes, for data that crosses a clock change (daylight saving time).

Elapsed time and order follow instants; calendar days and times of day follow the local clock. While a zone's offset
does not change, arithmetic on the clock readings is the same as on instants, so it is enough to drop the zone
(`fastmob.utils._common._as_local_time`). The helpers here are for the data whose offset does change.
"""

from __future__ import annotations

from datetime import datetime, tzinfo
from typing import NamedTuple
from zoneinfo import ZoneInfo

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob.constants import NULL_I64
from fastmob.utils._common import _arrow_series, _as_arrow, _as_local_time, _parsed_datetimes

_SECONDS_PER_DAY = 86_400
_US_PER_SECOND = 1_000_000


class _LocalClock(NamedTuple):
    """The offset of a time zone over a span of time.

    Attributes
    ----------
    changes : numpy.ndarray
        ``int64`` instants, in Unix microseconds, at which the offset changes, in ascending order.
    offsets : numpy.ndarray
        ``int64`` local minus UTC, in microseconds: before the first change, then from each change on.
    """

    changes: np.ndarray
    offsets: np.ndarray

    def segment(self, instants: np.ndarray) -> np.ndarray:
        """Return the number of changes at or before each instant."""
        return np.searchsorted(self.changes, instants, side="right")

    def offset(self, instants: np.ndarray) -> np.ndarray:
        """Return the offset in force at each instant."""
        return self.offsets[self.segment(instants)]


def _epoch_us(df: nw.DataFrame, column: str) -> np.ndarray:
    """Return a datetime column as Unix microseconds, nulls as ``NULL_I64``.

    An aware column gives instants, a naive one its clock readings.
    """
    microseconds = nw.col(column).dt.timestamp("us").fill_null(NULL_I64).cast(nw.Int64)
    return np.asarray(_as_arrow(df.select(microseconds).get_column(column)), dtype=np.int64)


def _zone_of(df: nw.DataFrame, column: str) -> tzinfo | None:
    """Return the time zone object of an aware column; None for a naive one or a zone without a name we know."""
    name = getattr(df.schema[column], "time_zone", None)
    if name is None:
        return None
    if df.implementation.is_pandas_like():
        # The dtype holds the zone itself, which also covers pytz and dateutil zones without an IANA name.
        zone = getattr(df.get_column(column).to_native().dtype, "tz", None)
        if zone is not None:
            return zone
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError):  # a fixed offset such as "+03:00", which never changes
        return None


def _offset_us(zone: tzinfo, seconds: int) -> int:
    """Return the zone's offset at a Unix time, in microseconds."""
    return int(datetime.fromtimestamp(seconds, zone).utcoffset().total_seconds()) * _US_PER_SECOND


def _clock_of_zone(zone: tzinfo, first_us: int, last_us: int) -> _LocalClock | None:
    """Return the offsets of ``zone`` from ``first_us`` to ``last_us``, or None when they never change.

    Samples one instant per day and then searches each day with a change for the second it happens.

    >>> from zoneinfo import ZoneInfo
    >>> clock = _clock_of_zone(ZoneInfo("America/New_York"), 1_709_000_000_000_000, 1_711_000_000_000_000)
    >>> (clock.offsets // 3_600_000_000).tolist()
    [-5, -4]
    >>> _clock_of_zone(ZoneInfo("UTC"), 0, 10**15) is None
    True
    """
    first = first_us // _US_PER_SECOND - _SECONDS_PER_DAY
    last = last_us // _US_PER_SECOND + 2 * _SECONDS_PER_DAY
    offsets = [_offset_us(zone, first)]
    changes = []
    for sample in range(first + _SECONDS_PER_DAY, last, _SECONDS_PER_DAY):
        offset = _offset_us(zone, sample)
        if offset == offsets[-1]:
            continue
        before, after = sample - _SECONDS_PER_DAY, sample
        while after - before > 1:
            middle = (before + after) // 2
            before, after = (middle, after) if _offset_us(zone, middle) == offsets[-1] else (before, middle)
        changes.append(after * _US_PER_SECOND)
        offsets.append(offset)
    if not changes:
        return None
    return _LocalClock(np.array(changes, dtype=np.int64), np.array(offsets, dtype=np.int64))


def _local_clock(df: nw.DataFrame, *columns: str) -> _LocalClock | None:
    """Return the clock of aware datetime columns, when it changes within the values they hold.

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the columns, already typed as datetimes.
    *columns : str
        Datetime columns. The zone is that of the first one.

    Returns
    -------
    _LocalClock or None
        None when a column is naive or the offset is the same throughout, so clock readings can be used directly.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> times = pd.to_datetime(["2024-01-01", "2024-06-01"]).tz_localize("Europe/Paris")
    >>> df = nw.from_native(pd.DataFrame({"t": times}), eager_only=True)
    >>> len(_local_clock(df, "t").changes)
    1
    """
    if any(getattr(df.schema[column], "time_zone", None) is None for column in columns):
        return None
    zone = _zone_of(df, columns[0])
    if zone is None:
        return None
    values = np.concatenate([_epoch_us(df, column) for column in columns])
    values = values[values != NULL_I64]
    if len(values) == 0:
        return None
    return _clock_of_zone(zone, int(values.min()), int(values.max()))


def _timestamp_series(df: nw.DataFrame, name: str, microseconds: np.ndarray) -> nw.Series:
    """Wrap Unix microseconds (``NULL_I64`` for null) as a naive datetime series of ``df``'s backend."""
    array = pa.array(microseconds, type=pa.timestamp("us"), mask=microseconds == NULL_I64)
    return _arrow_series(df, name, array)


def _split_at_clock_changes(df: nw.DataFrame, start_col: str, end_col: str) -> nw.DataFrame:
    """Replace two datetime columns by local clock readings whose differences are elapsed time.

    1. Parse the columns. Without a clock change in their span (or without time zones), only drop the zones.
    2. Otherwise give each stay that goes through a change one row per side of it, the other columns repeated: the
       rows before the change end a microsecond before it, so together they cover the clock times that happened.

    Parameters
    ----------
    df : narwhals.DataFrame
        One row per stay.
    start_col : str
        Stay start column.
    end_col : str
        Stay end column; nulls stay null.

    Returns
    -------
    narwhals.DataFrame
        ``df`` with naive local datetimes, the added rows at the end.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> times = pd.to_datetime(["2024-11-03 05:50", "2024-11-03 06:10"], utc=True).tz_convert("America/New_York")
    >>> df = nw.from_native(pd.DataFrame({"s": times[:1], "e": times[1:]}), eager_only=True)
    >>> pieces = _split_at_clock_changes(df, "s", "e").to_native()
    >>> pieces["s"].dt.strftime("%H:%M").tolist(), pieces["e"].dt.strftime("%H:%M").tolist()
    (['01:50', '01:00'], ['01:59', '01:10'])
    """
    df = _parsed_datetimes(df, start_col, end_col)
    clock = _local_clock(df, start_col, end_col)
    if clock is None:
        return _as_local_time(df, start_col, end_col)

    starts, ends = _epoch_us(df, start_col), _epoch_us(df, end_col)
    has_start, has_end = starts != NULL_I64, ends != NULL_I64
    local_starts = np.where(has_start, starts + clock.offset(starts), NULL_I64)
    local_ends = np.where(has_end, ends + clock.offset(ends), NULL_I64)
    # A stay that ends before it starts keeps its (negative) length.
    reversed_stay = has_start & has_end & (ends < starts)
    local_ends[reversed_stay] = local_starts[reversed_stay] + (ends - starts)[reversed_stay]

    split = has_start & has_end & (clock.segment(ends) > clock.segment(starts))
    rows, piece_starts, piece_ends = [], [], []
    for row in np.flatnonzero(split):
        cuts = clock.changes[clock.segment(starts[row]) : clock.segment(ends[row])]
        firsts = np.concatenate([[starts[row]], cuts])
        lasts = np.concatenate([cuts - 1, [ends[row]]])
        offsets = clock.offset(firsts)
        local_starts[row], local_ends[row] = firsts[0] + offsets[0], lasts[0] + offsets[0]
        rows.extend([row] * len(cuts))
        piece_starts.extend(firsts[1:] + offsets[1:])
        piece_ends.extend(lasts[1:] + offsets[1:])

    if rows:
        df = df[np.concatenate([np.arange(len(df)), np.array(rows)])]
        local_starts = np.concatenate([local_starts, np.array(piece_starts, dtype=np.int64)])
        local_ends = np.concatenate([local_ends, np.array(piece_ends, dtype=np.int64)])
    return df.with_columns(
        _timestamp_series(df, start_col, local_starts),
        _timestamp_series(df, end_col, local_ends),
    )


def _offsets_at(df: nw.DataFrame, column: str, instants_us: np.ndarray) -> np.ndarray:
    """Return the offset of an aware column's zone at each instant, in microseconds; zeros for a naive column.

    ``instants_us`` must lie within the column's span.
    """
    if getattr(df.schema[column], "time_zone", None) is None:
        return np.zeros(len(instants_us), dtype=np.int64)
    clock = _local_clock(df, column)
    if clock is not None:
        return clock.offset(instants_us)
    first = df.head(1)
    offset = _epoch_us(_as_local_time(first, column), column) - _epoch_us(first, column)
    return np.full(len(instants_us), offset[0], dtype=np.int64)
