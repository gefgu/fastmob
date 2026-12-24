"""Local clock times of aware datetimes, for data that crosses a clock change (daylight saving time).

Elapsed time and order follow instants; calendar days and times of day follow the local clock. While a zone's offset
does not change, arithmetic on the clock readings is the same as on instants, so it is enough to drop the zone
(`fastmob.utils._common._as_local_time`). The helpers here are for the data whose offset does change.
"""

from __future__ import annotations

import re
from datetime import datetime, tzinfo
from typing import Literal, NamedTuple
from zoneinfo import ZoneInfo

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob.constants import NULL_I64, SECONDS_PER_DAY
from fastmob.utils._common import _arrow_series, _as_arrow, _as_local_time, _parsed_datetimes, _warn_user

_US_PER_SECOND = 1_000_000
# Zone names that hold their whole offset: "+03:00", "-0330", "UTC", "UTC+03:00".
_FIXED_OFFSET = re.compile(r"(?:UTC|GMT|Z)?(?:[+-]\d{1,2}(?::?\d{2}){0,2})?")
# Endings of the truncation units that last a day or longer ("1d", "1w", "1mo", "1q", "1y").
_CALENDAR_UNITS = ("d", "w", "mo", "q", "y")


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


def _epoch_us(df: nw.DataFrame, column: str, unit: Literal["us", "ns"] = "us") -> np.ndarray:
    """Return a datetime column as Unix microseconds (or nanoseconds, with ``unit``), nulls as ``NULL_I64``.

    An aware column gives instants, a naive one its clock readings.
    """
    epochs = nw.col(column).dt.timestamp(unit).fill_null(NULL_I64).cast(nw.Int64)
    return np.asarray(_as_arrow(df.select(epochs).get_column(column)), dtype=np.int64)


def _zone_of(df: nw.DataFrame, column: str) -> tzinfo | None:
    """Return the time zone object of an aware column; None for a naive one or a fixed offset.

    Warns when a named zone cannot be loaded, and returns None for it too.
    """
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
    except (KeyError, ValueError):
        # A fixed offset such as "+03:00" never changes, so it needs no zone. A name that should load is different.
        if _FIXED_OFFSET.fullmatch(name) is None:
            _warn_user(
                f"The time zone {name!r} cannot be loaded, so its offset is taken as constant and daylight saving "
                "changes are ignored. Install a time zone database (for example the tzdata package)."
            )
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
    first = first_us // _US_PER_SECOND - SECONDS_PER_DAY
    last = last_us // _US_PER_SECOND + 2 * SECONDS_PER_DAY
    offsets = [_offset_us(zone, first)]
    changes = []
    for sample in range(first + SECONDS_PER_DAY, last, SECONDS_PER_DAY):
        offset = _offset_us(zone, sample)
        if offset == offsets[-1]:
            continue
        before, after = sample - SECONDS_PER_DAY, sample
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


def _first_instants_reading(clock: _LocalClock, readings: np.ndarray) -> np.ndarray:
    """Return the first instant at which the local clock shows each reading, or a later one when it skips it.

    Parameters
    ----------
    clock : _LocalClock
        Offsets of the zone around the readings.
    readings : numpy.ndarray
        ``int64`` clock readings, in microseconds, without nulls.

    Returns
    -------
    numpy.ndarray
        ``int64`` instants in Unix microseconds.

    Examples
    --------
    >>> from zoneinfo import ZoneInfo
    >>> clock = _clock_of_zone(ZoneInfo("America/Santiago"), 1_725_700_000_000_000, 1_725_900_000_000_000)
    >>> midnight = np.array([1_725_753_600_000_000])  # 2024-09-08 00:00, which the clock jumps over
    >>> _first_instants_reading(clock, midnight).astype("datetime64[us]").astype(str).tolist()
    ['2024-09-08T04:00:00.000000']
    """
    first = np.full(len(readings), np.iinfo(np.int64).max)
    lows = np.concatenate([[np.iinfo(np.int64).min], clock.changes])
    highs = np.concatenate([clock.changes, [np.iinfo(np.int64).max]])
    for low, high, offset in zip(lows, highs, clock.offsets):
        candidates = np.maximum(readings - offset, low)
        first = np.where(candidates < high, np.minimum(first, candidates), first)
    return first


def _instants_of_period_starts(zone: tzinfo, starts: np.ndarray, offsets: np.ndarray | None) -> np.ndarray:
    """Return the instants at which calendar periods start in ``zone``.

    A period of a day or longer starts the first time the clock shows its start (midnight can happen twice), or
    when the clock jumps over it. A shorter period happens once for each time the clock shows it, so the repeated
    hour of a clock that was turned back gives two periods.

    Parameters
    ----------
    zone : datetime.tzinfo
        Zone of the clock.
    starts : numpy.ndarray
        ``int64`` clock readings at which the periods start, in microseconds, without nulls.
    offsets : numpy.ndarray or None
        For periods shorter than a day, the offset in force at the value of each period, in microseconds; None for
        periods of a day or longer.

    Returns
    -------
    numpy.ndarray
        ``int64`` instants in Unix microseconds.

    Examples
    --------
    >>> from zoneinfo import ZoneInfo
    >>> one_am = np.array([1_730_595_600_000_000] * 2)  # 2024-11-03 01:00, which New York shows twice
    >>> offsets = np.array([-4, -5]) * 3_600_000_000
    >>> starts = _instants_of_period_starts(ZoneInfo("America/New_York"), one_am, offsets)
    >>> starts.astype("datetime64[us]").astype(str).tolist()
    ['2024-11-03T05:00:00.000000', '2024-11-03T06:00:00.000000']
    """
    if len(starts) == 0:
        return starts
    clock = _clock_of_zone(zone, int(starts.min()), int(starts.max()))
    if clock is None:
        return starts - _offset_us(zone, int(starts.min()) // _US_PER_SECOND)
    first = _first_instants_reading(clock, starts)
    if offsets is None:
        return first
    same_offset = starts - offsets
    return np.where(clock.offset(same_offset) == offsets, same_offset, first)


def _moved_to(df: nw.DataFrame, column: str, instants_us: np.ndarray) -> nw.DataFrame:
    """Replace each value of an aware column by an instant (``NULL_I64`` for null), keeping the column's type.

    Adds the difference to the column, so the zone object and the time unit stay those of the input in every backend.
    The column must hold a value wherever ``instants_us`` does.
    """
    unit = df.schema[column].time_unit
    if unit == "ns":
        current, target, per_unit = _epoch_us(df, column, "ns"), instants_us * 1000, 1
    else:
        current, target = _epoch_us(df, column), instants_us
        per_unit = {"us": 1, "ms": 1000, "s": _US_PER_SECOND}[unit]
    missing = (current == NULL_I64) | (instants_us == NULL_I64)
    shift = np.where(missing, 0, target - current) // per_unit
    series = _arrow_series(df, "__shift__", pa.array(shift, type=pa.duration(unit), mask=missing))
    return df.with_columns((df.get_column(column) + series).alias(column))


def _truncate_to_period(df: nw.DataFrame, column: str, unit: str) -> nw.DataFrame:
    """Truncate a datetime column to the start of its ``unit`` period on the local clock.

    ``dt.truncate`` of an aware column raises in pandas and PyArrow when the start is a clock time that happens twice
    or not at all, so the clock readings are truncated and then placed in the zone (see `_instants_of_period_starts`).

    Parameters
    ----------
    df : narwhals.DataFrame
        Dataframe holding the column, already typed as a datetime.
    column : str
        Datetime column.
    unit : str
        Narwhals duration such as ``"1h"`` or ``"1d"``.

    Returns
    -------
    narwhals.DataFrame
        ``df`` with the column truncated, in the same type.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> times = pd.to_datetime(["2024-09-08 12:00"]).tz_localize("America/Santiago")
    >>> df = nw.from_native(pd.DataFrame({"t": times}), eager_only=True)
    >>> str(_truncate_to_period(df, "t", "1d").to_native()["t"].iloc[0])
    '2024-09-08 01:00:00-03:00'
    """
    zone = _zone_of(df, column)
    if zone is None:  # naive, or a fixed offset
        return df.with_columns(nw.col(column).dt.truncate(unit))
    wall = _as_local_time(df.select(column), column)
    starts = _epoch_us(wall.with_columns(nw.col(column).dt.truncate(unit)), column)
    instants = _epoch_us(df, column)
    known = instants != NULL_I64
    offsets = None if unit.endswith(_CALENDAR_UNITS) else (_epoch_us(wall, column) - instants)[known]
    period_starts = np.full(len(instants), NULL_I64)
    period_starts[known] = _instants_of_period_starts(zone, starts[known], offsets)
    return _moved_to(df, column, period_starts)
