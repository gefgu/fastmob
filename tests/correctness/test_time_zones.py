"""Aware datetimes work in every time zone.

Narwhals 2.19 reads the zone of a pandas dtype only when it is made of letters and ``/``, and calls the column
``Unknown`` otherwise, so ``America/New_York`` or ``Etc/GMT+3`` raised ``TypeError``.
"""

from __future__ import annotations

from datetime import timedelta, timezone
from functools import partial
from zoneinfo import ZoneInfoNotFoundError, available_timezones

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import preprocessing, trajectory
from fastmob.measures import individual
from fastmob.utils import _local_time
from fastmob.utils._common import (
    _as_local_time,
    _as_naive_utc,
    _drop_null_datetimes,
    _timestamp_arrow,
    _with_datetime_column,
)

ZONES = sorted(available_timezones() - {"Factory", "localtime"})  # system files that are not zones to pandas
INSTANT = pd.Timestamp("2024-06-03 12:00", tz="UTC")


@pytest.mark.parametrize(
    "zone", [*ZONES, timezone(timedelta(hours=-3)), timezone(timedelta(hours=5, minutes=45))], ids=str
)
def test_shared_helpers_read_a_pandas_datetime_of_any_zone(zone) -> None:
    aware = pd.Series([INSTANT, pd.NaT], dtype="datetime64[ns, UTC]").dt.tz_convert(zone)
    df = nw.from_native(pd.DataFrame({"t": aware}), eager_only=True)

    assert isinstance(df.schema["t"], nw.Datetime)
    with pytest.warns(UserWarning, match="null datetime"):
        kept = _drop_null_datetimes(df, "t")
    assert _with_datetime_column(kept, "t").to_native()["t"].iloc[0] == INSTANT
    assert _timestamp_arrow(kept, "t", as_ms=True).to_pylist() == [INSTANT.value // 1_000_000]
    wall = _as_local_time(kept, "t").to_native()["t"].iloc[0]
    assert wall == aware.iloc[0].tz_localize(None)
    assert _as_naive_utc(kept, "t").to_native()["t"].iloc[0] == INSTANT.tz_localize(None)


# Zones Narwhals could not read, each with one it could and that kept the same clock in June 2024.
SAME_CLOCK = {
    "America/New_York": "America/Caracas",
    "America/Sao_Paulo": "America/Belem",
    "Etc/GMT+3": "America/Belem",
    "America/Los_Angeles": "America/Phoenix",
    "Asia/Ho_Chi_Minh": "Asia/Bangkok",
}


def _fixes(zone: str) -> pd.DataFrame:
    local = ["2024-06-03 08:00", "2024-06-03 08:30", "2024-06-03 09:00", "2024-06-03 23:00", "2024-06-04 09:00"]
    return pd.DataFrame(
        {
            "uid": "a",
            "datetime": pd.to_datetime(local).tz_localize(zone),
            "lat": [0.0, 0.0, 0.01, 0.02, 0.0],
            "lng": [0.0, 0.0, 0.01, 0.0, 0.0],
        }
    )


def _visits(zone: str) -> pd.DataFrame:
    fixes = _fixes(zone)
    return fixes.assign(
        location_id=[1, 1, 2, 3, 1],
        purpose=["HOME", "HOME", "WORK", "OTHER", "HOME"],
        start_timestamp=fixes["datetime"],
        end_timestamp=fixes["datetime"] + pd.Timedelta(minutes=20),
    )


def _cdr(zone: str) -> pd.DataFrame:
    fixes = _fixes(zone)
    return pd.DataFrame(
        {
            "user_id": fixes["uid"],
            "timestamp": fixes["datetime"],
            "venueId": ["home", "home", "work", "gym", "home"],
            "lat": fixes["lat"],
            "long": fixes["lng"],
        }
    )


CALLS = {
    "home_location": (_fixes, individual.home_location),
    "work_location": (_fixes, individual.work_location),
    "waiting_times": (_fixes, individual.waiting_times),
    "stay_locations": (_fixes, partial(preprocessing.stay_locations, minutes_for_a_stop=10)),
    "filter": (_fixes, preprocessing.filter),
    "simplify": (_fixes, preprocessing.simplify),
    "compress": (_fixes, preprocessing.compress),
    "segment_by_temporal": (_fixes, preprocessing.segment_by_temporal),
    "trajectory_to_trips": (_fixes, preprocessing.trajectory_to_trips),
    "interpolate": (_fixes, partial(trajectory.interpolate, sampling_rate_s=3600)),
    "smooth": (_fixes, trajectory.smooth),
    "cdr_to_visitation_df": (_cdr, preprocessing.cdr_to_visitation_df),
    "daily_motifs": (_visits, individual.daily_motifs),
}


def _clock(result) -> pd.DataFrame:
    """The result as pandas, with every aware datetime shown as its clock time."""
    frame = result.to_pandas() if isinstance(result, pl.DataFrame) else result.copy()
    frame = pd.DataFrame(getattr(frame, "df", frame))
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.DatetimeTZDtype):
            frame[column] = frame[column].dt.tz_localize(None)
    return frame.reset_index(drop=True)


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("zone", SAME_CLOCK)
def test_public_functions_accept_zones_with_underscores_digits_and_signs(zone: str, name: str) -> None:
    build, call = CALLS[name]

    result = _clock(call(build(zone)))
    expected = _clock(call(build(SAME_CLOCK[zone])))

    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def _without_a_zone_database(name):
    raise ZoneInfoNotFoundError(name)


def test_a_named_zone_that_cannot_be_loaded_warns(monkeypatch) -> None:
    monkeypatch.setattr(_local_time, "ZoneInfo", _without_a_zone_database)
    df = nw.from_native(pl.DataFrame({"t": [INSTANT]}).with_columns(pl.col("t").dt.convert_time_zone("Europe/Paris")))

    with pytest.warns(UserWarning, match="'Europe/Paris' cannot be loaded"):
        assert _local_time._zone_of(df, "t") is None


@pytest.mark.parametrize("name", ["+03:00", "-03:30", "UTC"])
def test_a_fixed_offset_needs_no_zone_database(monkeypatch, recwarn, name) -> None:
    monkeypatch.setattr(_local_time, "ZoneInfo", _without_a_zone_database)
    times = pa.array([0], pa.timestamp("us", tz=name))
    df = nw.from_native(pa.table({"t": times}), eager_only=True)

    assert _local_time._zone_of(df, "t") is None
    assert not recwarn
