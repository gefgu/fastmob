"""Calendar periods of aware datetimes, around clock changes that repeat or skip a local time.

New York repeated 01:00-02:00 on 2024-11-03 (06:00 UTC). Santiago jumped from 00:00 to 01:00 on 2024-09-08
(04:00 UTC). Havana repeated 00:00-01:00 on 2024-11-03 (05:00 UTC).
"""

from __future__ import annotations

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import TrajDataFrame
from fastmob.measures.collective import visits_per_time_unit
from fastmob.measures.individual import home_location
from fastmob.preprocessing import calculate_modal_split, segment_by_temporal


def _arrow_backed(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with every aware datetime stored in Arrow buffers, as ``dtype_backend="pyarrow"`` reads them."""
    return frame.astype(
        {
            name: pd.ArrowDtype(pa.timestamp(dtype.unit, str(dtype.tz)))
            for name, dtype in frame.dtypes.items()
            if isinstance(dtype, pd.DatetimeTZDtype)
        }
    )


BACKENDS = {
    "pandas": lambda frame: frame,
    "pandas-arrow": _arrow_backed,
    "polars": pl.from_pandas,
    "pyarrow": lambda frame: pa.Table.from_pandas(frame, preserve_index=False),
}


@pytest.fixture(params=BACKENDS)
def convert(request):
    return BACKENDS[request.param]


def _times(zone: str, *utc: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(utc), utc=True).tz_convert(zone))


def _traj(times: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"uid": 1, "lat": 0.0, "lng": 0.0, "datetime": times})


def _column(result, name: str) -> list:
    if isinstance(result, pd.DataFrame):
        return result[name].tolist()
    return result[name].to_pylist() if isinstance(result, pa.Table) else result[name].to_list()


def _bins(result) -> list[tuple[str, int]]:
    """The result of `visits_per_time_unit` as (bin start in UTC, count) pairs."""
    starts = [pd.Timestamp(start).tz_convert("UTC").strftime("%m-%d %H:%M") for start in _column(result, "datetime")]
    return list(zip(starts, _column(result, "n_visits")))


# 01:30 and 01:50 before the clock went back, 01:10 and 01:40 after, then 02:10.
FALL_BACK = ["2024-11-03 05:30", "2024-11-03 05:50", "2024-11-03 06:10", "2024-11-03 06:40", "2024-11-03 07:10"]


def test_each_pass_through_the_repeated_hour_is_its_own_hour(convert) -> None:
    traj = convert(_traj(_times("America/New_York", *FALL_BACK)))

    assert _column(segment_by_temporal(traj, mode="hour"), "segment_id") == [0, 0, 1, 1, 2]
    assert _column(segment_by_temporal(traj, mode="day"), "segment_id") == [0] * 5
    assert _bins(visits_per_time_unit(traj, freq="1h")) == [("11-03 05:00", 2), ("11-03 06:00", 2), ("11-03 07:00", 1)]


def test_hour_bins_keep_the_zone_of_the_input(convert) -> None:
    result = visits_per_time_unit(convert(_traj(_times("America/New_York", *FALL_BACK))), freq="1h")

    starts = [pd.Timestamp(start) for start in _column(result, "datetime")]
    assert [start.strftime("%H:%M%z") for start in starts] == ["01:00-0400", "01:00-0500", "02:00-0500"]


@pytest.mark.parametrize(
    ("freq", "bins"),
    [
        # A period that holds the change starts once, at its first local time.
        ("2h", [("11-03 04:00", 4), ("11-03 07:00", 1)]),
        ("15min", [("11-03 05:30", 1), ("11-03 05:45", 1), ("11-03 06:00", 1), ("11-03 06:30", 1), ("11-03 07:00", 1)]),
        ("1d", [("11-03 04:00", 5)]),
        ("1mo", [("11-01 04:00", 5)]),
        ("1y", [("01-01 05:00", 5)]),
    ],
)
def test_periods_around_the_repeated_hour(convert, freq, bins) -> None:
    assert _bins(visits_per_time_unit(convert(_traj(_times("America/New_York", *FALL_BACK))), freq=freq)) == bins


def test_a_period_that_starts_in_the_skipped_hour_starts_after_it(convert) -> None:
    # 03:30 local on 2024-03-10, when the clock jumped from 02:00 to 03:00.
    traj = convert(_traj(_times("America/New_York", "2024-03-10 07:30")))

    assert _bins(visits_per_time_unit(traj, freq="2h")) == [("03-10 07:00", 1)]


# Saturday 23:30, Sunday 01:30 (the first hour of a day without a midnight), Sunday 17:00 and Monday 09:00.
SANTIAGO = ["2024-09-08 03:30", "2024-09-08 04:30", "2024-09-08 20:00", "2024-09-09 12:00"]


def test_a_day_whose_midnight_was_skipped(convert) -> None:
    traj = convert(_traj(_times("America/Santiago", *SANTIAGO)))

    assert _column(segment_by_temporal(traj, mode="day"), "segment_id") == [0, 1, 1, 2]
    assert _column(segment_by_temporal(traj, mode="week"), "segment_id") == [0, 0, 0, 1]
    assert _bins(visits_per_time_unit(traj, freq="1d")) == [("09-07 04:00", 1), ("09-08 04:00", 2), ("09-09 03:00", 1)]


@pytest.mark.parametrize("freq", ["1w", "W"])
def test_a_week_bin_labelled_with_a_skipped_midnight(convert, freq) -> None:
    # pandas labels a week with the Sunday that ends it, here the day without a midnight.
    traj = convert(_traj(_times("America/Santiago", *SANTIAGO)))

    assert _bins(visits_per_time_unit(traj, freq=freq)) == [("09-08 04:00", 3), ("09-15 03:00", 1)]


def test_a_midnight_that_happens_twice_starts_one_day(convert) -> None:
    # 00:30 before and after Havana's clock went back.
    traj = convert(_traj(_times("America/Havana", "2024-11-03 04:30", "2024-11-03 05:30")))

    assert _column(segment_by_temporal(traj, mode="day"), "segment_id") == [0, 0]
    assert _column(segment_by_temporal(traj, mode="hour"), "segment_id") == [0, 1]
    assert _bins(visits_per_time_unit(traj, freq="1d")) == [("11-03 04:00", 2)]
    assert _bins(visits_per_time_unit(traj, freq="1h")) == [("11-03 04:00", 1), ("11-03 05:00", 1)]
    assert _bins(visits_per_time_unit(traj, freq="1w")) == [("11-03 04:00", 2)]


@pytest.mark.parametrize("zone", ["America/New_York", "Asia/Tokyo"])
def test_months_and_years_are_those_of_the_local_calendar(convert, zone) -> None:
    # 22:00 on 31 December and 1 January 01:00, local time, whatever the UTC date is.
    local = pd.to_datetime(["2023-12-31 22:00", "2024-01-01 01:00"]).tz_localize(zone)
    traj = convert(_traj(pd.Series(local)))

    for mode in ["month", "year"]:
        assert _column(segment_by_temporal(traj, mode=mode), "segment_id") == [0, 1]
    starts = [pd.Timestamp(s).strftime("%Y-%m-%d") for s in _column(visits_per_time_unit(traj, freq="1mo"), "datetime")]
    assert starts == ["2023-12-01", "2024-01-01"]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_bins_keep_the_time_unit(unit) -> None:
    times = _times("America/New_York", *FALL_BACK).dt.as_unit(unit)

    result = visits_per_time_unit(_traj(times), freq="1h")

    assert result["datetime"].dtype == times.dtype
    assert result["n_visits"].tolist() == [2, 2, 1]


def test_times_of_arrow_backed_pandas_are_local() -> None:
    # Nights in Tokyo are afternoons in UTC: home is where the user is at 23:00 local, not at 23:00 UTC.
    local = ["2024-06-03 23:00", "2024-06-04 23:30", "2024-06-04 08:00", "2024-06-05 08:00", "2024-06-05 08:30"]
    frame = pd.DataFrame(
        {
            "uid": 1,
            "lat": [1.0, 1.0, 2.0, 2.0, 2.0],
            "lng": [1.0, 1.0, 2.0, 2.0, 2.0],
            "datetime": pd.to_datetime(local).tz_localize("Asia/Tokyo"),
        }
    )

    assert home_location(_arrow_backed(frame))[["lat", "lng"]].values.tolist() == [[1.0, 1.0]]


def test_modal_split_periods_of_arrow_backed_pandas_are_local() -> None:
    # 08:00 on Tuesday in Tokyo is still Monday in UTC.
    started = pd.to_datetime(["2024-06-04 08:00"]).tz_localize("Asia/Tokyo")
    triplegs = pd.DataFrame({"started_at": started, "mode": ["walk"]})

    result = calculate_modal_split(_arrow_backed(triplegs), freq="day")

    assert result.iloc[0].tolist()[0] == pd.Timestamp("2024-06-04")


def test_timezone_conversion_of_arrow_backed_pandas() -> None:
    frame = _traj(_times("UTC", "2024-06-03 12:00"))
    traj = TrajDataFrame(_arrow_backed(frame))

    traj.timezone_conversion("UTC", "Asia/Tokyo")

    assert pd.Timestamp(traj.df["datetime"].iloc[0]) == pd.Timestamp("2024-06-03 21:00")
