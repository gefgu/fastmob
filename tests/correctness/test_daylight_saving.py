"""Elapsed time and order follow the instants across a clock change; days and hours follow the local clock.

New York clocks went forward on 2024-03-10 (07:00 UTC, 02:00 -> 03:00) and back on 2024-11-03 (06:00 UTC,
02:00 -> 01:00).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob._core import expand_5min_trajectory_with_imputation_batch_indexed
from fastmob.core import Locations, Staypoints
from fastmob.measures.collective import build_stvd, mean_area_volume
from fastmob.measures.individual import (
    daily_activity_distribution,
    daily_motifs,
    intermittance_and_degree_of_return,
)
from fastmob.measures.individual.mobility_profiling import _impute_across_clock_changes
from fastmob.preprocessing import cdr_to_trips_df, cdr_to_visitation_df
from fastmob.social import temporal_graph_from_staypoints
from fastmob.utils._local_time import _LocalClock

ZONE = "America/New_York"
BACKENDS = {
    "pandas": lambda frame: frame,
    "polars": pl.from_pandas,
    "pyarrow": lambda frame: pa.Table.from_pandas(frame, preserve_index=False),
}


def _local(*utc: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(utc), utc=True).tz_convert(ZONE))


def _pandas(result) -> pd.DataFrame:
    return result if isinstance(result, pd.DataFrame) else result.to_pandas()


@pytest.fixture(params=BACKENDS)
def convert(request):
    return BACKENDS[request.param]


def _cdr(times: list[str]) -> pd.DataFrame:
    venues = ["home", "work", "home"]
    degrees = [0.0 if venue == "home" else 0.01 for venue in venues]
    return pd.DataFrame(
        {"user_id": "u", "timestamp": _local(*times), "venueId": venues, "lat": degrees, "long": degrees}
    )


@pytest.mark.parametrize(
    "times",
    [
        ["2024-03-10 06:50", "2024-03-10 07:10", "2024-03-10 09:00"],
        ["2024-11-03 05:50", "2024-11-03 06:10", "2024-11-03 08:00"],
    ],
    ids=["spring forward", "fall back"],
)
def test_cdr_durations_are_elapsed_time(convert, times) -> None:
    # 20 and 110 real minutes between records; the first gap holds the clock change.
    visits = cdr_to_visitation_df(convert(_cdr(times)))
    stays = _pandas(visits)

    assert stays["duration_minutes"].round(2).tolist()[:2] == [17.74, 107.74]
    # The timestamps are naive UTC; `date` and `day_of_week` are those of the local calendar.
    assert stays["start_timestamp"].tolist() == [pd.Timestamp(time) for time in times]
    assert stays["date"].tolist() == [pd.Timestamp(times[0][:10])] * 3
    assert stays["day_of_week"].tolist() == ["sunday"] * 3

    trips = _pandas(cdr_to_trips_df(visits))
    assert trips["duration_minutes"].round(2).tolist() == [2.26, 2.26]
    assert trips["end_timestamp"].tolist() == [pd.Timestamp(time) for time in times[1:]]


def test_cdr_days_are_local_ones(convert) -> None:
    # 01:00 UTC on 3 June is 21:00 on Sunday 2 June in New York.
    visits = _pandas(cdr_to_visitation_df(convert(_cdr(["2024-06-03 01:00", "2024-06-03 02:00", "2024-06-03 03:00"]))))

    assert visits["date"].tolist() == [pd.Timestamp("2024-06-02")] * 3
    assert visits["day_of_week"].tolist() == ["sunday"] * 3


def test_cdr_trips_of_aware_visits_use_local_days(convert) -> None:
    visits = pd.DataFrame(
        {
            "user_id": "u",
            "area": ["home", "work"],
            "lat": [0.0, 0.01],
            "lon": [0.0, 0.01],
            "start_timestamp": _local("2024-11-03 03:00", "2024-11-03 06:30"),
            "end_timestamp": _local("2024-11-03 05:50", "2024-11-03 07:00"),
            "purpose": "UNKNOWN",
        }
    )

    trips = _pandas(cdr_to_trips_df(convert(visits)))

    # The gap is 40 real minutes (the wall clocks read 01:50 and 01:30), longer than the 2.26 minute trip.
    assert trips["duration_minutes"].round(2).tolist() == [2.26]
    assert trips["end_timestamp"].tolist() == [pd.Timestamp("2024-11-03 06:30")]
    assert trips["date"].tolist() == [pd.Timestamp("2024-11-03")]


def _stays(starts: list[str], ends: list[str], areas=None, users=None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": users or ["u"] * len(starts),
            "area": areas or ["bar"] * len(starts),
            "start_timestamp": _local(*starts),
            "end_timestamp": _local(*ends),
        }
    )


@pytest.mark.parametrize(
    ("start", "end", "bins"),
    [
        ("2024-11-03 05:50", "2024-11-03 06:10", ["01:00", "01:10", "01:50"]),
        ("2024-03-10 06:50", "2024-03-10 07:10", ["01:50", "03:00", "03:10"]),
        ("2024-03-10 06:50", "2024-03-10 07:00", ["01:50", "03:00"]),
        ("2024-06-03 05:50", "2024-06-03 06:10", ["01:50", "02:00", "02:10"]),
    ],
    ids=["fall back", "spring forward", "ending at the change", "no change"],
)
def test_mean_area_volume_bins_are_the_local_times_that_passed(convert, start, end, bins) -> None:
    result = _pandas(mean_area_volume(convert(_stays([start], [end]))))

    assert result["time_bin"].tolist() == bins
    assert result["mean_volume"].tolist() == pytest.approx([1 / 7] * len(bins))


def test_mean_area_volume_keeps_stays_that_do_not_cross_a_change(convert) -> None:
    # One stay across the change, one far from it, and one that ends before it starts.
    stays = _stays(
        ["2024-11-03 05:50", "2024-11-05 12:00", "2024-11-03 09:00"],
        ["2024-11-03 06:10", "2024-11-05 12:10", "2024-11-03 08:00"],
        areas=["bar", "gym", "pub"],
    )

    result = _pandas(mean_area_volume(convert(stays)))

    assert list(zip(result["area"], result["time_bin"])) == [
        ("bar", "01:00"),
        ("bar", "01:10"),
        ("bar", "01:50"),
        ("gym", "07:00"),
        ("gym", "07:10"),
    ]


def test_build_stvd_bins_across_a_change(convert) -> None:
    frame = pd.DataFrame(
        {
            "uid": ["u"],
            "lat": [0.0],
            "lng": [0.0],
            "started_at": _local("2024-11-03 05:50"),
            "finished_at": _local("2024-11-03 06:10"),
            "location_id": [1],
        }
    )
    locations = Locations(
        convert(pd.DataFrame({"location_id": [1], "center_lat": [0.0], "center_lng": [0.0]})), scope="global"
    )

    result = _pandas(build_stvd(Staypoints(convert(frame)), locations))

    assert result["time_bin"].tolist() == ["01:00", "01:10", "01:50"]


def _contacts(users: list[str], starts: list[str], ends: list[str], convert) -> list[list[tuple[str, str]]]:
    frame = pd.DataFrame(
        {
            "uid": users,
            "location_id": "park",
            "lat": 0.0,
            "lng": 0.0,
            "started_at": _local(*starts),
            "finished_at": _local(*ends),
        }
    )
    places = Locations(
        pd.DataFrame({"location_id": ["park"], "center_lat": [0.0], "center_lng": [0.0]}), scope="global"
    )
    graph = temporal_graph_from_staypoints(Staypoints(convert(frame)), places)
    days = []
    for index in range(graph.time_steps):
        event = graph.event(index)
        sources, targets = (graph.node_ids.take(edges).to_pylist() for edges in (event.edge_from, event.edge_to))
        days.append(list(zip(sources, targets)))
    return days


@pytest.mark.parametrize(
    ("starts", "ends", "met"),
    [
        # 01:50-01:10 and 01:55-01:10 on the wall clock, 15 real minutes together.
        (["2024-11-03 05:50", "2024-11-03 05:55"], ["2024-11-03 06:10", "2024-11-03 06:10"], True),
        # The same wall times, 01:00-01:30, in the two passes through that hour: never together.
        (["2024-11-03 05:00", "2024-11-03 06:00"], ["2024-11-03 05:30", "2024-11-03 06:30"], False),
        # 2 real minutes together, which read as 62 on the wall clock.
        (["2024-03-10 06:00", "2024-03-10 06:59"], ["2024-03-10 07:01", "2024-03-10 08:00"], False),
        # Together in the last hour of the 25-hour day, and over its whole length.
        (["2024-11-04 04:10", "2024-11-04 04:20"], ["2024-11-04 04:50", "2024-11-04 04:55"], True),
        (["2024-11-03 04:00", "2024-11-04 04:30"], ["2024-11-04 05:00", "2024-11-04 04:59"], True),
    ],
    ids=["across fall back", "two passes through one hour", "across spring forward", "25th hour", "whole long day"],
)
def test_recast_contacts_are_overlaps_in_time(convert, starts, ends, met) -> None:
    days = _contacts(["ann", "bob"], starts, ends, convert)

    assert any(("ann", "bob") in day for day in days) is met


def test_recast_days_are_local_ones(convert) -> None:
    # Two contacts, at 23:30 on Saturday 2 November and at 23:30 on Sunday 3 November, the 25-hour day.
    days = _contacts(
        ["ann", "bob", "ann", "bob"],
        ["2024-11-03 03:30", "2024-11-03 03:30", "2024-11-04 04:30", "2024-11-04 04:30"],
        ["2024-11-03 03:50", "2024-11-03 03:50", "2024-11-04 04:50", "2024-11-04 04:50"],
        convert,
    )

    assert days == [[("ann", "bob")], [("ann", "bob")]]


def _visits(starts: list[str], ends: list[str], location_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": "u",
            "location_id": location_ids,
            "start_timestamp": _local(*starts),
            "end_timestamp": _local(*ends),
        }
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [("2024-11-03 05:50", "2024-11-03 06:10"), ("2024-03-10 06:50", "2024-03-10 07:10")],
    ids=["fall back", "spring forward"],
)
@pytest.mark.parametrize("impute_gaps", [False, True])
def test_profiling_slices_the_time_that_passed(convert, start, end, impute_gaps) -> None:
    visits = _visits([start], [end], ["a"])

    result = _pandas(
        intermittance_and_degree_of_return(convert(visits), cold_start_strategy="none", impute_gaps=impute_gaps)
    )

    # 20 minutes are five 5-minute slices: one exploration followed by four returns.
    assert result["mean_exploration"].tolist() == [1.0]
    assert result["mean_return"].tolist() == [4.0]


def test_profiling_does_not_fill_the_hour_that_does_not_exist(convert) -> None:
    # "x" at 00:00 and "home" at 05:00 on the clock, 4 real hours apart: hours 3 and 4 are filled with "home".
    times = ["2024-03-10 05:00", "2024-03-10 09:00"]
    visits = _visits(times, times, ["x", "home"])

    result = _pandas(intermittance_and_degree_of_return(convert(visits), cold_start_strategy="none", impute_gaps=True))

    # Two explorations ("x", then the first "home" slice), then 24 returns to it.
    assert result["mean_exploration"].tolist() == [2.0]
    assert result["mean_return"].tolist() == [24.0]


@pytest.mark.parametrize("impute_gaps", [False, True])
def test_profiling_counts_both_passes_through_the_repeated_hour(convert, impute_gaps) -> None:
    # 01:10-01:20 before the clocks went back, 01:10-01:35 after.
    visits = _visits(["2024-11-03 05:10", "2024-11-03 06:10"], ["2024-11-03 05:20", "2024-11-03 06:35"], ["x", "y"])

    result = _pandas(
        intermittance_and_degree_of_return(convert(visits), cold_start_strategy="none", impute_gaps=impute_gaps)
    )

    # "x" has 3 slices (1 exploration, 2 returns), then "y" has 6 (1 exploration, 5 returns).
    assert result["mean_exploration"].tolist() == [1.0]
    assert result["mean_return"].tolist() == [3.5]


def test_daily_motifs_follow_the_order_of_the_visits(convert) -> None:
    # In time order X, Y, X (01:20 EDT, 01:40 EDT, 01:10 EST); by wall clock X (01:10) would come first.
    times = ["2024-11-03 05:20", "2024-11-03 05:40", "2024-11-03 06:10"]
    visits = pd.DataFrame(
        {
            "user_id": "u",
            "location_id": ["home", "x", "y", "x"],
            "purpose": ["HOME", "OTHER", "OTHER", "OTHER"],
            "start_timestamp": _local("2024-11-03 04:00", *times),
            "end_timestamp": _local("2024-11-03 04:30", *times),
        }
    )
    june = visits.assign(
        start_timestamp=_local("2024-06-03 04:00", "2024-06-03 05:20", "2024-06-03 05:40", "2024-06-03 06:10"),
        end_timestamp=_local("2024-06-03 04:30", "2024-06-03 05:20", "2024-06-03 05:40", "2024-06-03 06:10"),
    )

    motifs = _pandas(daily_motifs(convert(visits)))

    assert motifs["motif_id"].tolist() == _pandas(daily_motifs(convert(june)))["motif_id"].tolist()


def test_daily_activity_distribution_across_a_change_stays_within_the_stay(convert) -> None:
    visits = pd.DataFrame(
        {
            "purpose": ["BAR"],
            "start_timestamp": _local("2024-11-03 05:50"),
            "end_timestamp": _local("2024-11-03 06:10"),
        }
    )

    matrix, _, n_bins = daily_activity_distribution(convert(visits))

    busy = [f"{index * 10 // 60:02d}:{index * 10 % 60:02d}" for index in range(n_bins) if matrix[0][index] > 0]
    assert busy == ["01:00", "01:10", "01:50"]


CHANGES = ["2024-11-03 06:00", "2024-03-10 07:00"]


@pytest.mark.parametrize(
    ("home", "work", "bin_size_minutes", "bin_index"),
    [
        # Both pieces of the HOME stay, one on each side of the change, cover 01:00-01:10.
        (("2024-11-03 04:50", "2024-11-03 06:10"), ("2024-11-03 06:00", "2024-11-03 06:05"), 10, 6),
        # Both pieces of the HOME stay fall in the bin of the first 12 hours.
        (("2024-03-10 06:50", "2024-03-10 07:10"), ("2024-03-10 07:00", "2024-03-10 07:05"), 720, 0),
    ],
    ids=["repeated hour", "one wide bin"],
)
def test_daily_activity_distribution_counts_a_stay_once_per_bin(
    convert, home, work, bin_size_minutes, bin_index
) -> None:
    visits = pd.DataFrame(
        {
            "purpose": ["HOME", "WORK"],
            "start_timestamp": _local(home[0], work[0]),
            "end_timestamp": _local(home[1], work[1]),
        }
    )

    matrix, activities, _ = daily_activity_distribution(convert(visits), bin_size_minutes=bin_size_minutes)

    assert activities == ["HOME", "WORK"]
    assert matrix[:, bin_index].tolist() == [50.0, 50.0]


@pytest.mark.parametrize("centre", CHANGES, ids=["fall back", "spring forward"])
@pytest.mark.parametrize("bin_size_minutes", [10, 60, 720])
@pytest.mark.parametrize("seed", range(5))
def test_daily_activity_distribution_agrees_with_a_minute_by_minute_count(
    seed: int, bin_size_minutes: int, centre: str
) -> None:
    stays = _random_stays(seed, centre)
    n_bins = 1440 // bin_size_minutes

    counts = {area: np.zeros(n_bins) for area in ("bar", "gym")}
    for stay in stays.itertuples():
        passed = pd.date_range(stay.start_timestamp, stay.end_timestamp, freq="min")
        bins = np.unique((passed.hour * 60 + passed.minute) // bin_size_minutes)
        counts[stay.area][bins] += 1
    table = np.array([counts["bar"], counts["gym"]])
    with np.errstate(invalid="ignore"):
        expected = table / table.sum(axis=0) * 100

    matrix, activities, _ = daily_activity_distribution(stays, activity_col="area", bin_size_minutes=bin_size_minutes)

    assert activities == ["bar", "gym"]
    np.testing.assert_allclose(matrix, expected)


def _random_stays(seed: int, centre: str, *, stays: int = 40) -> pd.DataFrame:
    """Stays of up to 5 hours in the two days around ``centre``, on whole minutes."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(centre, tz="UTC") + pd.to_timedelta(rng.integers(-36 * 60, 36 * 60, stays), unit="min")
    end = start + pd.to_timedelta(rng.integers(0, 300, stays), unit="min")
    return pd.DataFrame(
        {
            "user_id": rng.choice(["ann", "bob", "cat"], stays),
            "area": rng.choice(["bar", "gym"], stays),
            "start_timestamp": start.tz_convert(ZONE),
            "end_timestamp": end.tz_convert(ZONE),
        }
    )


@pytest.mark.parametrize("centre", CHANGES, ids=["fall back", "spring forward"])
@pytest.mark.parametrize("seed", range(5))
def test_mean_area_volume_agrees_with_a_minute_by_minute_count(seed: int, centre: str) -> None:
    stays = _random_stays(seed, centre)

    present = set()
    for stay in stays.itertuples():
        for instant in pd.date_range(stay.start_timestamp, stay.end_timestamp, freq="min"):
            local = instant.tz_localize(None)
            present.add((stay.area, local.date(), local.strftime("%H:%M")[:4] + "0", stay.user_id))
    frame = pd.DataFrame(present, columns=["area", "date", "bin", "user"])
    counts = frame.groupby(["area", "date", "bin"]).size().rename("users").reset_index()
    counts["weekday"] = [date.weekday() for date in counts["date"]]
    dates = counts.groupby(["area", "weekday"])["date"].nunique()
    sums = counts.groupby(["area", "weekday", "bin"])["users"].sum()
    expected = sums.div(dates, axis=0, level=None).groupby(["area", "bin"]).sum() / 7

    result = mean_area_volume(stays).set_index(["area", "time_bin"])["mean_volume"]

    assert result.to_dict() == pytest.approx(expected.to_dict())


@pytest.mark.parametrize("centre", CHANGES, ids=["fall back", "spring forward"])
@pytest.mark.parametrize("seed", range(5))
def test_recast_contacts_agree_with_a_pairwise_comparison(seed: int, centre: str) -> None:
    stays = _random_stays(seed, centre, stays=25).assign(area="park")

    expected: dict[object, set] = {}
    rows = list(stays.itertuples())
    for first in rows:
        for second in rows:
            start = max(first.start_timestamp, second.start_timestamp)
            end = min(first.end_timestamp, second.end_timestamp)
            if first.user_id >= second.user_id or start >= end:
                continue
            for day in pd.date_range(start.date(), end.date()):
                midnight, next_midnight = day.tz_localize(ZONE), (day + pd.Timedelta(days=1)).tz_localize(ZONE)
                if min(end, next_midnight) - max(start, midnight) >= pd.Timedelta(minutes=5):
                    expected.setdefault(day.date(), set()).add((first.user_id, second.user_id))

    days = _contacts(
        stays["user_id"].tolist(),
        stays["start_timestamp"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d %H:%M").tolist(),
        stays["end_timestamp"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d %H:%M").tolist(),
        lambda frame: frame,
    )

    assert [set(day) for day in days if day] == [expected[date] for date in sorted(expected)]


@pytest.mark.parametrize("seed", range(20))
def test_imputation_matches_the_kernel_while_the_clock_does_not_change(seed: int) -> None:
    rng = np.random.default_rng(seed)
    five_minutes = 300_000
    marks = np.sort(rng.choice(2000, size=int(rng.integers(1, 80)), replace=False)) * five_minutes
    codes = rng.integers(0, 4, len(marks))
    indices = np.arange(len(marks), dtype=np.uint64)

    _, starts, places, lengths = expand_5min_trajectory_with_imputation_batch_indexed(
        pa.array(marks),
        pa.array(marks),
        pa.array(codes, type=pa.uint32()),
        pa.array(indices),
        pa.array([len(marks)], type=pa.uint64()),
    )
    utc = _LocalClock(np.array([], dtype=np.int64), np.array([0], dtype=np.int64))
    result = _impute_across_clock_changes(marks, codes, utc)

    for ours, kernel in zip(result, (starts, places, lengths)):
        assert ours.tolist() == pa.array(kernel).to_pylist()
