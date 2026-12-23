"""The home-work attack: the attacker knows where a person sleeps and where they work.

A person's (home, work) pair is what `home_location` and `work_location` detect, place by place; without datetimes or
without both night and working-hours records it is their two most visited places. The risk is 1 divided by the number
of users with the same ordered pair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import privacy
from fastmob.core import Locations
from fastmob.measures.individual import home_location, work_location

# Places far enough apart to fall in different H3 cells.
A, B, C, D = 0.0, 1.0, 2.0, 3.0

# Monday 2024-01-08: 02:00 is night, 10:00 is working hours.
NIGHT, WORK, EVENING = "2024-01-08 02:00", "2024-01-08 10:00", "2024-01-08 20:00"


def _trajectory(users: dict) -> pd.DataFrame:
    """Build a trajectory from ``{uid: [(time, place), ...]}``."""
    rows = [(uid, time, place) for uid, visits in users.items() for time, place in visits]
    traj = pd.DataFrame(rows, columns=["uid", "datetime", "lat"])
    traj["datetime"] = pd.to_datetime(traj["datetime"])
    traj["lng"] = 0.0
    return traj


def _visits(*, night: float | None = None, work: float | None = None, evening: tuple = ()) -> list:
    visits = [(EVENING, place) for place in evening]
    if night is not None:
        visits.append((NIGHT, night))
    if work is not None:
        visits.append((WORK, work))
    return visits


def _risks(result) -> dict:
    result = result.to_pandas() if hasattr(result, "to_pandas") else result
    return dict(zip(result["uid"], result["risk"]))


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_users_match_only_with_the_same_ordered_home_and_work(backend):
    traj = _trajectory(
        {
            "a": _visits(night=A, work=B, evening=(C, C, C)),  # most visited place is neither home nor work
            "b": _visits(night=A, work=B),
            "swapped": _visits(night=B, work=A),
            "other_work": _visits(night=A, work=C),
        }
    )
    if backend == "polars":
        traj = pl.from_pandas(traj)
    elif backend == "pyarrow":
        traj = pa.Table.from_pandas(traj, preserve_index=False)

    assert _risks(privacy.home_work_risk(traj)) == {"a": 0.5, "b": 0.5, "swapped": 1.0, "other_work": 1.0}


def test_users_without_night_or_working_hours_records_fall_back_to_the_two_most_visited_places():
    traj = _trajectory(
        {
            "detected": _visits(night=A, work=B),
            # No working-hours record: the two most visited places, here (A, B), match the detected user.
            "no_work": _visits(night=A, evening=(A, A, B, C, A, B)),
            # No night record: (B, A), which is another ordered pair.
            "no_night": _visits(work=B, evening=(B, B, A)),
        }
    )

    assert _risks(privacy.home_work_risk(traj)) == {"detected": 0.5, "no_work": 0.5, "no_night": 1.0}


def test_without_a_datetime_column_every_user_falls_back():
    traj = _trajectory({"a": _visits(evening=(A, A, B)), "b": _visits(evening=(B, A, A)), "c": _visits(evening=(B,))})

    risks = _risks(privacy.home_work_risk(traj.drop(columns="datetime")))

    assert risks == {"a": 0.5, "b": 0.5, "c": 1.0}


def test_null_datetimes_are_dropped_unless_a_user_has_no_datetime_at_all():
    traj = _trajectory(
        {
            "a": _visits(night=A, work=B, evening=(C, C)),
            "untimed": _visits(evening=(A, A, B)),
        }
    )
    traj.loc[traj["uid"] == "untimed", "datetime"] = pd.NaT
    traj.loc[(traj["uid"] == "a") & (traj["lat"] == C), "datetime"] = pd.NaT

    with pytest.warns(UserWarning, match=r"Dropped 2 row\(s\) with a null datetime"):
        risks = _risks(privacy.home_work_risk(traj))

    assert risks == {"a": 0.5, "untimed": 0.5}


def test_a_user_with_one_place_has_it_as_both_home_and_work():
    traj = _trajectory(
        {
            "timed": _visits(night=A, work=A),
            "untimed": _visits(evening=(A,)),
            "two_places": _visits(evening=(A, A, B)),
        }
    )

    assert _risks(privacy.home_work_risk(traj)) == {"timed": 0.5, "untimed": 0.5, "two_places": 1.0}


def test_force_instances_give_home_then_work():
    traj = _trajectory({"a": _visits(night=A, work=B), "b": _visits(night=A, work=B), "c": _visits(evening=(C,))})

    result = privacy.home_work_risk(traj, targets=["c", "a"], force_instances=True)

    assert list(result.columns) == ["lat", "lng", "uid", "instance", "instance_elem", "prob"]
    assert result["uid"].tolist() == ["a", "a", "c", "c"]
    assert result["instance"].tolist() == [1, 1, 1, 1]
    assert result["instance_elem"].tolist() == [1, 2, 1, 2]
    assert result["prob"].tolist() == [0.5, 0.5, 1.0, 1.0]
    assert result["lat"].round(3).tolist() == [A, B, C, C]


def test_rows_without_coordinates_are_ignored():
    traj = _trajectory({"a": _visits(night=A, work=B), "b": _visits(night=A, work=B), "nowhere": _visits(night=A)})
    traj.loc[traj["uid"] == "nowhere", "lat"] = float("nan")

    assert _risks(privacy.home_work_risk(traj)) == {"a": 0.5, "b": 0.5}


def test_home_and_work_follow_the_location_ids_of_a_catalogue():
    traj = _trajectory({"a": _visits(night=A, work=B), "b": _visits(night=A, work=B), "c": _visits(night=B, work=A)})
    traj["location_id"] = traj["lat"].map({A: "home", B: "office"})
    catalogue = Locations(
        pd.DataFrame({"location_id": ["home", "office"], "center_lat": [A, B], "center_lng": [0.0, 0.0]}),
        scope="global",
    )

    assert _risks(privacy.home_work_risk(traj, locations=catalogue)) == {"a": 0.5, "b": 0.5, "c": 1.0}


def test_a_named_datetime_column_must_exist():
    with pytest.raises(ValueError, match="nope"):
        privacy.home_work_risk(_trajectory({"a": _visits(night=A)}), datetime_col="nope")


def test_without_a_user_column_the_table_is_one_user():
    traj = _trajectory({"a": _visits(night=A, work=B)}).drop(columns="uid")

    assert _risks(privacy.home_work_risk(traj)) == {1: 1.0}


@pytest.mark.parametrize("seed", range(10))
def test_the_pairs_agree_with_home_location_and_work_location(seed):
    """The attack counts places itself; on random visits it must find the homes and works those two detect."""
    rng = np.random.default_rng(seed)
    n = 300
    # Every place has its own latitude, so ties go the same way by coordinates and by cell centre.
    places = rng.integers(0, 6, n).astype(float)
    # Hours over two weeks, so users have weekends, ties and sometimes no night or working-hours record.
    traj = pd.DataFrame(
        {
            "uid": rng.integers(0, 40, n),
            "datetime": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 24 * 14, n), unit="h"),
            "lat": places,
            "lng": places,
        }
    )
    homes = home_location(traj).set_index("uid")
    works = work_location(traj).set_index("uid")
    hours = traj["datetime"].dt.hour
    night_users = set(traj["uid"][(hours >= 22) | (hours < 7)])

    expected = {}
    for uid, rows in traj.groupby("uid"):
        counts = rows.groupby(["lat", "lng"]).size().reset_index(name="n")
        ranked = counts.sort_values(["n", "lat", "lng"], ascending=[False, True, True])
        most = list(zip(ranked["lat"], ranked["lng"]))
        pair = (most[0], most[1] if len(most) > 1 else most[0])
        if uid in night_users and uid in works.index:
            pair = (tuple(homes.loc[uid]), tuple(works.loc[uid]))
        expected[uid] = tuple((round(lat), round(lng)) for lat, lng in pair)

    table = privacy.home_work_risk(traj, force_instances=True)

    result = {
        uid: tuple((round(lat), round(lng)) for lat, lng in zip(rows["lat"], rows["lng"]))
        for uid, rows in table.sort_values("instance_elem").groupby("uid")
    }
    assert result == expected
