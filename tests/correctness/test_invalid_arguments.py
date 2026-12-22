"""An option the function does not know raises, instead of being silently read as some other one."""

from __future__ import annotations

import pandas as pd
import pytest
from fastmob.measures.individual import (
    activity_transition_matrix,
    daily_activity_distribution,
    exploration_profiling,
    intermittance_and_degree_of_return,
    k_radius_of_gyration,
    visit_purpose_distribution,
)
from fastmob.models import Gravity

VISITS = pd.DataFrame(
    {
        "user_id": ["u1", "u1"],
        "location_id": ["home", "work"],
        "purpose": ["HOME", "WORK"],
        "day_of_week": ["Monday", "Saturday"],
        "start_timestamp": pd.to_datetime(["2020-01-06 08:00", "2020-01-11 09:00"]),
        "end_timestamp": pd.to_datetime(["2020-01-06 09:00", "2020-01-11 10:00"]),
    }
)


@pytest.mark.parametrize("gravity_type", ["globaly constrained", "Singly constrained", "", None])
def test_unknown_gravity_type_raises(gravity_type):
    with pytest.raises(ValueError, match="gravity_type"):
        Gravity(gravity_type=gravity_type)


@pytest.mark.parametrize("measure", [intermittance_and_degree_of_return, exploration_profiling])
@pytest.mark.parametrize("rows", [2, 0])
def test_unknown_cold_start_strategy_raises(measure, rows):
    with pytest.raises(ValueError, match="cold_start_strategy"):
        measure(VISITS.iloc[:rows], cold_start_strategy="frequent")


@pytest.mark.parametrize(
    "measure", [visit_purpose_distribution, daily_activity_distribution, activity_transition_matrix]
)
def test_unknown_day_filter_raises(measure):
    with pytest.raises(ValueError, match="day_filter"):
        measure(VISITS, day_filter="weekend")


@pytest.mark.parametrize("k", [0, -1])
@pytest.mark.parametrize("rows", [2, 0])
def test_k_below_one_raises(k, rows):
    points = pd.DataFrame(
        {"uid": [1, 1], "datetime": pd.to_datetime(["2020-01-01", "2020-01-02"]), "lat": [0.0, 0.0], "lng": [0.0, 1.0]}
    )
    with pytest.raises(ValueError, match="k must be at least 1"):
        k_radius_of_gyration(points.iloc[:rows], k=k)
