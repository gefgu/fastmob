from __future__ import annotations

import pandas as pd
from fastmob import TrajDataFrame
from fastmob.measures.individual import work_location


def _trajectory():
    return pd.DataFrame(
        {
            "uid": ["a", "a", "a", "b"],
            "datetime": pd.to_datetime(
                ["2024-01-01 09:00", "2024-01-02 10:00", "2024-01-01 23:00", "2024-01-06 10:00"]
            ),
            "lat": [1.0, 1.0, 9.0, 4.0],
            "lng": [2.0, 2.0, 9.0, 5.0],
        }
    )


def test_work_location_uses_weekday_daytime_records_and_omits_users_without_one():
    result = work_location(_trajectory())
    assert result.to_dict("records") == [{"uid": "a", "lat": 1.0, "lng": 2.0}]


def test_trajdataframe_work_location_uses_resolved_metadata():
    result = TrajDataFrame(_trajectory()).work_location()
    assert result.to_dict("records") == [{"uid": "a", "lat": 1.0, "lng": 2.0}]


def test_work_location_counts_friday_and_not_the_weekend():
    # 2024-01-05 is a Friday, 2024-01-06 a Saturday, 2024-01-07 a Sunday.
    trajectory = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-05 09:00", "2024-01-06 09:00", "2024-01-07 09:00"]),
            "lat": [1.0, 7.0, 7.0],
            "lng": [2.0, 7.0, 7.0],
        }
    )
    assert work_location(trajectory).to_dict("records") == [{"lat": 1.0, "lng": 2.0}]
