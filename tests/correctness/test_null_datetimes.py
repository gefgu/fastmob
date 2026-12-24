"""One rule for null datetimes: the row is skipped, with one warning that counts the skipped rows.

Every function that reads datetimes must give the same result on a frame with null-datetime rows as on the frame
without them, on every backend and whatever the row order.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import measures, models, preprocessing, privacy, trajectory
from fastmob.core import Staypoints
from fastmob.measures import collective, individual

from tests.golden import snapshot

NULL_ROWS = [0, 3, 25, 26]
BACKENDS = ["pandas", "polars", "pyarrow"]


def _to_backend(df: pd.DataFrame, backend: str):
    if backend == "polars":
        return pl.from_pandas(df)
    if backend == "pyarrow":
        return pa.Table.from_pandas(df, preserve_index=False)
    return df


def _frames(base: pd.DataFrame, columns: list[str], order: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (frame with null datetimes, the same frame without those rows)."""
    if order == "shuffled":
        base = base.sample(frac=1.0, random_state=5).reset_index(drop=True)
    dirty = base.copy()
    dirty.loc[NULL_ROWS, columns] = None
    clean = base.drop(index=NULL_ROWS).reset_index(drop=True)
    return dirty, clean


def _plain(result):
    """Comparable form of a result, with rows sorted because row order is not under test here."""
    plain = snapshot._plain(result)

    def normalise(value):
        if isinstance(value, dict) and "rows" in value:
            return {"columns": value["columns"], "rows": sorted(value["rows"], key=repr)}
        if isinstance(value, dict):
            return {key: normalise(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalise(item) for item in value]
        return value

    return normalise(plain)


def _run(fn, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(data)
    return result, [str(w.message) for w in caught if "null datetime" in str(w.message)]


TRAJECTORY_CALLS = {
    "jump_lengths": individual.jump_lengths,
    "jump_lengths_merge": lambda t: individual.jump_lengths(t, merge=True),
    "waiting_times": individual.waiting_times,
    "waiting_times_merge": lambda t: individual.waiting_times(t, merge=True),
    "distance_straight_line": individual.distance_straight_line,
    "maximum_distance": individual.maximum_distance,
    "recency_rank": individual.recency_rank,
    "individual_mobility_network": individual.individual_mobility_network,
    "k_radius_of_gyration": individual.k_radius_of_gyration,
    "home_location": individual.home_location,
    "max_distance_from_home": individual.max_distance_from_home,
    "work_location": individual.work_location,
    "homes_per_location": collective.homes_per_location,
    "real_entropy": individual.real_entropy,
    "mean_square_displacement": collective.mean_square_displacement,
    "visits_per_time_unit": collective.visits_per_time_unit,
    "random_location_entropy": collective.random_location_entropy,
    "uncorrelated_location_entropy": collective.uncorrelated_location_entropy,
    "smooth": trajectory.smooth,
    "interpolate": trajectory.interpolate,
    "interpolate_at": lambda t: trajectory.interpolate_at(t, ["2020-01-06 03:00", "2020-01-07 12:00"]),
    "segment_by_angle_change": preprocessing.segment_by_angle_change,
    "segment_by_observation_gap": preprocessing.segment_by_observation_gap,
    "segment_by_speed": preprocessing.segment_by_speed,
    "segment_by_stop": preprocessing.segment_by_stop,
    "segment_by_temporal": preprocessing.segment_by_temporal,
    "segment_by_value_change": lambda t: preprocessing.segment(t, col_name="purpose"),
    "stay_locations": preprocessing.stay_locations,
    "compress": preprocessing.compress,
    "cluster": preprocessing.cluster,
    "filter": preprocessing.filter,
    "filter_sorted": lambda t: preprocessing.filter(t, is_sorted=True),
    "filter_hampel": lambda t: preprocessing.filter(t, method="hampel"),
    "simplify": preprocessing.simplify,
    "trajectory_to_od": preprocessing.trajectory_to_od,
    "trajectory_to_trips": preprocessing.trajectory_to_trips,
    "location_sequence_risk": lambda t: privacy.location_sequence_risk(t, 2, h3_resolution=8),
    "location_time_risk": lambda t: privacy.location_time_risk(t, 2, h3_resolution=8),
    "home_work_risk": lambda t: privacy.home_work_risk(t, h3_resolution=8),
    "next_location": lambda t: (
        models.NextLocationPredictor().fit(t, location_col="location_id", started_at_col="datetime").predict()
    ),
}

# Calls on a table of visits, with the datetime columns whose null values drop the row.
VISIT_CALLS = {
    "daily_motifs": (individual.daily_motifs, ["start_timestamp", "end_timestamp"]),
    "daily_motifs_no_end": (individual.daily_motifs, ["end_timestamp"]),
    "mean_area_volume": (collective.mean_area_volume, ["start_timestamp", "end_timestamp"]),
    "activity_transition_matrix": (individual.activity_transition_matrix, ["start_timestamp"]),
    "trajectory_entropy": (individual.trajectory_entropy, ["start_timestamp"]),
    "trajectory_predictability": (individual.trajectory_predictability, ["start_timestamp"]),
    "intermittance": (individual.intermittance_and_degree_of_return, ["start_timestamp"]),
    "exploration_profiling": (individual.exploration_profiling, ["start_timestamp"]),
    "intermittance_no_end": (individual.intermittance_and_degree_of_return, ["end_timestamp"]),
    "exploration_profiling_no_end": (individual.exploration_profiling, ["end_timestamp"]),
    "compute_profiles": (individual.compute_profiles, ["start_timestamp"]),
    "compute_profiles_no_end": (individual.compute_profiles, ["end_timestamp"]),
    "daily_activity_distribution": (individual.daily_activity_distribution, ["start_timestamp"]),
    "cdr_to_visitation_df": (
        lambda v: preprocessing.cdr_to_visitation_df(
            v, user_id_column="uid", timestamp_column="datetime", venue_column="location_id", lon_column="lng"
        ),
        ["datetime"],
    ),
    "fit_daily_location_lognormal": (
        lambda v: measures.fitting.fit_daily_location_lognormal(
            v, user_id_col="uid", location_id_col="location_id", timestamp_col="datetime"
        ),
        ["datetime"],
    ),
    "fit_visitation_law": (
        lambda v: measures.fitting.fit_visitation_law(v, h3_resolution=8, timestamp_col="datetime"),
        ["datetime"],
    ),
}

# These fail on PyArrow input for reasons unrelated to null datetimes.
PYARROW_UNSUPPORTED = {"compute_profiles", "compute_profiles_no_end"}


@pytest.mark.parametrize("order", ["sorted", "shuffled"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", sorted(TRAJECTORY_CALLS))
def test_trajectory_function_skips_null_datetimes(name, backend, order):
    dirty, clean = _frames(snapshot._dwell(), ["datetime"], order)
    fn = TRAJECTORY_CALLS[name]

    expected, _ = _run(fn, _to_backend(clean, backend))
    result, messages = _run(fn, _to_backend(dirty, backend))

    assert _plain(result) == _plain(expected)
    assert len(messages) == 1
    assert f"{len(NULL_ROWS)} row(s)" in messages[0]


@pytest.mark.parametrize("order", ["sorted", "shuffled"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", sorted(VISIT_CALLS))
def test_visit_function_skips_null_datetimes(name, backend, order):
    if backend == "pyarrow" and name in PYARROW_UNSUPPORTED:
        pytest.skip("PyArrow input is covered by test_input_variants")
    fn, columns = VISIT_CALLS[name]
    dirty, clean = _frames(snapshot._visits(), columns, order)

    expected, _ = _run(fn, _to_backend(clean, backend))
    result, messages = _run(fn, _to_backend(dirty, backend))

    assert _plain(result) == _plain(expected)
    assert len(messages) == 1
    assert f"{len(NULL_ROWS)} row(s)" in messages[0]


def test_no_warning_without_null_datetimes():
    _, messages = _run(individual.jump_lengths, snapshot._dwell())
    assert messages == []


def test_warning_points_at_the_caller():
    dirty, _ = _frames(snapshot._dwell(), ["datetime"], "sorted")
    with pytest.warns(UserWarning, match="null datetime") as caught:
        individual.distance_straight_line(dirty)
    assert caught[0].filename == __file__


def test_staypoint_hierarchy_skips_null_start_times():
    visits = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
    visits = visits[["uid", "lat", "lng", "started_at", "finished_at"]]
    dirty, clean = _frames(visits, ["started_at"], "sorted")

    def locations(frame):
        found, assigned = Staypoints(frame).generate_user_locations()
        return [found.df, assigned.df]

    expected, _ = _run(locations, clean)
    result, messages = _run(locations, dirty)

    assert _plain(result) == _plain(expected)
    assert len(messages) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_activity_flag_of_a_stay_without_a_time_is_null(backend):
    stays = pd.DataFrame(
        {
            "started_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", None, "2020-01-01 12:00"]),
            "finished_at": pd.to_datetime(["2020-01-01 08:05", "2020-01-01 10:00", "2020-01-01 11:00", None]),
        }
    )

    flagged = preprocessing.create_activity_flag(_to_backend(stays, backend))

    values = flagged["activity"].to_pylist() if backend == "pyarrow" else flagged["activity"].to_list()
    assert [None if pd.isna(value) else value for value in values] == [False, True, None, None]


@pytest.mark.parametrize("nat", [np.datetime64("NaT"), "NaT", None, pd.NaT])
def test_interpolate_at_skips_null_query_times(nat):
    frame = snapshot._dwell()
    with pytest.warns(UserWarning, match="1 null query time"):
        result = trajectory.interpolate_at(frame, ["2020-01-06 03:00", nat])

    expected = trajectory.interpolate_at(frame, ["2020-01-06 03:00"])
    pd.testing.assert_frame_equal(result, expected)


def test_interpolate_at_with_only_null_query_times_returns_no_rows():
    with pytest.warns(UserWarning, match="null query time"):
        result = trajectory.interpolate_at(snapshot._dwell(), [None])

    assert len(result) == 0


@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan")])
def test_interpolate_rejects_non_positive_sampling_rate(rate):
    with pytest.raises(ValueError, match="sampling_rate_s"):
        trajectory.interpolate(snapshot._dwell(), sampling_rate_s=rate)


def test_arrow_backed_pandas_profiles_skip_a_null_end_time():
    # The slot behind a null holds any value, and subtracting it can overflow.
    dirty, clean = (
        frame.convert_dtypes(dtype_backend="pyarrow")
        for frame in _frames(snapshot._visits(), ["end_timestamp"], "sorted")
    )

    expected, _ = _run(individual.compute_profiles, clean)
    result, messages = _run(individual.compute_profiles, dirty)

    assert _plain(result) == _plain(expected)
    assert len(messages) == 1
