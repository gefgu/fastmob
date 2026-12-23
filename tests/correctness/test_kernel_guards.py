"""Inputs on which a kernel would never return or would panic must raise ``ValueError``."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from fastmob import _core
from fastmob.core import Locations
from fastmob.models import Gravity, MarkovDiaryGenerator, STS_epr


def _catalogue(n: int) -> Locations:
    return Locations(
        pd.DataFrame(
            {
                "location_id": np.arange(n),
                "center_lat": np.linspace(40.0, 40.1, n),
                "center_lng": np.linspace(-3.0, -3.1, n),
                "relevance": np.ones(n),
                "tot_outflow": np.full(n, 5.0),
            }
        ),
        scope="global",
        scheme="external",
    )


@pytest.mark.parametrize("window_hours", [0.0, -1.0, 0.0001])
def test_sts_epr_rejects_a_window_that_never_advances(window_hours):
    diaries = MarkovDiaryGenerator()
    diaries.fit(
        pd.DataFrame(
            {
                "uid": [1] * 48,
                "datetime": pd.date_range("2020-01-01", periods=48, freq="1h"),
                "location": ([0] * 8 + [1] * 8 + [0] * 8) * 2,
            }
        ),
        n_individuals=1,
    )

    with pytest.raises(ValueError, match="indipendency_window"):
        STS_epr().generate(
            datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2020, 1, 3, tzinfo=datetime.timezone.utc),
            _catalogue(4),
            diary_generator=diaries,
            n_agents=2,
            indipendency_window=window_hours,
            random_state=1,
        )


def test_gravity_of_no_locations_is_an_error():
    with pytest.raises(ValueError, match="at least one location"):
        Gravity().generate(_catalogue(0))


@pytest.mark.parametrize("granularity_minutes", [0.5, 2.5])
def test_markov_diary_granularity_must_be_a_whole_number(granularity_minutes):
    with pytest.raises(ValueError, match="granularity_minutes"):
        MarkovDiaryGenerator(granularity_minutes=granularity_minutes)


def test_markov_diary_kernels_reject_zero_slots():
    zeros = np.zeros(4)
    with pytest.raises(ValueError, match="slots_per_day"):
        _core.markov_diary_normalize(zeros, slots_per_day=0)
    with pytest.raises(ValueError, match="slots_per_day"):
        _core.markov_diary_batch_generate_arrow(None, 24, 0, 1, 1, 0)


def test_wasserstein_kernel_rejects_nan():
    # Samples of different sizes with a NaN used to loop forever.
    with pytest.raises(ValueError, match="NaN"):
        _core.wasserstein(pa.array([1.0, np.nan]), pa.array([1.0]))


_U64 = pa.uint64()
_THREE = pa.array([1.0, 2.0, 3.0])
_SHORT = pa.array([1.0, None], pa.float64())  # shorter than the others, and holding a null
_CODES = pa.array([1, 2, 3], pa.uint32())
_TIMES = pa.array([0, 1, 2], pa.timestamp("us"))


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda: _core.individual_mobility_network_presorted(_THREE, _SHORT, pa.array([3], _U64), False),
            id="network",
        ),
        pytest.param(lambda: _core.recency_rank_presorted(_THREE, _SHORT, pa.array([3], _U64)), id="recency rank"),
        pytest.param(lambda: _core.latlng_to_h3_arrow(_THREE, _SHORT, 9), id="h3 cells"),
        pytest.param(
            lambda: _core.mean_area_volume_arrow(_CODES, pa.array([1, None], pa.uint32()), _TIMES, _TIMES), id="stvd"
        ),
        pytest.param(
            lambda: _core.daily_unique_location_histogram_arrow(_CODES, pa.array([1, None], pa.uint32()), _TIMES),
            id="daily locations",
        ),
        pytest.param(
            lambda: _core.common_part_of_links(_CODES, _CODES.slice(0, 2), None, _CODES, _CODES, None), id="links"
        ),
        pytest.param(
            lambda: _core.privacy_assess_risk(
                pa.array([1.0, None]),
                pa.array([1.0, 2.0]),
                pa.array([2], _U64),
                pa.array([0], _U64),
                "location",
                1,
                location_ids=pa.array([1, 2, 3], _U64),
            ),
            id="privacy ids",
        ),
    ],
)
def test_columns_of_different_lengths_are_an_error(call):
    with pytest.raises(ValueError, match="length"):
        call()


@pytest.mark.parametrize("length", [2, 4])
def test_segment_bucket_ids_must_have_one_value_per_row(length):
    with pytest.raises(ValueError, match="bucket_ids"):
        _core.segment_trajectory_indexed(
            _THREE,
            _THREE,
            pa.array([0, 1000, 2000], pa.int64()),
            pa.array([0, 1, 2], _U64),
            pa.array([3], _U64),
            _core.SegmentConfig(method="value_change"),
            pa.array(range(length), pa.int64()),
        )


@pytest.mark.parametrize("ends", [[2, 1, 3], [9]])
def test_next_location_models_reject_bad_ends(ends):
    with pytest.raises(ValueError, match="range end"):
        _core.NextLocationModels(_CODES, pa.array([0, 1, 2], _U64), pa.array(ends, _U64))


def test_social_graph_edges_reject_negative_ids():
    with pytest.raises(ValueError, match="negative"):
        _core.model_social_graph_edges_to_csr_arrow(pa.array([-1], pa.int64()), pa.array([2], pa.int64()), 3)


def test_cpc_distance_skips_null_distances():
    observed = pa.array([5.0, None], pa.float64())
    assert _core.common_part_of_commuters_distance(observed, pa.array([5.0])) == 1.0
