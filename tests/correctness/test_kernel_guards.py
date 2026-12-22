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
