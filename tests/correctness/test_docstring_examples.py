"""The examples in the docstrings of these APIs must run."""

from __future__ import annotations

import doctest
import importlib

import pytest

_FLAGS = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS


@pytest.mark.parametrize(
    "module",
    [
        "fastmob.core.locations_dataframe",
        "fastmob.core.staypoints_dataframe",
        "fastmob.core.tours_dataframe",
        "fastmob.core.triplegs_dataframe",
        "fastmob.core.trips_dataframe",
        "fastmob.measures.evaluation.compare",
        "fastmob.measures.fitting.distance_distribution",
        "fastmob.measures.fitting.distance_distribution._families",
        "fastmob.measures.fitting.distance_distribution._fit",
        "fastmob.measures.fitting.distance_distribution._likelihood",
        "fastmob.measures.fitting.distance_distribution._optimise",
        "fastmob.measures.fitting.distance_distribution._profile",
        "fastmob.measures.fitting.distance_distribution._transforms",
        "fastmob.measures.fitting.distance_distribution.significance",
        "fastmob.measures.fitting.distance_distribution.xmin_selection",
        "fastmob.measures.fitting.visitation_law",
        "fastmob.measures.evaluation.flow_models",
        "fastmob.models.epr",
        "fastmob.models.geosim",
        "fastmob.models.gravity",
        "fastmob.models.markov_diary_generator",
        "fastmob.models.next_location",
        "fastmob.models.radiation",
        "fastmob.models.sts_epr",
        "fastmob.network",
        "fastmob.network._nearest",
        "fastmob.network.builder._access",
        "fastmob.network.builder._cache",
        "fastmob.network.builder._road",
        "fastmob.network.builder._tables",
        "fastmob.network.match",
        "fastmob.network.od_flow",
        "fastmob.network.road_graph",
        "fastmob.network.snap",
        "fastmob.preprocessing._stay_locations",
    ],
)
def test_docstring_examples_run(module):
    if module.endswith("gravity"):
        pytest.importorskip("statsmodels")
    result = doctest.testmod(importlib.import_module(module), optionflags=_FLAGS)

    assert result.attempted > 0
    assert result.failed == 0


@pytest.mark.parametrize(
    "name",
    [
        "fastmob.data.load.DatasetBuilder",
        "fastmob.preprocessing.calculate_modal_split",
        "fastmob.preprocessing.create_activity_flag",
        "fastmob.preprocessing.predict_transport_mode",
        "fastmob.preprocessing.segment_by_angle_change",
        "fastmob.preprocessing.segment_by_observation_gap",
        "fastmob.preprocessing.segment_by_speed",
        "fastmob.preprocessing.segment_by_stop",
        "fastmob.preprocessing.segment_by_temporal",
        "fastmob.preprocessing.segment_by_value_change",
    ],
)
def test_object_examples_run(name):
    """For objects a module run misses (public ``__module__``) or that share it with a downloading example."""
    module, _, attribute = name.rpartition(".")
    runner = doctest.DocTestRunner(optionflags=_FLAGS)
    for test in doctest.DocTestFinder().find(getattr(importlib.import_module(module), attribute), name, module=False):
        runner.run(test)

    assert runner.tries > 0
    assert runner.failures == 0
