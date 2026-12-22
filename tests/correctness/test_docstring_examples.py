"""The examples in the docstrings of the fitting, flow-comparison, network and stay-detection APIs must run."""

from __future__ import annotations

import doctest
import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "fastmob.measures.fitting.distance_distribution",
        "fastmob.measures.fitting.distance_distribution._families",
        "fastmob.measures.fitting.distance_distribution._fit",
        "fastmob.measures.fitting.distance_distribution._likelihood",
        "fastmob.measures.fitting.distance_distribution._optimise",
        "fastmob.measures.fitting.distance_distribution._profile",
        "fastmob.measures.fitting.distance_distribution._transforms",
        "fastmob.measures.fitting.distribution_tests",
        "fastmob.measures.fitting.xmin_selection",
        "fastmob.measures.evaluation.flow_models",
        "fastmob.models.gravity",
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
    result = doctest.testmod(
        importlib.import_module(module), optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS
    )

    assert result.attempted > 0
    assert result.failed == 0
