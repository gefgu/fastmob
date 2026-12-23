"""The model kernels of `fastmob._core`."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from fastmob import _core

HOUR = 3600
START = 1_600_000_000 // HOUR * HOUR


def _values(result) -> list:
    return pa.array(result).to_pylist()


def _i64(values) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def test_edges_become_an_undirected_adjacency() -> None:
    # The self-loop and the node out of range are dropped, the repeated edge counted once.
    sources, destinations = _i64([0, 1, 1, 2, 0]), _i64([1, 2, 0, 2, 9])

    starts, neighbors = _core.model_social_graph_edges_to_csr_arrow(pa.array(sources), pa.array(destinations), 3)
    assert (_values(starts), _values(neighbors)) == ([0, 1, 3, 4], [1, 0, 2, 1])


@pytest.mark.parametrize(("radius", "degree"), [(0.0, 0), (2.0, 4)])
def test_random_geometric_graph(radius, degree) -> None:
    # No two points of the unit square are 2 apart, so that radius links everyone.
    starts, neighbors = _core.model_social_graph_random_geometric_arrow(5, radius, 1)

    assert _values(starts) == [degree * node for node in range(6)]
    assert _values(neighbors) == [other for node in range(5) for other in range(5) if degree and other != node]


@pytest.mark.parametrize("slots", [0, 86401])
def test_a_day_cannot_be_cut_into_that_many_slots(slots) -> None:
    with pytest.raises(ValueError, match="slots_per_day"):
        _core.markov_diary_batch_generate_arrow(None, 24, START, 1, 1, slots)


def _fitted() -> np.ndarray:
    """A chain fitted on one user alternating home and work every hour for ten days."""
    hours = np.arange(240)
    users = _i64(np.zeros(240))
    timestamps = _i64((START + hours * HOUR) * 1_000_000_000)
    locations = _i64(hours % 2)

    cdf = _core.markov_diary_fit_from_arrow(
        pa.array(users), pa.array(timestamps), pa.array(locations), 1, slots_per_day=24
    )

    return np.asarray(_values(cdf))


def _diaries(cdf, length: int, agents: int) -> list[np.ndarray]:
    """``(timestamps, locations, starts, ends)`` of one diary per agent."""
    cdf = None if cdf is None else pa.array(cdf)
    columns = _core.markov_diary_batch_generate_arrow(cdf, length, START, agents, 7)
    return [np.asarray(_values(column)) for column in columns]


def test_diaries_follow_a_certain_chain() -> None:
    cdf = _fitted()
    assert cdf.shape == (48 * 48,)
    assert set(np.round(cdf, 9)) <= {0.0, 1.0}  # every transition observed is certain

    timestamps, locations, starts, ends = _diaries(cdf, 48, 3)

    assert starts.tolist() == [0, ends[0], ends[1]] and ends[2] == len(timestamps)
    assert timestamps[0] == START and locations.min() >= 0
    for start, end in zip(starts, ends):
        assert np.all(np.diff(timestamps[start:end]) > 0)


def test_diaries_are_reproducible() -> None:
    cdf = _fitted()

    for first, second in zip(_diaries(cdf, 48, 2), _diaries(cdf, 48, 2)):
        assert first.tolist() == second.tolist()


def test_without_a_chain_agents_stay_home() -> None:
    timestamps, locations, starts, ends = _diaries(None, 24, 2)

    assert locations.tolist() == [0] * len(locations)
    assert len(starts) == len(ends) == 2 and len(timestamps) == ends[-1]


# Four places about 11 km apart, two friends.
PLACE_LATS = np.asarray([0.0, 0.1, 0.0, 0.1])
PLACE_LNGS = np.asarray([0.0, 0.0, 0.1, 0.1])
FRIEND_STARTS = _i64([0, 1, 2])
FRIENDS = _i64([1, 0])
END = START + 48 * HOUR


def _check_points(agents: list, latitudes: list, longitudes: list, timestamps: list) -> None:
    places = set(zip(PLACE_LATS.tolist(), PLACE_LNGS.tolist()))
    assert set(agents) == {1, 2}  # agents are numbered from 1
    assert set(zip(latitudes, longitudes)) <= places
    assert min(timestamps) == START and max(timestamps) < END
    for agent, place in ((1, (0.1, 0.0)), (2, (0.0, 0.1))):
        first = agents.index(agent)
        assert (latitudes[first], longitudes[first]) == place  # the starting places asked for


def test_geosim_agents_start_where_asked() -> None:
    parameters = (0.6, 0.21, 0.2, 0.55, 17.0, 0.3, START, END, 1800, 7 * 24 * HOUR, 2, 11)

    points = _core.model_geosim_simulate_agents_arrow(
        pa.array(PLACE_LATS),
        pa.array(PLACE_LNGS),
        pa.array(FRIEND_STARTS),
        pa.array(FRIENDS),
        *parameters,
        pa.array(_i64([1, 2])),
    )

    _check_points(*(_values(column) for column in points))


@pytest.mark.parametrize("by_relevance", [False, True])
def test_sts_epr_agents_start_where_asked(by_relevance) -> None:
    diary_times, diary_places, diary_starts, diary_ends = _diaries(_fitted(), 48, 2)
    relevances = np.asarray([1.0, 2.0, 3.0, 4.0])
    distances = np.full(16, 11.0)
    np.fill_diagonal(distances.reshape(4, 4), 0.0)
    columns = [
        PLACE_LATS,
        PLACE_LNGS,
        relevances,
        distances,
        FRIEND_STARTS,
        FRIENDS,
        _i64(diary_times),
        diary_places.astype(np.int32),
        _i64(diary_starts),
        _i64(diary_ends),
    ]
    parameters = (0.6, 0.21, 0.2, START, END, 1800, 7 * 24 * HOUR, 2, 11)

    points = _core.model_sts_epr_simulate_agents_arrow(
        *(pa.array(column) for column in columns), *parameters, pa.array(_i64([1, 2])), by_relevance
    )

    _check_points(*(_values(column) for column in points))


def test_sts_epr_needs_a_window_of_at_least_a_second() -> None:
    empty, integers = pa.array([], pa.float64()), pa.array([], pa.int64())
    with pytest.raises(ValueError, match="indipendency_window"):
        _core.model_sts_epr_simulate_agents_arrow(
            empty,
            empty,
            empty,
            empty,
            integers,
            integers,
            integers,
            pa.array([], pa.int32()),
            integers,
            integers,
            0.6,
            0.21,
            0.2,
            START,
            END,
            0,
            HOUR,
            0,
        )
