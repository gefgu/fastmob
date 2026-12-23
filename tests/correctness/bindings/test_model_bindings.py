"""The model kernels of `fastmob._core`, including the NumPy variants the package does not call."""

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

    assert _core.model_social_graph_edges_to_csr(sources, destinations, 3) == ([0, 1, 3, 4], [1, 0, 2, 1])
    starts, neighbors = _core.model_social_graph_edges_to_csr_arrow(pa.array(sources), pa.array(destinations), 3)
    assert (_values(starts), _values(neighbors)) == ([0, 1, 3, 4], [1, 0, 2, 1])


@pytest.mark.parametrize(("radius", "degree"), [(0.0, 0), (2.0, 4)])
def test_random_geometric_graph(radius, degree) -> None:
    # No two points of the unit square are 2 apart, so that radius links everyone.
    starts, neighbors = _core.model_social_graph_random_geometric(5, radius, 1)

    assert starts == [degree * node for node in range(6)]
    assert neighbors == [other for node in range(5) for other in range(5) if degree and other != node]
    arrow_starts, arrow_neighbors = _core.model_social_graph_random_geometric_arrow(5, radius, 1)
    assert (_values(arrow_starts), _values(arrow_neighbors)) == (starts, neighbors)


def test_diary_chain_counts_transitions_between_home_and_away() -> None:
    # Two slots a day give the states (slot 0 away, slot 0 home, slot 1 away, slot 1 home).
    # Ranks: 1 is home. The day reads home, home, away, away, home.
    values = np.asarray([1, 1, 2, 2, 1], dtype=np.uint64)

    counts = _core.markov_diary_update_chain(values, 0, np.zeros(16), slots_per_day=2)

    expected = np.zeros((4, 4))
    expected[1, 3] = 1  # home at slot 0 -> home at slot 1
    expected[3, 2] = 1  # home at slot 1 -> a stay of two slots, ending in slot 1, away
    expected[2, 1] = 1  # away at slot 1 -> home at slot 0
    assert counts.reshape(4, 4).tolist() == expected.tolist()


def test_diary_rows_are_normalized_then_accumulated() -> None:
    counts = np.zeros(16)
    counts[:4] = [1.0, 3.0, 0.0, 0.0]

    probabilities = _core.markov_diary_normalize(counts, slots_per_day=2)
    cumulative = _core.markov_diary_build_cdf(probabilities, slots_per_day=2)

    assert probabilities.reshape(4, 4)[0].tolist() == [0.25, 0.75, 0.0, 0.0]
    assert cumulative.reshape(4, 4)[0].tolist() == [0.25, 1.0, 1.0, 1.0]
    assert not probabilities[4:].any() and not cumulative[4:].any()


@pytest.mark.parametrize("slots", [0, 86401])
def test_a_day_cannot_be_cut_into_that_many_slots(slots) -> None:
    with pytest.raises(ValueError, match="slots_per_day"):
        _core.markov_diary_normalize(np.zeros(4), slots_per_day=slots)


def _fitted() -> np.ndarray:
    """A chain fitted on one user alternating home and work every hour for ten days."""
    hours = np.arange(240)
    users = _i64(np.zeros(240))
    timestamps = _i64((START + hours * HOUR) * 1_000_000_000)
    locations = _i64(hours % 2)

    cdf = _core.markov_diary_fit_from_arrays(users, timestamps, locations, 1, slots_per_day=24)
    arrow = _core.markov_diary_fit_from_arrow(
        pa.array(users), pa.array(timestamps), pa.array(locations), 1, slots_per_day=24
    )

    assert _values(arrow) == cdf.tolist()
    return cdf


def test_diaries_from_numpy_and_arrow_are_the_same() -> None:
    cdf = _fitted()
    assert cdf.shape == (48 * 48,)
    assert set(np.round(cdf, 9)) <= {0.0, 1.0}  # every transition observed is certain

    timestamps, locations, starts, ends = _core.markov_diary_batch_generate(cdf, 48, START, 3, 7)
    arrow = _core.markov_diary_batch_generate_arrow(pa.array(cdf), 48, START, 3, 7)

    assert _values(arrow[0]) == timestamps.tolist() and _values(arrow[1]) == locations.tolist()
    assert (list(arrow[2]), list(arrow[3])) == (starts, ends)
    assert starts == [0, ends[0], ends[1]] and ends[2] == len(timestamps)
    assert timestamps[0] == START and locations.min() >= 0


def test_one_diary_is_reproducible() -> None:
    cdf = _fitted()

    first = _core.markov_diary_generate(cdf, 48, START, 7)
    second = _core.markov_diary_generate(cdf, 48, START, 7)

    assert first[0].tolist() == second[0].tolist() and first[1].tolist() == second[1].tolist()
    assert first[0][0] == START and np.all(np.diff(first[0]) > 0)
    assert len(first[0]) == len(first[1])


def test_without_a_chain_agents_stay_home() -> None:
    timestamps, locations, starts, ends = _core.markov_diary_batch_generate(None, 24, START, 2, 7)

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


def test_geosim_from_numpy_and_arrow_are_the_same() -> None:
    starting = _i64([1, 2])
    parameters = (0.6, 0.21, 0.2, 0.55, 17.0, 0.3, START, END, 1800, 7 * 24 * HOUR, 2, 11)

    points = _core.model_geosim_simulate_agents(PLACE_LATS, PLACE_LNGS, FRIEND_STARTS, FRIENDS, *parameters, starting)
    arrow = _core.model_geosim_simulate_agents_arrow(
        pa.array(PLACE_LATS),
        pa.array(PLACE_LNGS),
        pa.array(FRIEND_STARTS),
        pa.array(FRIENDS),
        *parameters,
        pa.array(starting),
    )

    assert [column.tolist() for column in points] == [_values(column) for column in arrow]
    _check_points(*(column.tolist() for column in points))


@pytest.mark.parametrize("by_relevance", [False, True])
def test_sts_epr_from_numpy_and_arrow_are_the_same(by_relevance) -> None:
    diary_times, diary_places, diary_starts, diary_ends = _core.markov_diary_batch_generate(_fitted(), 48, START, 2, 7)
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
        diary_times,
        diary_places,
        _i64(diary_starts),
        _i64(diary_ends),
    ]
    parameters = (0.6, 0.21, 0.2, START, END, 1800, 7 * 24 * HOUR, 2, 11)
    starting = _i64([1, 2])

    points = _core.model_sts_epr_simulate_agents(*columns, *parameters, starting, by_relevance)
    arrow = _core.model_sts_epr_simulate_agents_arrow(
        *(pa.array(column) for column in columns), *parameters, pa.array(starting), by_relevance
    )

    assert [column.tolist() for column in points] == [_values(column) for column in arrow]
    _check_points(*(column.tolist() for column in points))


def test_sts_epr_needs_a_window_of_at_least_a_second() -> None:
    empty = np.zeros(0)
    integers = _i64([])
    with pytest.raises(ValueError, match="indipendency_window"):
        _core.model_sts_epr_simulate_agents(
            empty,
            empty,
            empty,
            empty,
            integers,
            integers,
            integers,
            np.zeros(0, np.int32),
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
