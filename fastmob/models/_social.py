"""The friendship graph between agents, used by `GeoSim` and `STS_epr`."""

from __future__ import annotations

import secrets
from collections.abc import Hashable
from typing import NamedTuple

import pyarrow as pa

from fastmob import _core

# Two agents of the random graph are friends when their random points in the unit square are this close.
_RANDOM_GRAPH_RADIUS = 0.5


class _SocialGraph(NamedTuple):
    """A friendship graph in compressed sparse row form, as the Rust simulators read it.

    The friends of agent ``i`` are ``neighbors[neighbor_starts[i]:neighbor_starts[i + 1]]``.
    """

    neighbor_starts: pa.Array
    neighbors: pa.Array
    n_agents: int
    uids: list[Hashable] | None
    """User of each agent, or None when the agents have no names of their own."""

    def agent_uids(self, agent_ids: pa.Array) -> list[Hashable]:
        """Name the agents of a simulation result.

        Parameters
        ----------
        agent_ids : pyarrow.Array
            Agent number of each output row; the kernels number agents from 1.

        Returns
        -------
        list
            The user of each row, or the agent numbers themselves without ``uids``.
        """
        numbers = agent_ids.to_pylist()
        if self.uids is None:
            return numbers
        return [self.uids[int(number) - 1] for number in numbers]


def _build_social_graph(
    social_graph: str | list[tuple[Hashable, Hashable]], n_agents: int, seed: int | None
) -> _SocialGraph:
    """Build the friendship graph from a model's ``social_graph`` argument.

    1. ``"random"`` gives a random geometric graph on ``n_agents`` agents.
    2. A list of edges gives one agent per distinct user, in sorted order; ``n_agents`` is then ignored.

    Parameters
    ----------
    social_graph : "random" or list of tuple
        ``(uid_a, uid_b)`` friendships, or ``"random"``.
    n_agents : int
        Number of agents of the random graph.
    seed : int or None
        Seed of the random graph; None draws one.

    Returns
    -------
    _SocialGraph
        The graph in compressed sparse row form.

    Raises
    ------
    ValueError
        If ``social_graph`` is another string or an empty list.
    TypeError
        If it is neither a string nor a list.

    Examples
    --------
    >>> graph = _build_social_graph([("ann", "bob")], n_agents=500, seed=0)
    >>> graph.n_agents, graph.uids
    (2, ['ann', 'bob'])
    """
    if isinstance(social_graph, str):
        if social_graph != "random":
            raise ValueError("When `social_graph` is a str it must be 'random'.")
        graph_seed = seed if seed is not None else secrets.randbits(31)
        neighbor_starts, neighbors = _core.model_social_graph_random_geometric_arrow(
            n_agents, _RANDOM_GRAPH_RADIUS, graph_seed
        )
        return _SocialGraph(neighbor_starts, neighbors, n_agents, None)

    if not isinstance(social_graph, list):
        raise TypeError("Argument `social_graph` should be a string or a list.")
    if len(social_graph) == 0:
        raise ValueError("Argument `social_graph` cannot be an empty list.")
    uids = sorted({uid for edge in social_graph for uid in edge})
    agent_of_uid = {uid: agent for agent, uid in enumerate(uids)}
    sources = pa.array([agent_of_uid[a] for a, _ in social_graph], type=pa.int64())
    destinations = pa.array([agent_of_uid[b] for _, b in social_graph], type=pa.int64())
    neighbor_starts, neighbors = _core.model_social_graph_edges_to_csr_arrow(sources, destinations, len(uids))
    return _SocialGraph(neighbor_starts, neighbors, len(uids), uids)
