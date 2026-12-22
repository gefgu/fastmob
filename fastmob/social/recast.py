"""RECAST: classify contacts between users and validate the classification.

The code path of `recast_from_staypoints`:

1. `_prepare` assigns the stays to the global locations and encodes users, places and times as integers.
2. The Rust kernel ``recast_classify`` builds one contact graph per UTC calendar day, aggregates them, and compares
   each contact with degree-preserving random copies of the same days.
3. `_result` turns the kernel output into a `RecastResult`.

`validate_recast_from_staypoints` follows the same path and also returns the compared distributions. Days, not a
time-window parameter, are the unit on purpose: the method looks for recurring daily encounters.
``min_minutes_for_encounter`` is only the co-presence needed for a contact on a day.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, NamedTuple

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.core import Locations, Staypoints
from fastmob.utils._common import (
    _as_arrow,
    _drop_null_datetimes,
    _factorize_arrow_values,
    _with_datetime_column,
)

if TYPE_CHECKING:
    from fastmob.utils._common import ColumnLike


class RecastClass(IntEnum):
    """Relationship classes defined by RECAST Algorithm 1."""

    FRIENDS = 0
    BRIDGES = 1
    ACQUAINTANCES = 2
    RANDOM = 3


@dataclass(frozen=True)
class RecastEventGraph:
    """One Arrow-backed, undirected event graph with integer node ids."""

    node_count: int
    edge_from: pa.Array
    edge_to: pa.Array


@dataclass(frozen=True)
class RecastTemporalGraph:
    """The contact graphs of consecutive days, packed into shared edge arrays.

    Attributes
    ----------
    node_count : int
        Number of users.
    node_ids : pyarrow.Array
        User id of each node.
    window_starts_ms : pyarrow.Array
        Start of each day (UTC midnight), in milliseconds since the epoch. Days without contacts are included.
    edge_offsets : pyarrow.Array
        Day ``i`` owns the edges ``edge_offsets[i]:edge_offsets[i + 1]``.
    edge_from : pyarrow.Array
        One end of each edge, as a node number.
    edge_to : pyarrow.Array
        The other end.
    """

    node_count: int
    node_ids: pa.Array
    window_starts_ms: pa.Array
    edge_offsets: pa.Array
    edge_from: pa.Array
    edge_to: pa.Array

    @property
    def time_steps(self) -> int:
        """Number of days."""
        return len(self.window_starts_ms)

    def event(self, index: int) -> RecastEventGraph:
        """Return the contact graph of time step ``index`` (one day), raising ``IndexError`` if out of range."""
        if not 0 <= index < self.time_steps:
            raise IndexError("event index out of range")
        start = self.edge_offsets[index].as_py()
        end = self.edge_offsets[index + 1].as_py()
        return RecastEventGraph(
            self.node_count, self.edge_from.slice(start, end - start), self.edge_to.slice(start, end - start)
        )


@dataclass(frozen=True)
class RecastResult:
    """One entry per pair of users that was ever in contact, and the settings used to classify them.

    Attributes
    ----------
    source_users : pyarrow.Array
        One user of each pair.
    target_users : pyarrow.Array
        The other user.
    edge_persistence : pyarrow.Array
        Share of days on which the pair was in contact.
    topological_overlap : pyarrow.Array
        Share of the pair's contacts that they have in common.
    classes : pyarrow.Array
        `RecastClass` code of each pair.
    persistence_threshold : float
        Persistence above this is high.
    overlap_threshold : float
        Overlap above this is high.
    p_rnd : float
        Setting passed by the caller.
    random_replicates : int
        Setting passed by the caller.
    seed : int
        Setting passed by the caller.
    min_minutes_for_encounter : int
        Setting passed by the caller.
    time_steps : int
        Number of days observed.
    """

    source_users: pa.Array
    target_users: pa.Array
    edge_persistence: pa.Array
    topological_overlap: pa.Array
    classes: pa.Array
    persistence_threshold: float
    overlap_threshold: float
    p_rnd: float
    random_replicates: int
    seed: int
    min_minutes_for_encounter: int
    time_steps: int

    @property
    def class_names(self) -> pa.Array:
        """Name of the class of each pair."""
        return pc.take(pa.array(["Friends", "Bridges", "Acquaintances", "Random"]), self.classes)

    def mask(self, relationship: RecastClass) -> pa.Array:
        """Return a boolean array that is true for the contacts classified as ``relationship``."""
        return pc.equal(self.classes, pa.scalar(int(relationship), pa.uint8()))


@dataclass(frozen=True)
class RecastClusteringComparison:
    """Cumulative clustering coefficients for observed G_t and T-RND G^R_t."""

    window_starts_ms: pa.Array
    observed: pa.Array
    random_mean: pa.Array
    random_std: pa.Array


@dataclass(frozen=True)
class RecastValidation:
    """Section 4/5 RECAST validation artifacts, all in Arrow arrays.

    ``*_null`` arrays are the pooled RND/T-RND distributions used to infer
    thresholds and plot the paper's CCDF diagnostics.  ``full_clustering``
    corresponds to Figure 3; ``random_only_clustering`` corresponds to Figure
    8 after retaining only edges classified as ``Random``.
    """

    classification: RecastResult
    graph: RecastTemporalGraph
    persistence_observed: pa.Array
    overlap_observed: pa.Array
    persistence_null: pa.Array
    overlap_null: pa.Array
    full_clustering: RecastClusteringComparison
    random_only_clustering: RecastClusteringComparison


@dataclass(frozen=True)
class _PreparedStaypoints:
    """Stays as the integer columns the kernels read: one row per stay, except ``node_ids`` (one per user)."""

    node_ids: pa.Array
    users: pa.Array
    locations: pa.Array
    starts: pa.Array
    ends: pa.Array

    @property
    def node_count(self) -> int:
        return len(self.node_ids)


class _ClassifyOutput(NamedTuple):
    """Values returned by the kernel ``recast_classify``, which ``recast_validate`` also returns first."""

    edge_from: ColumnLike
    edge_to: ColumnLike
    persistence: ColumnLike
    overlap: ColumnLike
    classes: ColumnLike
    persistence_threshold: float
    overlap_threshold: float
    time_steps: int


def _validate_options(min_minutes_for_encounter: int, p_rnd: float, random_replicates: int) -> int:
    """Check the RECAST settings and return the minimum contact duration in milliseconds."""
    if (
        not isinstance(min_minutes_for_encounter, int)
        or isinstance(min_minutes_for_encounter, bool)
        or min_minutes_for_encounter <= 0
    ):
        raise ValueError("min_minutes_for_encounter must be a positive integer")
    if not 0.0 <= p_rnd <= 1.0:
        raise ValueError("p_rnd must be between 0 and 1")
    if isinstance(random_replicates, bool) or random_replicates < 1:
        raise ValueError("random_replicates must be at least 1")
    return min_minutes_for_encounter * 60_000


def _prepare(staypoints: Staypoints, locations: Locations) -> _PreparedStaypoints:
    """Check the inputs and encode the stays for the kernels.

    1. Check that every stay's location is in the global catalogue.
    2. Drop stays with a missing user, location, start or end.
    3. Replace user and location ids with integer codes (users in sorted order) and times with milliseconds.
    """
    if not isinstance(staypoints, Staypoints):
        raise TypeError("RECAST requires a Staypoints instance")
    if not isinstance(locations, Locations) or locations.scope != "global":
        raise ValueError("RECAST requires global Locations")
    assigned = staypoints.associate_global_locations(locations)
    if assigned.finished_at_col is None:
        raise ValueError("RECAST requires Staypoints with finished_at timestamps")
    uid_col, start_col, end_col = assigned.uid_col, assigned.started_at_col, assigned.finished_at_col
    work = nw.from_native(assigned.df, eager_only=True).select([uid_col, "location_id", start_col, end_col])
    work = _drop_null_datetimes(work, start_col, end_col).drop_nulls()
    work = _with_datetime_column(work, start_col)
    work = _with_datetime_column(work, end_col)
    if len(work) == 0:
        return _PreparedStaypoints(
            pa.array([], type=pa.null()),
            pa.array([], type=pa.uint32()),
            pa.array([], type=pa.uint32()),
            pa.array([], type=pa.int64()),
            pa.array([], type=pa.int64()),
        )
    uid_input = _as_arrow(work.get_column(uid_col))
    uid_codes, uid_labels = _factorize_arrow_values(uid_input, sort=True)
    location_codes, _ = _factorize_arrow_values(_as_arrow(work.get_column("location_id")), sort=True, labels=False)
    return _PreparedStaypoints(
        uid_labels,
        pc.cast(uid_codes, pa.uint32()),
        pc.cast(location_codes, pa.uint32()),
        _as_arrow(work.get_column(start_col).dt.timestamp("ms").cast(nw.Int64)),
        _as_arrow(work.get_column(end_col).dt.timestamp("ms").cast(nw.Int64)),
    )


def _result(
    prepared: _PreparedStaypoints,
    values: _ClassifyOutput,
    *,
    min_minutes_for_encounter: int,
    p_rnd: float,
    random_replicates: int,
    seed: int,
) -> RecastResult:
    """Build the public result, replacing node numbers with user ids."""
    edge_from, edge_to, persistence, overlap, classes = map(
        pa.array, (values.edge_from, values.edge_to, values.persistence, values.overlap, values.classes)
    )
    return RecastResult(
        pc.take(prepared.node_ids, edge_from),
        pc.take(prepared.node_ids, edge_to),
        persistence,
        overlap,
        classes,
        float(values.persistence_threshold),
        float(values.overlap_threshold),
        p_rnd,
        random_replicates,
        seed,
        min_minutes_for_encounter,
        int(values.time_steps),
    )


def recast_from_staypoints(
    staypoints: Staypoints,
    locations: Locations,
    *,
    min_minutes_for_encounter: int = 5,
    p_rnd: float = 1e-3,
    random_replicates: int = 5,
    seed: int = 42,
) -> RecastResult:
    """Classify contacts as Friends, Bridges, Acquaintances or Random (the RECAST method).

    Each contact has a persistence (share of days it occurred) and a topological overlap (neighbourhood
    overlap). A value counts as high when it exceeds the ``1 - p_rnd`` quantile of the same quantity in
    degree-preserving randomized copies of the data. Friends have high persistence and high overlap, Bridges
    high persistence and low overlap, Acquaintances low persistence and high overlap, and Random neither.

    Parameters
    ----------
    staypoints : Staypoints
        Stays that carry a global ``location_id``.
    locations : Locations
        The global location catalogue.
    min_minutes_for_encounter : int, optional
        Minimum time overlap, in minutes, for a contact. Default 5.
    p_rnd : float, optional
        Tail probability of the null distributions used for the thresholds. Default 0.001.
    random_replicates : int, optional
        Number of randomized replicas of the period. Default 5.
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    RecastResult
        Per-contact ``classes`` (codes of ``RecastClass``), ``edge_persistence``, ``topological_overlap``, the two
        thresholds, and ``mask`` to select the contacts of one class.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.social import recast_from_staypoints
    >>> places = Locations(pd.DataFrame({"location_id": ["park"], "center_lat": [0.0], "center_lng": [0.0]}),
    ...                    scope="global")
    >>> stays = Staypoints(pd.DataFrame({
    ...     "uid": ["ann", "bob"], "location_id": "park", "lat": 0.0, "lng": 0.0,
    ...     "started_at": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 09:10"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 10:00", "2020-01-01 10:10"]),
    ... }))
    >>> result = recast_from_staypoints(stays, places)
    >>> result.source_users.to_pylist(), result.target_users.to_pylist(), result.time_steps
    (['ann'], ['bob'], 1)
    """
    min_contact_ms = _validate_options(min_minutes_for_encounter, p_rnd, random_replicates)
    prepared = _prepare(staypoints, locations)
    if prepared.node_count == 0:
        empty = pa.array([], type=pa.null())
        return RecastResult(
            empty,
            empty,
            pa.array([], type=pa.float64()),
            pa.array([], type=pa.float64()),
            pa.array([], type=pa.uint8()),
            1.0,
            1.0,
            p_rnd,
            random_replicates,
            seed,
            min_minutes_for_encounter,
            0,
        )
    from fastmob._core import recast_classify

    values = _ClassifyOutput(
        *recast_classify(
            prepared.node_count,
            prepared.users,
            prepared.locations,
            prepared.starts,
            prepared.ends,
            min_contact_ms,
            p_rnd,
            random_replicates,
            seed,
        )
    )
    return _result(
        prepared,
        values,
        min_minutes_for_encounter=min_minutes_for_encounter,
        p_rnd=p_rnd,
        random_replicates=random_replicates,
        seed=seed,
    )


def temporal_graph_from_staypoints(
    staypoints: Staypoints, locations: Locations, *, min_minutes_for_encounter: int = 5
) -> RecastTemporalGraph:
    """Build the daily contact graphs from staypoints and a global location catalogue, without classifying.

    Two users are in contact on a day when their stays at the same location overlap in time for at least
    ``min_minutes_for_encounter`` minutes.

    Parameters
    ----------
    staypoints : Staypoints
        Stays that carry a global ``location_id``.
    locations : Locations
        The global location catalogue.
    min_minutes_for_encounter : int, optional
        Minimum overlap, in minutes, for a contact. Default 5.

    Returns
    -------
    RecastTemporalGraph
        One contact graph per day; ``time_steps`` is the number of days and ``event(i)`` gives day ``i``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.social import temporal_graph_from_staypoints
    >>> places = Locations(pd.DataFrame({"location_id": ["park"], "center_lat": [0.0], "center_lng": [0.0]}),
    ...                    scope="global")
    >>> stays = Staypoints(pd.DataFrame({
    ...     "uid": ["ann", "bob"], "location_id": "park", "lat": 0.0, "lng": 0.0,
    ...     "started_at": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 09:10"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 10:00", "2020-01-01 10:10"]),
    ... }))
    >>> days = temporal_graph_from_staypoints(stays, places)
    >>> days.time_steps, days.event(0).edge_from.to_pylist(), days.event(0).edge_to.to_pylist()
    (1, [0], [1])
    """
    min_contact_ms = _validate_options(min_minutes_for_encounter, 1e-3, 1)
    prepared = _prepare(staypoints, locations)
    if prepared.node_count == 0:
        return RecastTemporalGraph(
            0,
            prepared.node_ids,
            pa.array([], type=pa.int64()),
            pa.array([0], type=pa.uint64()),
            pa.array([], type=pa.uint32()),
            pa.array([], type=pa.uint32()),
        )
    from fastmob._core import recast_event_graphs

    windows, offsets, edge_from, edge_to = recast_event_graphs(
        prepared.users, prepared.locations, prepared.starts, prepared.ends, min_contact_ms
    )
    return RecastTemporalGraph(
        prepared.node_count,
        prepared.node_ids,
        pa.array(windows),
        pa.array(offsets),
        pa.array(edge_from),
        pa.array(edge_to),
    )


def rnd(event_graph: RecastEventGraph, *, seed: int = 42) -> RecastEventGraph:
    """Generate one randomized copy of a daily contact graph (the paper's RND null model).

    Each node keeps about the number of contacts it had that day, but contacts are redrawn at random.

    Parameters
    ----------
    event_graph : RecastEventGraph
        The contact graph of one day, for example ``temporal_graph.event(i)``.
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    RecastEventGraph
        The randomized graph. Degrees are preserved in expectation, not exactly.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.social import rnd, temporal_graph_from_staypoints
    >>> places = Locations(pd.DataFrame({"location_id": ["park"], "center_lat": [0.0], "center_lng": [0.0]}),
    ...                    scope="global")
    >>> stays = Staypoints(pd.DataFrame({
    ...     "uid": ["ann", "bob"], "location_id": "park", "lat": 0.0, "lng": 0.0,
    ...     "started_at": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 09:10"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 10:00", "2020-01-01 10:10"]),
    ... }))
    >>> day = temporal_graph_from_staypoints(stays, places).event(0)
    >>> rnd(day).node_count
    2
    """
    if not isinstance(event_graph, RecastEventGraph):
        raise TypeError("rnd requires a RecastEventGraph")
    from fastmob._core import recast_rnd

    edge_from, edge_to = recast_rnd(event_graph.node_count, event_graph.edge_from, event_graph.edge_to, seed)
    return RecastEventGraph(event_graph.node_count, pa.array(edge_from), pa.array(edge_to))


def t_rnd(
    temporal_graph: RecastTemporalGraph, *, random_replicates: int = 5, seed: int = 42
) -> list[RecastTemporalGraph]:
    """Generate independent randomized replicas of every daily contact graph (the T-RND null model).

    Parameters
    ----------
    temporal_graph : RecastTemporalGraph
        The daily contact graphs.
    random_replicates : int, optional
        Number of independent replicas of the whole period. Default 5.
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    list of RecastTemporalGraph
        ``random_replicates`` randomized copies of the period.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.social import t_rnd, temporal_graph_from_staypoints
    >>> places = Locations(pd.DataFrame({"location_id": ["park"], "center_lat": [0.0], "center_lng": [0.0]}),
    ...                    scope="global")
    >>> stays = Staypoints(pd.DataFrame({
    ...     "uid": ["ann", "bob"], "location_id": "park", "lat": 0.0, "lng": 0.0,
    ...     "started_at": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 09:10"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 10:00", "2020-01-01 10:10"]),
    ... }))
    >>> days = temporal_graph_from_staypoints(stays, places)
    >>> [copy.time_steps for copy in t_rnd(days, random_replicates=3)]
    [1, 1, 1]
    """
    if not isinstance(temporal_graph, RecastTemporalGraph):
        raise TypeError("t_rnd requires a RecastTemporalGraph")
    _validate_options(1, 1e-3, random_replicates)
    from fastmob._core import recast_t_rnd

    return [
        RecastTemporalGraph(
            temporal_graph.node_count,
            temporal_graph.node_ids,
            *map(
                pa.array,
                recast_t_rnd(
                    temporal_graph.node_count,
                    temporal_graph.window_starts_ms,
                    temporal_graph.edge_offsets,
                    temporal_graph.edge_from,
                    temporal_graph.edge_to,
                    replica,
                    seed,
                ),
            ),
        )
        for replica in range(random_replicates)
    ]


def validate_recast_from_staypoints(
    staypoints: Staypoints,
    locations: Locations,
    *,
    min_minutes_for_encounter: int = 5,
    p_rnd: float = 1e-3,
    random_replicates: int = 5,
    seed: int = 42,
) -> RecastValidation:
    """Run the RECAST classifier and return it together with the validation distributions.

    It classifies as `recast_from_staypoints` does and also returns the observed and random (null) distributions of
    persistence, topological overlap and clustering, which are the data of the paper's diagnostic plots.

    Parameters
    ----------
    staypoints : Staypoints
        Stays that carry a global ``location_id``.
    locations : Locations
        The global location catalogue.
    min_minutes_for_encounter : int, optional
        Minimum time overlap, in minutes, for a contact. Default 5.
    p_rnd : float, optional
        Tail probability of the null distributions used for the thresholds. Default 0.001.
    random_replicates : int, optional
        Number of randomized replicas of the period. Default 5.
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    RecastValidation
        With ``classification``, ``graph``, ``persistence_observed``, ``persistence_null``, ``overlap_observed``,
        ``overlap_null``, ``full_clustering`` and ``random_only_clustering``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations, Staypoints
    >>> from fastmob.social import validate_recast_from_staypoints
    >>> places = Locations(pd.DataFrame({"location_id": ["park"], "center_lat": [0.0], "center_lng": [0.0]}),
    ...                    scope="global")
    >>> stays = Staypoints(pd.DataFrame({
    ...     "uid": ["ann", "bob"], "location_id": "park", "lat": 0.0, "lng": 0.0,
    ...     "started_at": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 09:10"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 10:00", "2020-01-01 10:10"]),
    ... }))
    >>> validation = validate_recast_from_staypoints(stays, places)
    >>> validation.persistence_observed.to_pylist()
    [1.0]
    """
    min_contact_ms = _validate_options(min_minutes_for_encounter, p_rnd, random_replicates)
    prepared = _prepare(staypoints, locations)
    if prepared.node_count == 0:
        result = recast_from_staypoints(
            staypoints,
            locations,
            min_minutes_for_encounter=min_minutes_for_encounter,
            p_rnd=p_rnd,
            random_replicates=random_replicates,
            seed=seed,
        )
        graph = temporal_graph_from_staypoints(
            staypoints, locations, min_minutes_for_encounter=min_minutes_for_encounter
        )
        empty = pa.array([], type=pa.float64())
        comparison = RecastClusteringComparison(graph.window_starts_ms, empty, empty, empty)
        return RecastValidation(result, graph, empty, empty, empty, empty, comparison, comparison)
    from fastmob._core import recast_validate

    values = recast_validate(
        prepared.node_count,
        prepared.users,
        prepared.locations,
        prepared.starts,
        prepared.ends,
        min_contact_ms,
        p_rnd,
        random_replicates,
        seed,
    )
    result = _result(
        prepared,
        _ClassifyOutput(*values[:8]),
        min_minutes_for_encounter=min_minutes_for_encounter,
        p_rnd=p_rnd,
        random_replicates=random_replicates,
        seed=seed,
    )
    (
        observed_persistence,
        observed_overlap,
        null_persistence,
        null_overlap,
        full_observed,
        full_random_mean,
        full_random_std,
        only_observed,
        only_random_mean,
        only_random_std,
        window_starts_ms,
        edge_offsets,
        edge_from,
        edge_to,
    ) = map(pa.array, values[8:])
    graph = RecastTemporalGraph(
        prepared.node_count, prepared.node_ids, window_starts_ms, edge_offsets, edge_from, edge_to
    )
    return RecastValidation(
        result,
        graph,
        observed_persistence,
        observed_overlap,
        null_persistence,
        null_overlap,
        RecastClusteringComparison(graph.window_starts_ms, full_observed, full_random_mean, full_random_std),
        RecastClusteringComparison(graph.window_starts_ms, only_observed, only_random_mean, only_random_std),
    )


for _item in (
    RecastClass,
    RecastEventGraph,
    RecastTemporalGraph,
    RecastResult,
    RecastClusteringComparison,
    RecastValidation,
    recast_from_staypoints,
    temporal_graph_from_staypoints,
    rnd,
    t_rnd,
    validate_recast_from_staypoints,
):
    _item.__module__ = "fastmob.social"
