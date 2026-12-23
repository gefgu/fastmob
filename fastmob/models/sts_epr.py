from __future__ import annotations

import datetime
import secrets
from collections.abc import Hashable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob import _core
from fastmob.constants import RELEVANCE, SECONDS_PER_DAY
from fastmob.core import Locations, TrajDataFrame

from ._outputs import _trajectory_frame
from ._social import _build_social_graph
from ._validation import epoch_seconds, require_model_locations
from .markov_diary_generator import MarkovDiaryGenerator


class STS_epr:
    """STS-EPR (Spatial, Temporal, and Social EPR) trajectory generator.

    STS-EPR extends `GeoSim` by incorporating a temporal diary (via
    `MarkovDiaryGenerator`) and a gravity-weighted individual exploration
    mechanism [CRP2020]. Each agent follows a pre-generated mobility diary that
    dictates *when* to move (home vs. away), while the social and EPR mechanisms
    determine *where* to go.

    **Action selection.** With probability
    :math:`P_{\\text{exp}} = \\rho S^{-\\gamma}` the agent explores a new location;
    otherwise it returns. With probability :math:`\\alpha` a social contact influences
    the destination (Social); with probability :math:`1 - \\alpha` the agent acts
    alone (Individual). Diary entries with ``abstract_location == 0`` always force a
    return to the home location.

    **Individual Exploration.** An unvisited location :math:`j \\neq i` other than home is
    selected with probability proportional to the gravity score:

    .. math::

        p_{ij} = \\frac{r_i r_j}{d_{ij}^2}

    where :math:`r_{i(j)}` is location relevance and :math:`d_{ij}` is the Haversine
    distance.

    **Social Exploration.** A social contact :math:`c` is selected with probability
    proportional to cosine mobility similarity. A location from
    :math:`\\text{exp}(a) \\cap \\text{ret}(c)` is chosen proportionally to
    :math:`c`'s visitation frequency.

    **Individual Return.** A previously visited location :math:`j \\in \\text{ret}(a)`
    is chosen with probability :math:`\\Pi_j = f_j`.

    **Social Return.** As in Social Exploration, but from
    :math:`\\text{ret}(a) \\cap \\text{ret}(c)`.

    Parameters
    ----------
    name : str, optional
        Human-readable label. The default is ``"STS-EPR"``.
    rho : float, optional
        Exploration parameter :math:`\\rho \\in (0, 1]`. The default is ``0.6``
        [SKWB2010].
    gamma : float, optional
        Return-penalty exponent :math:`\\gamma \\geq 0`. The default is ``0.21``
        [SKWB2010].
    alpha : float, optional
        Social influence probability :math:`\\alpha \\in [0, 1]`. The default is
        ``0.2`` [THSG2015].

    Attributes
    ----------
    name : str
        Human-readable label of this model instance.
    rho : float
        The exploration parameter :math:`\\rho`.
    gamma : float
        The return-penalty exponent :math:`\\gamma`.
    alpha : float
        The social influence probability :math:`\\alpha`.

    Notes
    -----
    The places are given as a global ``Locations`` catalogue with at least 3 locations and a relevance
    column. The `MarkovDiaryGenerator` must be fitted before being passed to `generate`; the diaries follow its
    ``granularity_minutes``.

    References
    ----------
    .. [PSRPGB2015] Pappalardo, L. et al. (2015). Returners and Explorers dichotomy
       in human mobility. *Nature Communications*, 6, 8166.
    .. [PSR2016] Pappalardo, L., Simini, F. & Rinzivillo, S. (2016). Human Mobility
       Modelling: exploration and preferential return meet the gravity model.
       *Procedia Computer Science*, 83.
    .. [SKWB2010] Song, C., Koren, T., Wang, P. & Barabási, A.-L. (2010). Modelling
       the scaling properties of human mobility. *Nature Physics*, 6, 818–823.
    .. [THSG2015] Toole, J. et al. (2015). Coupling Human Mobility and Social Ties.
       *Journal of the Royal Society Interface*, 12, 20141128.
    .. [CRP2020] Cornacchia, G., Rossetti, G. & Pappalardo, L. (2020). Modelling
       Human Mobility considering Spatial, Temporal and Social Dimensions.
    .. [PS2018] Pappalardo, L. & Simini, F. (2018). Data-driven generation of
       spatio-temporal routines in human mobility. *Data Mining and Knowledge
       Discovery*, 32, 787–829.

    See Also
    --------
    GeoSim, Ditras, MarkovDiaryGenerator

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import STS_epr, MarkovDiaryGenerator
    >>> places = pd.DataFrame(
    ...     {"tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1], "relevance": [5, 3, 2]}
    ... )
    >>> visits = pd.DataFrame({
    ...     "uid": [1] * 4,
    ...     "datetime": pd.date_range("2020-01-01", periods=4, freq="6h"),
    ...     "location": ["home", "work", "gym", "home"],
    ... })
    >>> diary = MarkovDiaryGenerator()
    >>> diary.fit(visits, n_individuals=1)
    >>> trajectory = STS_epr().generate(
    ...     pd.Timestamp("2020-01-01"),
    ...     pd.Timestamp("2020-01-08"),
    ...     Locations.from_tessellation(places),
    ...     diary,
    ...     social_graph=[("ann", "bob"), ("bob", "cat")],
    ...     random_state=0,
    ... )
    >>> sorted(set(trajectory["uid"]))
    ['ann', 'bob', 'cat']
    """

    def __init__(self, name: str = "STS-EPR", rho: float = 0.6, gamma: float = 0.21, alpha: float = 0.2) -> None:
        self.name = name
        self.rho = rho
        self.gamma = gamma
        self.alpha = alpha

    def generate(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        spatial_tessellation: Locations,
        diary_generator: MarkovDiaryGenerator,
        social_graph: str | list[tuple[Hashable, Hashable]] = "random",
        n_agents: int = 500,
        rsl: bool = False,
        distance_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        relevance_column: str | None = None,
        min_relevance: float = 0.1,
        dt_update_mobSim: float = 24 * 7,
        indipendency_window: float = 0.5,
        random_state: int | None = None,
    ) -> TrajDataFrame:
        """Simulate a socially connected population from ``start_date`` to ``end_date``.

        1. Take the coordinates and relevances of the locations.
        2. Build the friendship graph (`fastmob.models._social`).
        3. Draw one mobility diary per agent from ``diary_generator``, in time slots of its granularity.
        4. Simulate all agents in Rust (``fastmob-core/src/models/sts_epr.rs``).
        5. Name the agents after the users of the edge list and sort by user and time.

        Parameters
        ----------
        start_date : pandas.Timestamp or datetime
            Start time of the simulation. A naive one is read as UTC.
        end_date : pandas.Timestamp or datetime
            End time of the simulation. A naive one is read as UTC.
        spatial_tessellation : Locations
            Global catalogue of at least 3 locations with a relevance column.
        diary_generator : MarkovDiaryGenerator
            A fitted `MarkovDiaryGenerator` that supplies the temporal
            mobility diary for each agent.
        social_graph : ``"random"`` or list of (uid, uid) tuples, optional
            Social network for the agents.

            - ``"random"``: a random geometric graph on ``n_agents`` agents.
            - A list of ``(uid_a, uid_b)`` edge tuples: there is one agent per distinct uid and
              ``n_agents`` is ignored (but must still be positive).

            The default is ``"random"``.
        n_agents : int, optional
            Number of agents when ``social_graph="random"``. The default is ``500``.
        rsl : bool, optional
            If ``True``, the starting location for each agent is sampled with
            probability proportional to the location's relevance. If ``False``,
            it is chosen uniformly at random. The default is ``False``.
        distance_matrix : array-like of float or None, optional
            Pre-computed ``(n_locs, n_locs)`` distance matrix in kilometres. If
            ``None``, the Rust simulator uses cached gravity OD rows instead of a
            full matrix. The default is ``None``.
        relevance_column : str or None, optional
            Column of the locations used as relevance. The default is ``None``,
            which means ``"relevance"``.
        min_relevance : float, optional
            Value substituted for any zero-relevance location to avoid division by
            zero. The default is ``0.1``.
        dt_update_mobSim : float, optional
            Interval in hours between social-graph mobility-similarity updates.
            The default is ``168`` (one week).
        indipendency_window : float, optional
            Time window in hours before an agent's move can influence others.
            The default is ``0.5``.
        random_state : int or None, optional
            Random seed for reproducibility. The default is ``None``.

        Returns
        -------
        TrajDataFrame
            Synthetic trajectories with columns ``uid``, ``datetime``, ``lat``,
            and ``lng``, in the backend of the locations.

        Raises
        ------
        TypeError
            If ``diary_generator`` is not a `MarkovDiaryGenerator`, ``rsl`` is not a bool,
            ``spatial_tessellation`` is not a ``Locations`` catalogue, or ``social_graph`` is neither a string
            nor a list.
        ValueError
            If ``n_agents <= 0``, ``start_date > end_date``, the diary generator is not fitted, there are
            fewer than 3 locations, ``social_graph`` is an empty list, or it is a string other than
            ``"random"``.
        IndexError
            If the relevance column is not found in ``spatial_tessellation``.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.core import Locations
        >>> from fastmob.models import STS_epr, MarkovDiaryGenerator
        >>> visits = pd.DataFrame({
        ...     "uid": 1,
        ...     "datetime": pd.date_range("2020-01-01", periods=48, freq="h"),
        ...     "location": ([0] * 8 + [1] * 9 + [0] * 7) * 2,
        ... })
        >>> diary_generator = MarkovDiaryGenerator()
        >>> diary_generator.fit(visits, n_individuals=1)
        >>> places = pd.DataFrame({"tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1]})
        >>> locations = Locations.from_tessellation(places.assign(relevance=[1, 2, 3]))
        >>> trajectory = STS_epr().generate(
        ...     pd.Timestamp("2020-01-01"),
        ...     pd.Timestamp("2020-01-03"),
        ...     locations,
        ...     diary_generator,
        ...     n_agents=2,
        ...     random_state=0,
        ... )
        >>> sorted(set(trajectory["uid"]))
        [1, 2]
        """
        if not isinstance(diary_generator, MarkovDiaryGenerator):
            raise TypeError("Argument `diary_generator` should be of type MarkovDiaryGenerator.")
        if type(rsl) is not bool:
            raise TypeError("Argument `rsl` must be a bool.")
        if n_agents <= 0:
            raise ValueError("Argument 'n_agents' must be > 0.")
        if start_date > end_date:
            raise ValueError("Argument 'start_date' must be prior to 'end_date'.")
        if getattr(diary_generator, "_cdf_matrix_flat", None) is None:
            raise ValueError("diary_generator has not been fitted. Call fit() first.")

        prepared = require_model_locations(spatial_tessellation)
        tessellation = prepared.frame
        if len(tessellation) < 3:
            raise ValueError("Argument `spatial_tessellation` must contain at least 3 tiles.")
        lats = prepared.latitudes
        lngs = prepared.longitudes

        column = relevance_column if relevance_column is not None else RELEVANCE
        if column not in tessellation.columns:
            raise IndexError(f"Column '{column}' not found in spatial_tessellation.")
        relevances = prepared.values(column)
        relevances = pc.if_else(pc.equal(relevances, 0.0), pa.scalar(float(min_relevance)), relevances)

        if distance_matrix is not None:
            flat_distances = pa.array([distance for row in distance_matrix for distance in row], type=pa.float64())
        else:
            flat_distances = pa.array([], type=pa.float64())

        start_ts = epoch_seconds(start_date)
        end_ts = epoch_seconds(end_date)
        slots_per_day = getattr(diary_generator, "_slots_per_day", 24)
        total_slots = (end_ts - start_ts) // (SECONDS_PER_DAY // slots_per_day)
        indipendency_window_s = int(indipendency_window * 3600)
        dt_update_s = int(dt_update_mobSim * 3600)
        seed = int(random_state) if random_state is not None else None

        graph = _build_social_graph(social_graph, n_agents, seed)
        diary_seed = seed if seed is not None else secrets.randbits(31)
        # The diary of agent `i` is the slice `diary_starts[i]:diary_ends[i]` of the two flat arrays.
        diary_timestamps, diary_locations, diary_starts, diary_ends = _core.markov_diary_batch_generate_arrow(
            diary_generator._cdf_matrix_flat,
            total_slots,
            start_ts,
            graph.n_agents,
            diary_seed,
            slots_per_day,
        )
        agent_ids, lats_out, lngs_out, timestamps = _core.model_sts_epr_simulate_agents_arrow(
            lats,
            lngs,
            relevances,
            flat_distances,
            graph.neighbor_starts,
            graph.neighbors,
            diary_timestamps,
            diary_locations,
            pa.array(diary_starts, type=pa.int64()),
            pa.array(diary_ends, type=pa.int64()),
            float(self.rho),
            float(self.gamma),
            float(self.alpha),
            start_ts,
            end_ts,
            indipendency_window_s,
            dt_update_s,
            graph.n_agents,
            seed,
            None,  # starting locations: the kernel picks them, weighted by relevance when `rsl`
            rsl,
        )
        return _trajectory_frame(
            graph.agent_uids(agent_ids), lats_out, lngs_out, timestamps, tessellation.implementation
        )
