from __future__ import annotations

import datetime
from collections.abc import Hashable

from fastmob import _core
from fastmob.core import Locations, TrajDataFrame

from ._outputs import _trajectory_frame
from ._social import _build_social_graph
from ._validation import epoch_seconds, require_model_locations, require_positive_finite


class GeoSim:
    """GeoSim social trajectory generator.

    GeoSim generates synthetic individual mobility trajectories by combining the EPR
    exploration/return mechanism with a social influence layer [THSG2015]. Each
    agent is embedded in a social network, and with probability :math:`\\alpha` it
    consults a social contact when choosing its next location.

    **Waiting time choice.** The time :math:`\\Delta t` between moves is drawn from:

    .. math::

        P(\\Delta t) \\sim \\Delta t^{-1-\\beta} \\exp(-\\Delta t/\\tau).

    **Action selection.** With probability
    :math:`P_{\\text{exp}} = \\rho S^{-\\gamma}`, where :math:`S` is the number of
    distinct previously visited locations, the agent explores a new location;
    otherwise it returns. At that point, with probability :math:`\\alpha` a social
    contact influences the location choice (Social); with probability
    :math:`1 - \\alpha` the agent acts alone (Individual).

    **Individual Exploration.** An unvisited location is selected uniformly at
    random from the set :math:`\\text{exp}(a)` of all unvisited locations for agent
    :math:`a`. The set :math:`S` grows by 1.

    **Social Exploration.** A social contact :math:`c` is selected with probability
    proportional to the cosine mobility similarity between :math:`a` and :math:`c`.
    A location is then selected from :math:`\\text{exp}(a) \\cap \\text{ret}(c)` with
    probability proportional to :math:`c`'s visitation frequency. The set :math:`S`
    grows by 1.

    **Individual Return.** A previously visited location :math:`j \\in \\text{ret}(a)`
    is selected with probability proportional to its visitation frequency
    :math:`\\Pi_j = f_j`.

    **Social Return.** A social contact :math:`c` is selected (as in Social
    Exploration). A location from :math:`\\text{ret}(a) \\cap \\text{ret}(c)` is
    selected proportionally to :math:`c`'s visitation frequency.

    Parameters
    ----------
    name : str, optional
        Human-readable label. The default is ``"GeoSim"``.
    rho : float, optional
        Exploration parameter :math:`\\rho \\in (0, 1]`. The default is ``0.6``
        [SKWB2010].
    gamma : float, optional
        Return-penalty exponent :math:`\\gamma \\geq 0`. The default is ``0.21``
        [SKWB2010].
    alpha : float, optional
        Social influence probability :math:`\\alpha \\in [0, 1]`. The default is
        ``0.2`` [THSG2015].
    beta : float, optional
        Waiting-time tail exponent :math:`\\beta`. The default is ``0.8``
        [SKWB2010].
    tau : float, optional
        Waiting-time scale :math:`\\tau` in hours. The default is ``17``
        [SKWB2010].
    min_wait_time_hours : float, optional
        Minimum waiting time between moves, in hours. The default is ``1``.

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
    beta : float
        The waiting-time tail exponent :math:`\\beta`.
    tau : float
        The waiting-time scale :math:`\\tau` (in hours).
    min_wait_time_hours : float
        Minimum waiting time in hours.

    Notes
    -----
    The places are given as a global ``Locations`` catalogue (``Locations.from_tessellation`` builds one from a
    table with a tile id and a latitude and longitude, or a geometry column).

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import GeoSim
    >>> places = pd.DataFrame({"tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1]})
    >>> trajectory = GeoSim().generate(
    ...     pd.Timestamp("2020-01-01"),
    ...     pd.Timestamp("2020-01-08"),
    ...     Locations.from_tessellation(places),
    ...     social_graph=[("ann", "bob"), ("bob", "cat")],
    ...     random_state=0,
    ... )
    >>> sorted(set(trajectory["uid"]))
    ['ann', 'bob', 'cat']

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

    See Also
    --------
    EPR, SpatialEPR, Ditras, STS_epr
    """

    def __init__(
        self,
        name: str = "GeoSim",
        rho: float = 0.6,
        gamma: float = 0.21,
        alpha: float = 0.2,
        beta: float = 0.8,
        tau: float = 17,
        min_wait_time_hours: float = 1,
    ) -> None:
        require_positive_finite("tau", tau)
        require_positive_finite("min_wait_time_hours", min_wait_time_hours)
        self.name = name
        self.rho = rho
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.tau = tau
        self.min_wait_time_hours = min_wait_time_hours

    def generate(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        spatial_tessellation: Locations,
        social_graph: str | list[tuple[Hashable, Hashable]] = "random",
        n_agents: int = 500,
        dt_update_mobSim: float = 24 * 7,
        indipendency_window: float = 0.5,
        random_state: int | None = None,
    ) -> TrajDataFrame:
        """Simulate a socially connected population from ``start_date`` to ``end_date``.

        1. Take the coordinates of the locations.
        2. Build the friendship graph (`fastmob.models._social`).
        3. Simulate all agents in Rust (``fastmob-core/src/models/geosim.rs``).
        4. Name the agents after the users of the edge list and sort by user and time.

        Parameters
        ----------
        start_date : pandas.Timestamp or datetime
            Start time of the simulation. A naive one is read as UTC.
        end_date : pandas.Timestamp or datetime
            End time of the simulation. A naive one is read as UTC.
        spatial_tessellation : Locations
            Global catalogue of at least 2 locations.
        social_graph : ``"random"`` or list of (uid, uid) tuples, optional
            Social network for the simulated agents.

            - ``"random"``: a random geometric graph on ``n_agents`` agents.
            - A list of ``(uid_a, uid_b)`` edge tuples: there is one agent per distinct uid and
              ``n_agents`` is ignored (but must still be positive).

            The default is ``"random"``.
        n_agents : int, optional
            Number of agents when ``social_graph="random"``. The default is ``500``.
        dt_update_mobSim : float, optional
            Interval in hours between social-graph mobility-similarity updates.
            The default is ``168`` (one week).
        indipendency_window : float, optional
            Time window in hours that must elapse before an agent's move can affect
            other agents' social choices. The default is ``0.5``.
        random_state : int or None, optional
            Random seed for reproducibility. The default is ``None``.

        Returns
        -------
        TrajDataFrame
            Synthetic trajectories with columns ``uid``, ``datetime``, ``lat``,
            and ``lng``, in the backend of the locations.

        Raises
        ------
        ValueError
            If ``n_agents <= 0``, ``start_date > end_date``, there are fewer than 2 locations,
            ``social_graph`` is an empty list, or it is a string other than ``"random"``.
        TypeError
            If ``spatial_tessellation`` is not a ``Locations`` catalogue, or ``social_graph`` is neither a
            string nor a list.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.core import Locations
        >>> from fastmob.models import GeoSim
        >>> places = pd.DataFrame(
        ...     {"tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1], "relevance": [5, 3, 2]}
        ... )
        >>> locations = Locations.from_tessellation(places)

        >>> trajectory = GeoSim().generate(
        ...     pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-08"), locations, n_agents=4, random_state=0
        ... )
        >>> trajectory["uid"].nunique()
        4
        """
        if n_agents <= 0:
            raise ValueError("Argument 'n_agents' must be > 0.")
        if start_date > end_date:
            raise ValueError("Argument 'start_date' must be prior to 'end_date'.")

        prepared = require_model_locations(spatial_tessellation)
        if len(prepared.frame) < 2:
            raise ValueError("Argument `spatial_tessellation` must contain at least 2 tiles.")
        lats = prepared.latitudes
        lngs = prepared.longitudes

        start_ts = epoch_seconds(start_date)
        end_ts = epoch_seconds(end_date)
        indipendency_window_s = int(indipendency_window * 3600)
        dt_update_s = int(dt_update_mobSim * 3600)
        seed = int(random_state) if random_state is not None else None

        graph = _build_social_graph(social_graph, n_agents, seed)
        agent_ids, lats_out, lngs_out, timestamps = _core.model_geosim_simulate_agents_arrow(
            lats,
            lngs,
            graph.neighbor_starts,
            graph.neighbors,
            float(self.rho),
            float(self.gamma),
            float(self.alpha),
            float(self.beta),
            require_positive_finite("tau", self.tau),
            require_positive_finite("min_wait_time_hours", self.min_wait_time_hours),
            start_ts,
            end_ts,
            indipendency_window_s,
            dt_update_s,
            graph.n_agents,
            seed,
        )
        return _trajectory_frame(
            graph.agent_uids(agent_ids), lats_out, lngs_out, timestamps, prepared.frame.implementation
        )
