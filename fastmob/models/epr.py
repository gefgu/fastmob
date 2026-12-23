"""Exploration and Preferential Return (EPR) trajectory generators.

All four classes run the same way: `EPR.generate` (or `Ditras.generate`) reads the coordinates and relevances of
a ``Locations`` catalogue, simulates every agent in Rust (``fastmob-core/src/models/epr.rs`` and ``ditras.rs``)
and returns a `TrajDataFrame`.
"""

from __future__ import annotations

import datetime
import secrets
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob import _core
from fastmob.constants import RELEVANCE, SECONDS_PER_DAY
from fastmob.core import Locations, TrajDataFrame
from fastmob.utils._common import _present_mask

from ._outputs import _trajectory_frame
from ._validation import epoch_seconds, require_model_locations, require_positive_finite
from .gravity import Gravity
from .markov_diary_generator import MarkovDiaryGenerator

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


def _require_starting_locations(starting_locations: Sequence[int] | None, n_agents: int) -> None:
    """Raise ``IndexError`` when starting locations are given for fewer than ``n_agents`` agents."""
    if starting_locations is not None and len(starting_locations) < n_agents:
        raise IndexError("The number of starting locations is smaller than the number of agents.")


def _require_non_negative_seed(random_state: int | None) -> None:
    """Raise ``ValueError`` for a negative seed, which the kernels cannot take."""
    if random_state is not None and int(random_state) < 0:
        raise ValueError("random_state must be a non-negative integer.")


class EPR:
    """Exploration and Preferential Return (EPR) trajectory generator.

    The EPR model generates synthetic individual mobility trajectories based on
    two competing mechanisms drawn from empirical observations of human travel
    patterns [SKWB2010]:

    **Waiting time choice.** The time :math:`\\Delta t` between consecutive moves
    is drawn from a truncated power law:

    .. math::

        P(\\Delta t) \\sim \\Delta t^{-1-\\beta} \\exp(-\\Delta t / \\tau).

    **Action selection.** With probability :math:`P_{\\text{new}} = \\rho S^{-\\gamma}`,
    where :math:`S` is the number of distinct previously visited locations, the agent
    explores; otherwise it returns to a previously visited location. While only one
    location has been visited it always explores.

    **Exploration.** The destination :math:`j \\neq i` is chosen with probability
    proportional to the gravity-model score :math:`p_{ij}` derived from
    ``gravity_singly``. It may be a location visited before.

    **Return.** A previously visited location :math:`i`, other than the current one, is chosen with
    probability proportional to its visitation frequency :math:`\\Pi_i = f_i`.

    This class is the base for `DensityEPR`, `SpatialEPR`, and
    `Ditras`.

    Parameters
    ----------
    name : str, optional
        Human-readable label for this model instance. The default is
        ``"EPR model"``.
    rho : float, optional
        Exploration parameter :math:`\\rho \\in (0, 1]` in
        :math:`P_{\\text{new}} = \\rho S^{-\\gamma}`. Controls the overall tendency
        to explore new locations. The default is ``0.6`` [SKWB2010].
    gamma : float, optional
        Return-penalty exponent :math:`\\gamma \\geq 0` in
        :math:`P_{\\text{new}} = \\rho S^{-\\gamma}`. Larger values cause agents to
        return more frequently as they accumulate visited locations. The default is
        ``0.21`` [SKWB2010].
    beta : float, optional
        Tail exponent :math:`\\beta` of the waiting-time distribution. The default
        is ``0.8`` [SKWB2010].
    tau : float, optional
        Characteristic time scale :math:`\\tau` (in hours) of the waiting-time
        distribution. The default is ``17`` [SKWB2010].
    min_wait_time_minutes : float, optional
        Minimum waiting time between two moves, in minutes. The default is ``20``.

    Attributes
    ----------
    name : str
        Human-readable label of this model instance.
    rho : float
        The exploration parameter :math:`\\rho`.
    gamma : float
        The return-penalty exponent :math:`\\gamma`.
    beta : float
        The waiting-time tail exponent :math:`\\beta`.
    tau : float
        The waiting-time scale :math:`\\tau` (in hours).
    min_wait_time : float
        Minimum waiting time in hours (``min_wait_time_minutes / 60``).
    spatial_tessellation_ : dataframe or None
        The table of locations used in the last ``generate()`` call.
    trajectories_ : list
        Always empty; the trajectories are only returned by ``generate()``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import EPR
    >>> places = pd.DataFrame({
    ...     "tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1], "relevance": [1, 2, 3]
    ... })
    >>> trajectory = EPR().generate(
    ...     pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-08"), Locations.from_tessellation(places),
    ...     n_agents=2, random_state=0,
    ... )
    >>> list(trajectory.columns)
    ['uid', 'datetime', 'lat', 'lng']

    References
    ----------
    .. [SKWB2010] Song, C., Koren, T., Wang, P. & Barabási, A.-L. (2010). Modelling
       the scaling properties of human mobility. *Nature Physics*, 6, 818–823.

    See Also
    --------
    DensityEPR, SpatialEPR, Ditras
    """

    def __init__(
        self,
        name: str = "EPR model",
        rho: float = 0.6,
        gamma: float = 0.21,
        beta: float = 0.8,
        tau: float = 17,
        min_wait_time_minutes: float = 20,
    ) -> None:
        require_positive_finite("tau", tau)
        require_positive_finite("min_wait_time_minutes", min_wait_time_minutes)
        self._name = name
        self._rho = rho
        self._gamma = gamma
        self._tau = tau
        self._beta = beta
        self._min_wait_time = min_wait_time_minutes / 60.0
        # Set by `generate`.
        self._spatial_tessellation: IntoDataFrame | None = None
        self.latitudes: pa.Array | None = None
        self.longitudes: pa.Array | None = None
        self.relevances: pa.Array | None = None
        self.gravity_singly: Gravity | None = None
        self._trajectories_: list = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def tau(self) -> float:
        return self._tau

    @property
    def beta(self) -> float:
        return self._beta

    @property
    def min_wait_time(self) -> float:
        return self._min_wait_time

    @property
    def spatial_tessellation_(self) -> IntoDataFrame | None:
        return self._spatial_tessellation

    @property
    def trajectories_(self) -> list:
        return self._trajectories_

    def generate(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        spatial_tessellation: Locations,
        gravity_singly: Gravity | None = None,
        n_agents: int = 1,
        starting_locations: Sequence[int] | None = None,
        relevance_column: str | None = RELEVANCE,
        random_state: int | None = None,
    ) -> TrajDataFrame:
        """Simulate agents from ``start_date`` to ``end_date``.

        1. Check the arguments and pick the gravity model (`_set_gravity`).
        2. Read coordinates and relevances from the locations (`_load_locations`).
        3. Simulate all agents in parallel in Rust (``fastmob-core/src/models/epr.rs``).
        4. Sort the rows by agent and time.

        Parameters
        ----------
        start_date : pandas.Timestamp or datetime
            Start time of the simulation. A naive one is read as UTC.
        end_date : pandas.Timestamp or datetime
            End time of the simulation. A naive one is read as UTC.
        spatial_tessellation : Locations
            Global catalogue of the places agents can visit.
        gravity_singly : Gravity or None, optional
            A singly constrained `Gravity` model used to derive
            origin–destination trip probabilities. If ``None``, a default
            ``Gravity(gravity_type="singly constrained")`` is created automatically.
            The default is ``None``.
        n_agents : int, optional
            Number of agents to simulate. The default is ``1``.
        starting_locations : list of int or None, optional
            Row position in the locations of each agent's start, at least one per
            agent. If ``None``, starting locations are chosen uniformly
            at random. The default is ``None``.
        relevance_column : str or None, optional
            Column of the locations used as relevance for the gravity model; missing
            values count as 0. None treats all locations as equally relevant. The
            default is ``"relevance"``.
        random_state : int or None, optional
            Seed for the random number generator, enabling reproducible results.
            The default is ``None`` (non-deterministic).

        Returns
        -------
        TrajDataFrame
            Synthetic trajectories with columns ``uid``, ``datetime``, ``lat``,
            and ``lng``, one row per recorded position, in the backend of the
            locations. ``parameters`` records the arguments.

        Raises
        ------
        IndexError
            If ``starting_locations`` is provided and has fewer entries than
            ``n_agents``.
        TypeError
            If ``gravity_singly`` is not a `Gravity` instance, or ``spatial_tessellation`` is not a
            ``Locations`` catalogue.
        AttributeError
            If ``gravity_singly`` is a `Gravity` instance but its
            ``gravity_type`` is not ``"singly constrained"``.
        ValueError
            If ``random_state`` is negative or the relevance column is missing.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.core import Locations
        >>> from fastmob.models import EPR
        >>> places = pd.DataFrame(
        ...     {"tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1], "relevance": [5, 3, 2]}
        ... )
        >>> locations = Locations.from_tessellation(places)

        >>> trajectory = EPR().generate(
        ...     pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-08"), locations, n_agents=2, random_state=0
        ... )
        >>> sorted(set(trajectory["uid"].tolist()))
        [1, 2]
        """
        _require_starting_locations(starting_locations, n_agents)
        self._set_gravity(gravity_singly)
        parameters = self._run_parameters(
            start_date, end_date, gravity_singly, n_agents, relevance_column, random_state
        )
        _require_non_negative_seed(random_state)

        self._trajectories_ = []
        backend = self._load_locations(spatial_tessellation, relevance_column)
        agent_ids, lats, lngs, timestamps = _core.model_epr_simulate_agents_arrow(
            self.latitudes,
            self.longitudes,
            self.relevances,
            float(self._rho),
            float(self._gamma),
            float(self._beta),
            float(self._tau),
            float(self._min_wait_time),
            epoch_seconds(start_date),
            epoch_seconds(end_date),
            *self._gravity_kernel_args(),
            int(n_agents),
            None if random_state is None else int(random_state),
            None if starting_locations is None else pa.array(starting_locations, type=pa.int64()),
        )
        return _trajectory_frame(pa.array(agent_ids), lats, lngs, timestamps, backend, parameters=parameters)

    def _set_gravity(self, gravity_singly: Gravity | None) -> None:
        """Store the gravity model that drives exploration, creating the default one when None."""
        if gravity_singly is None:
            self.gravity_singly = Gravity(gravity_type="singly constrained")
            return
        if not isinstance(gravity_singly, Gravity):
            raise TypeError("Argument `gravity_singly` should be of type fastmob.models.Gravity.")
        if gravity_singly.gravity_type != "singly constrained":
            raise AttributeError(
                "Argument `gravity_singly` should be a fastmob.models.Gravity object with argument "
                "`gravity_type` equal to 'singly constrained'."
            )
        self.gravity_singly = gravity_singly

    def _gravity_kernel_args(self) -> tuple[str, float, float, float]:
        """The gravity model as the kernels take it: deterrence type and argument, origin and destination exponent."""
        gravity = self.gravity_singly
        return (
            gravity.deterrence_func_type,
            float(gravity.deterrence_func_args[0]),
            float(gravity.origin_exp),
            float(gravity.destination_exp),
        )

    def _run_parameters(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        gravity_singly: Gravity | None,
        n_agents: int,
        relevance_column: str | None,
        random_state: int | None,
    ) -> dict[str, Any]:
        """Record a run for the result's ``parameters``, in the layout scikit-mobility uses."""
        return {
            "model": {
                "class": self.__class__.__init__,
                "generate": {
                    "start_date": start_date,
                    "end_date": end_date,
                    "gravity_singly": gravity_singly,
                    "n_agents": n_agents,
                    "relevance_column": relevance_column,
                    "random_state": random_state,
                },
            }
        }

    def _load_locations(self, locations: Locations, relevance_column: str | None) -> nw.Implementation:
        """Keep the Arrow columns the kernels read and return the dataframe library of the locations.

        1. Set ``latitudes``, ``longitudes`` and ``spatial_tessellation_``.
        2. Set ``relevances``: all 1 without a ``relevance_column``, otherwise that column with missing values as 0.
        """
        prepared = require_model_locations(locations)
        frame = prepared.frame
        latitudes = prepared.latitudes
        longitudes = prepared.longitudes
        if relevance_column is None:
            relevances = pa.array([1.0] * len(frame), type=pa.float64())
        else:
            relevances = prepared.values(relevance_column)
            relevances = pc.if_else(_present_mask(relevances), relevances, 0.0)
        self._spatial_tessellation = frame.to_native()
        self.latitudes = latitudes
        self.longitudes = longitudes
        self.relevances = relevances
        return frame.implementation


class DensityEPR(EPR):
    """Density-EPR (d-EPR) trajectory generator.

    The d-EPR model weights exploratory moves according to a gravity model that
    accounts for location relevance (e.g. population density)
    [PSRPGB2015], [PSR2016]. `EPR` explores with the same gravity score, so `DensityEPR` and
    `EPR` produce the same trajectories for equal inputs and seed; this class is
    provided under the name used in the literature. The four mechanisms are:

    **Waiting time choice.** The waiting time :math:`\\Delta t` between two moves
    is drawn from :math:`P(\\Delta t) \\sim \\Delta t^{-1-\\beta} \\exp(-\\Delta t/\\tau)`.

    **Action selection.** With probability :math:`P_{\\text{new}} = \\rho S^{-\\gamma}`,
    where :math:`S` is the number of distinct previously visited locations, the agent
    explores a new location; otherwise it returns to a previously visited one.

    **Exploration.** If the agent at location :math:`i` explores, the destination
    :math:`j \\neq i` is selected with probability proportional to the gravity score:

    .. math::

        p_{ij} = \\frac{n_i n_j}{r_{ij}^2}

    where :math:`n_{i(j)}` is the relevance of location :math:`i(j)` and
    :math:`r_{ij}` is their Haversine distance.

    **Return.** A previously visited location :math:`i` is chosen with probability
    proportional to its visitation frequency: :math:`\\Pi_i = f_i`.

    Parameters
    ----------
    name : str, optional
        Human-readable label. The default is ``"Density EPR model"``.
    rho : float, optional
        Exploration parameter :math:`\\rho \\in (0, 1]`. The default is ``0.6``
        [SKWB2010].
    gamma : float, optional
        Return-penalty exponent :math:`\\gamma \\geq 0`. The default is ``0.21``
        [SKWB2010].
    beta : float, optional
        Waiting-time tail exponent :math:`\\beta`. The default is ``0.8``
        [SKWB2010].
    tau : float, optional
        Waiting-time scale :math:`\\tau` in hours. The default is ``17``
        [SKWB2010].
    min_wait_time_minutes : float, optional
        Minimum waiting time between moves, in minutes. The default is ``20``.

    Attributes
    ----------
    name : str
        Human-readable label of this model instance.
    rho : float
        The exploration parameter :math:`\\rho`.
    gamma : float
        The return-penalty exponent :math:`\\gamma`.
    beta : float
        The waiting-time tail exponent :math:`\\beta`.
    tau : float
        The waiting-time scale :math:`\\tau` (in hours).
    min_wait_time : float
        Minimum waiting time in hours.

    Notes
    -----
    The places are given as a global ``Locations`` catalogue with a relevance column. Pass
    ``relevance_column=None`` to `generate` to treat all locations as equally relevant.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import DensityEPR
    >>> tessellation = pd.DataFrame({
    ...     "tile_id": [0, 1, 2, 3],
    ...     "lat": [40.71, 41.88, 37.77, 33.44],
    ...     "lng": [-74.01, -87.62, -122.42, -112.07],
    ...     "relevance": [0.40, 0.30, 0.18, 0.12],
    ... })
    >>> start = pd.Timestamp("2020-01-01 08:00:00")
    >>> end   = pd.Timestamp("2020-01-14 08:00:00")
    >>> locations = Locations.from_tessellation(tessellation)
    >>> trajectory = DensityEPR().generate(start, end, locations, n_agents=2, random_state=0)
    >>> list(trajectory.columns)
    ['uid', 'datetime', 'lat', 'lng']

    References
    ----------
    .. [PSRPGB2015] Pappalardo, L. et al. (2015). Returners and Explorers dichotomy
       in human mobility. *Nature Communications*, 6, 8166.
    .. [PSR2016] Pappalardo, L., Simini, F. & Rinzivillo, S. (2016). Human Mobility
       Modelling: exploration and preferential return meet the gravity model.
       *Procedia Computer Science*, 83.
    .. [SKWB2010] Song, C., Koren, T., Wang, P. & Barabási, A.-L. (2010). Modelling
       the scaling properties of human mobility. *Nature Physics*, 6, 818–823.

    See Also
    --------
    EPR, SpatialEPR, Ditras
    """

    def __init__(
        self,
        name: str = "Density EPR model",
        rho: float = 0.6,
        gamma: float = 0.21,
        beta: float = 0.8,
        tau: float = 17,
        min_wait_time_minutes: float = 20,
    ) -> None:
        super().__init__(
            rho=rho,
            gamma=gamma,
            beta=beta,
            tau=tau,
            min_wait_time_minutes=min_wait_time_minutes,
        )
        self._name = name

    def generate(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        spatial_tessellation: Locations,
        gravity_singly: Gravity | None = None,
        n_agents: int = 1,
        starting_locations: Sequence[int] | None = None,
        relevance_column: str | None = RELEVANCE,
        random_state: int | None = None,
    ) -> TrajDataFrame:
        """Simulate agents from ``start_date`` to ``end_date``.

        Same arguments and result as `EPR.generate`.
        """
        return super().generate(
            start_date,
            end_date,
            spatial_tessellation,
            gravity_singly=gravity_singly,
            n_agents=n_agents,
            starting_locations=starting_locations,
            relevance_column=relevance_column,
            random_state=random_state,
        )


class SpatialEPR(EPR):
    """Spatial-EPR (s-EPR) trajectory generator.

    The s-EPR model is a distance-only variant of `DensityEPR` that ignores
    location relevance during exploration [PSRPGB2015], [PSR2016], [SKWB2010]. The
    four mechanisms are:

    **Waiting time choice.** The waiting time :math:`\\Delta t` between two moves is
    drawn from :math:`P(\\Delta t) \\sim \\Delta t^{-1-\\beta} \\exp(-\\Delta t/\\tau)`.

    **Action selection.** With probability :math:`P_{\\text{new}} = \\rho S^{-\\gamma}`,
    where :math:`S` is the number of distinct previously visited locations, the agent
    explores a new location; otherwise it returns to a previously visited one.

    **Exploration.** If the agent at location :math:`i` explores, the destination
    :math:`j \\neq i`, visited before or not, is selected by distance only. With the default
    gravity model that is inversely proportional to squared distance:

    .. math::

        p_{ij} = \\frac{1}{r_{ij}^2}.

    **Return.** A previously visited location :math:`i` is chosen with probability
    proportional to its visitation frequency: :math:`\\Pi_i = f_i`.

    Parameters
    ----------
    name : str, optional
        Human-readable label. The default is ``"Spatial EPR model"``.
    rho : float, optional
        Exploration parameter :math:`\\rho \\in (0, 1]`. The default is ``0.6``
        [SKWB2010].
    gamma : float, optional
        Return-penalty exponent :math:`\\gamma \\geq 0`. The default is ``0.21``
        [SKWB2010].
    beta : float, optional
        Waiting-time tail exponent :math:`\\beta`. The default is ``0.8``
        [SKWB2010].
    tau : float, optional
        Waiting-time scale :math:`\\tau` in hours. The default is ``17``
        [SKWB2010].
    min_wait_time_minutes : float, optional
        Minimum waiting time between moves, in minutes. The default is ``20``.

    Attributes
    ----------
    name : str
        Human-readable label of this model instance.
    rho : float
        The exploration parameter :math:`\\rho`.
    gamma : float
        The return-penalty exponent :math:`\\gamma`.
    beta : float
        The waiting-time tail exponent :math:`\\beta`.
    tau : float
        The waiting-time scale :math:`\\tau` (in hours).
    min_wait_time : float
        Minimum waiting time in hours.

    Notes
    -----
    The places are given as a global ``Locations`` catalogue. It needs no relevance column: all locations
    are treated as equally relevant.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import SpatialEPR
    >>> tessellation = pd.DataFrame({
    ...     "tile_id": [0, 1, 2, 3],
    ...     "lat": [40.71, 41.88, 37.77, 33.44],
    ...     "lng": [-74.01, -87.62, -122.42, -112.07],
    ... })
    >>> start = pd.Timestamp("2020-01-01 08:00:00")
    >>> end   = pd.Timestamp("2020-01-14 08:00:00")
    >>> locations = Locations.from_tessellation(tessellation)
    >>> trajectory = SpatialEPR().generate(start, end, locations, n_agents=2, random_state=0)
    >>> list(trajectory.columns)
    ['uid', 'datetime', 'lat', 'lng']

    References
    ----------
    .. [PSRPGB2015] Pappalardo, L. et al. (2015). Returners and Explorers dichotomy
       in human mobility. *Nature Communications*, 6, 8166.
    .. [PSR2016] Pappalardo, L., Simini, F. & Rinzivillo, S. (2016). Human Mobility
       Modelling: exploration and preferential return meet the gravity model.
       *Procedia Computer Science*, 83.
    .. [SKWB2010] Song, C., Koren, T., Wang, P. & Barabási, A.-L. (2010). Modelling
       the scaling properties of human mobility. *Nature Physics*, 6, 818–823.

    See Also
    --------
    EPR, DensityEPR, Ditras
    """

    def __init__(
        self,
        name: str = "Spatial EPR model",
        rho: float = 0.6,
        gamma: float = 0.21,
        beta: float = 0.8,
        tau: float = 17,
        min_wait_time_minutes: float = 20,
    ) -> None:
        super().__init__(
            rho=rho,
            gamma=gamma,
            beta=beta,
            tau=tau,
            min_wait_time_minutes=min_wait_time_minutes,
        )
        self._name = name

    def generate(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        spatial_tessellation: Locations,
        gravity_singly: Gravity | None = None,
        n_agents: int = 1,
        starting_locations: Sequence[int] | None = None,
        random_state: int | None = None,
    ) -> TrajDataFrame:
        """Simulate agents from ``start_date`` to ``end_date``.

        Same arguments and result as `EPR.generate`, without ``relevance_column``: only distances affect where
        agents explore.
        """
        return super().generate(
            start_date,
            end_date,
            spatial_tessellation,
            gravity_singly=gravity_singly,
            n_agents=n_agents,
            starting_locations=starting_locations,
            relevance_column=None,
            random_state=random_state,
        )


class Ditras(EPR):
    """DITRAS (DIary-based TRAjectory Simulator) modelling framework.

    DITRAS simulates spatio-temporal mobility patterns by combining two probabilistic
    models [PS2018]:

    **Phase 1 — Mobility Diary Generation.** A `MarkovDiaryGenerator` produces
    a *mobility diary* :math:`D(t)` that encodes the temporal pattern of an agent's
    routine (home vs. away at each hour).

    **Phase 2 — Trajectory Generation.** The mobility diary drives a
    `DensityEPR`-like spatial mechanism: diary slots labelled ``0`` map the
    agent back to its home location; other slots trigger an EPR exploration/return
    step to assign a physical location.

    Parameters
    ----------
    diary_generator : MarkovDiaryGenerator
        A fitted `MarkovDiaryGenerator` used to produce mobility diaries.
    name : str, optional
        Human-readable label. The default is ``"Ditras model"``.
    rho : float, optional
        Exploration parameter :math:`\\rho \\in (0, 1]` for the spatial phase.
        The default is ``0.3`` [PS2018].
    gamma : float, optional
        Return-penalty exponent :math:`\\gamma \\geq 0` for the spatial phase.
        The default is ``0.21`` [PS2018].

    Attributes
    ----------
    name : str
        Human-readable label of this model instance.
    rho : float
        The exploration parameter :math:`\\rho`.
    gamma : float
        The return-penalty exponent :math:`\\gamma`.

    Notes
    -----
    The places are given as a global ``Locations`` catalogue. Fit the diary generator with
    `MarkovDiaryGenerator.fit` first: with an unfitted one every agent stays at home.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import Ditras, MarkovDiaryGenerator
    >>> visits = pd.DataFrame({
    ...     "uid": 1,
    ...     "datetime": pd.date_range("2020-01-01", periods=48, freq="h"),
    ...     "location": ([0] * 8 + [1] * 9 + [0] * 7) * 2,
    ... })
    >>> diary_generator = MarkovDiaryGenerator()
    >>> diary_generator.fit(visits, n_individuals=1)
    >>> tessellation = pd.DataFrame({
    ...     "tile_id": [0, 1, 2, 3],
    ...     "lat": [40.71, 41.88, 37.77, 33.44],
    ...     "lng": [-74.01, -87.62, -122.42, -112.07],
    ...     "relevance": [0.40, 0.30, 0.18, 0.12],
    ... })
    >>> start = pd.Timestamp("2020-01-01 08:00:00")
    >>> end   = pd.Timestamp("2020-01-14 08:00:00")
    >>> locations = Locations.from_tessellation(tessellation)
    >>> trajectory = Ditras(diary_generator).generate(start, end, locations, n_agents=2, random_state=0)
    >>> list(trajectory.columns)
    ['uid', 'datetime', 'lat', 'lng']

    References
    ----------
    .. [PS2018] Pappalardo, L. & Simini, F. (2018). Data-driven generation of
       spatio-temporal routines in human mobility. *Data Mining and Knowledge
       Discovery*, 32, 787–829.

    See Also
    --------
    DensityEPR, MarkovDiaryGenerator
    """

    def __init__(
        self,
        diary_generator: MarkovDiaryGenerator,
        name: str = "Ditras model",
        rho: float = 0.3,
        gamma: float = 0.21,
    ) -> None:
        super().__init__(rho=rho, gamma=gamma)
        self._diary_generator = diary_generator
        self._name = name

    def generate(
        self,
        start_date: datetime.datetime,
        end_date: datetime.datetime,
        spatial_tessellation: Locations,
        gravity_singly: Gravity | None = None,
        n_agents: int = 1,
        starting_locations: Sequence[int] | None = None,
        relevance_column: str | None = RELEVANCE,
        random_state: int | None = None,
    ) -> TrajDataFrame:
        """Simulate agents from ``start_date`` to ``end_date``.

        1. Check the arguments and pick the gravity model.
        2. Read coordinates and relevances from the locations.
        3. Draw one mobility diary per agent from the diary generator.
        4. Simulate all agents in parallel in Rust (``fastmob-core/src/models/ditras.rs``).
        5. Sort the rows by agent and time.

        Parameters
        ----------
        start_date : pandas.Timestamp or datetime
            Start time of the simulation. A naive one is read as UTC.
        end_date : pandas.Timestamp or datetime
            End time of the simulation. A naive one is read as UTC.
        spatial_tessellation : Locations
            Global catalogue of the places agents can visit.
        gravity_singly : Gravity or None, optional
            A singly constrained `Gravity` model for the exploration phase.
            If ``None``, a default ``Gravity(gravity_type="singly constrained")``
            is used. The default is ``None``.
        n_agents : int, optional
            Number of agents to simulate. The default is ``1``.
        starting_locations : list of int or None, optional
            Row position in the locations of each agent's home. If
            ``None``, chosen uniformly at random. The default is ``None``.
        relevance_column : str or None, optional
            Column of the locations used as relevance for the gravity exploration phase;
            None treats all locations as equally relevant. The default is ``"relevance"``.
        random_state : int or None, optional
            Random seed for reproducibility. The default is ``None``.

        Returns
        -------
        TrajDataFrame
            Synthetic trajectories with columns ``uid``, ``datetime``, ``lat``,
            and ``lng``, in the backend of the locations.

        Raises
        ------
        IndexError
            If ``starting_locations`` has fewer entries than ``n_agents``.
        TypeError
            If ``gravity_singly`` is not a `Gravity` instance, or ``spatial_tessellation`` is not a
            ``Locations`` catalogue.
        AttributeError
            If ``gravity_singly`` is not singly constrained.
        ValueError
            If ``random_state`` is negative or the relevance column is missing.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.core import Locations
        >>> from fastmob.models import Ditras, MarkovDiaryGenerator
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
        >>> trajectory = Ditras(diary).generate(
        ...     pd.Timestamp("2020-01-01"),
        ...     pd.Timestamp("2020-01-08"),
        ...     Locations.from_tessellation(places),
        ...     n_agents=2,
        ...     random_state=0,
        ... )
        >>> sorted(set(trajectory["uid"].tolist()))
        [1, 2]
        """
        _require_starting_locations(starting_locations, n_agents)
        _require_non_negative_seed(random_state)
        self._set_gravity(gravity_singly)
        parameters = self._run_parameters(
            start_date, end_date, gravity_singly, n_agents, relevance_column, random_state
        )

        self._trajectories_ = []
        backend = self._load_locations(spatial_tessellation, relevance_column)

        start_ts = epoch_seconds(start_date)
        end_ts = epoch_seconds(end_date)
        slots_per_day = getattr(self._diary_generator, "_slots_per_day", 24)
        slot_seconds = SECONDS_PER_DAY // slots_per_day
        total_slots = (end_ts - start_ts) // slot_seconds

        # An unfitted generator passes None, for which Rust builds a stay-at-home chain.
        diary_seed = int(random_state) if random_state is not None else secrets.randbits(31)
        # The diary of agent `i` is the slice `diary_starts[i]:diary_ends[i]` of the two flat arrays.
        diary_timestamps, diary_locations, diary_starts, diary_ends = _core.markov_diary_batch_generate_arrow(
            self._diary_generator._cdf_matrix_flat,
            total_slots,
            start_ts,
            n_agents,
            diary_seed,
            slots_per_day,
        )
        agent_ids, lats, lngs, timestamps = _core.model_ditras_simulate_agents_arrow(
            self.latitudes,
            self.longitudes,
            self.relevances,
            diary_timestamps,
            diary_locations,
            pa.array(diary_starts, type=pa.int64()),
            pa.array(diary_ends, type=pa.int64()),
            *self._gravity_kernel_args(),
            float(self._rho),
            float(self._gamma),
            start_ts,
            end_ts,
            int(n_agents),
            None if random_state is None else int(random_state),
            None if starting_locations is None else pa.array(starting_locations, type=pa.int64()),
        )
        return _trajectory_frame(pa.array(agent_ids), lats, lngs, timestamps, backend, parameters=parameters)
