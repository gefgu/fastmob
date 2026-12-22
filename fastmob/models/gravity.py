"""Gravity model of flows between places: generation, and fitting by Poisson regression.

`Gravity.generate` computes the flows in Rust (``fastmob-core/src/models/od.rs``). `Gravity.fit` regresses
observed flows: the singly constrained model with `_concentrated_poisson`, the globally constrained one with a
statsmodels GLM.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob import _core
from fastmob.constants import FLOW, RELEVANCE, TOT_OUTFLOW
from fastmob.core import FlowDataFrame, Locations
from fastmob.utils._common import _poisson_deviance

from ._outputs import _flow_frame
from ._validation import require_model_locations

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame
    from statsmodels.genmod.generalized_linear_model import GLMResults

    from fastmob.core.locations_dataframe import ModelLocations

_COV_TYPES = ("nonrobust", "HC0", "HC1")
_GRAVITY_TYPES = ("singly constrained", "globally constrained")
# Two-sided 95% quantile of the normal distribution.
_Z_95 = 1.959964
# Mean Earth radius in km; keep in sync with `EARTH_RADIUS_KM` in fastmob-core/src/utils/haversine.rs.
_EARTH_RADIUS_KM = 6371.0088


def ci(i: int, number_locs: int) -> list[float]:
    """Return the one-hot indicator of origin ``i``, as scikit-mobility's singly constrained regression uses it.

    Kept for compatibility: `Gravity.fit` handles the origins without building these columns.

    Parameters
    ----------
    i : int
        Index of the origin location.
    number_locs : int
        Total number of locations in the tessellation.

    Returns
    -------
    list of float
        A list of length ``number_locs`` that is ``1.0`` at position ``i`` and
        ``0.0`` elsewhere.

    Examples
    --------
    >>> [float(value) for value in ci(1, 3)]
    [0.0, 1.0, 0.0]
    """
    indicator = list(np.zeros(number_locs))
    indicator[i] = 1.0
    return indicator


@dataclass
class _PoissonResults:
    """The few attributes of a statsmodels GLM result that `Gravity` reads."""

    params: np.ndarray
    bse: np.ndarray
    pvalues: np.ndarray
    interval: np.ndarray
    deviance: float
    null_deviance: float
    nobs: float
    llf: float
    pearson_chi2: float
    df_resid: float

    def conf_int(self) -> np.ndarray:
        return self.interval


class _FitStatistics(TypedDict):
    """Goodness of fit of a `Gravity.fit`, see `Gravity.fit_statistics`."""

    n_observations: int
    log_likelihood: float
    deviance: float
    pseudo_r_squared: float
    dispersion: float
    robust_errors: bool
    cov_type: str


def _resolve_cov_type(robust: bool, cov_type: str | None) -> str:
    """The covariance estimator to use: ``cov_type`` when given, else HC0 (robust) or the model-based one."""
    if cov_type is None:
        return "HC0" if robust else "nonrobust"
    if cov_type not in _COV_TYPES:
        raise ValueError(f"cov_type must be one of {_COV_TYPES} or None, got {cov_type!r}")
    return cov_type


def _wald_statistics(params: np.ndarray, bse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the two-sided normal p-values and the ``(n, 2)`` 95% confidence intervals of the estimates."""
    pvalues = np.array([math.erfc(abs(z) / math.sqrt(2.0)) for z in params / bse])
    interval = np.column_stack([params - _Z_95 * bse, params + _Z_95 * bse])
    return pvalues, interval


def _concentrated_poisson(
    design: np.ndarray, response: np.ndarray, origin: np.ndarray, robust: bool | str
) -> _PoissonResults:
    """Poisson regression with one free level per origin, without building the origin dummies.

    For a log-linear Poisson model with an origin effect, the effect has a closed form given the other
    coefficients, ``exp(alpha_i) = O_i / sum_j exp(x_ij b)``, where ``O_i`` is the total flow of origin ``i``. The
    remaining coefficients maximise the concentrated (multinomial) likelihood. The estimates and the
    heteroskedasticity-robust (HC0) errors equal those of the full Poisson regression on origin dummies, which needs
    memory growing with the cube of the number of places.

    1. Sort the rows by origin and drop the origins whose flows are all zero, which carry no information.
    2. Maximise the concentrated likelihood with Newton's method, halving a step that does not improve it.
    3. Invert the information matrix, with the sandwich estimator unless ``"nonrobust"``.

    Parameters
    ----------
    design : numpy.ndarray
        ``(n_pairs, k)`` regressors, without the origin columns.
    response : numpy.ndarray
        Flow of each pair.
    origin : numpy.ndarray
        Origin index of each pair.
    robust : bool or str
        True or False, or the name of the covariance estimator (``"nonrobust"``, ``"HC0"`` or ``"HC1"``; HC1 scales
        HC0 by ``n / (n - k)`` with ``k`` counting the origin levels, as the regression on dummies does).

    Returns
    -------
    _PoissonResults
        Estimates of the ``k`` coefficients and the fit statistics.

    Raises
    ------
    ValueError
        If the design matrix is rank-deficient, or ``robust`` names no estimator.

    Examples
    --------
    >>> import numpy as np
    >>> distance = np.log([[1.0], [2.0], [1.0], [2.0]])
    >>> flows = np.array([40.0, 10.0, 8.0, 2.0])
    >>> results = _concentrated_poisson(distance, flows, np.array([0, 0, 1, 1]), robust=False)
    >>> float(results.params.round(6)[0])
    -2.0
    """
    cov_type = _resolve_cov_type(robust, None) if isinstance(robust, bool) else _resolve_cov_type(True, robust)
    order = np.argsort(origin, kind="stable")
    x, y, o = design[order], response[order], origin[order]
    _, start, counts = np.unique(o, return_index=True, return_counts=True)
    totals = np.add.reduceat(y, start)
    keep = np.repeat(totals > 0, counts)
    if not keep.all():
        x, y, o = x[keep], y[keep], o[keep]
        _, start, counts = np.unique(o, return_index=True, return_counts=True)
        totals = np.add.reduceat(y, start)
    k = x.shape[1]
    repeat_totals = np.repeat(totals, counts)

    def shares(beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linear predictor, destination share within the origin, and log of each origin's normaliser."""
        eta = x @ beta
        top = np.maximum.reduceat(eta, start)
        e = np.exp(eta - np.repeat(top, counts))
        norm = np.add.reduceat(e, start)
        return eta, e / np.repeat(norm, counts), top + np.log(norm)

    def log_likelihood(beta: np.ndarray) -> float:
        eta, _, log_norm = shares(beta)
        return float(y @ eta - totals @ log_norm)

    beta = np.zeros(k)
    current = log_likelihood(beta)
    for _ in range(200):
        _, p, _ = shares(beta)
        mean = np.add.reduceat(p[:, None] * x, start) if k else None
        centered = x - np.repeat(mean, counts, axis=0)
        gradient = x.T @ y - totals @ mean
        information = (centered * (repeat_totals * p)[:, None]).T @ centered
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "The gravity design matrix is rank-deficient: too few distinct origins or distances to fit"
            ) from exc
        scale = 1.0
        while scale > 1e-8 and log_likelihood(beta + scale * step) < current - 1e-12:
            scale /= 2.0
        beta = beta + scale * step
        new = log_likelihood(beta)
        done = abs(new - current) < 1e-12 * (1.0 + abs(new)) and np.abs(scale * step).max() < 1e-9
        current = new
        if done:
            break

    _, p, _ = shares(beta)
    mu = repeat_totals * p
    mean = np.add.reduceat(p[:, None] * x, start)
    centered = x - np.repeat(mean, counts, axis=0)
    information = (centered * mu[:, None]).T @ centered
    inverse = np.linalg.inv(information)
    if cov_type == "nonrobust":
        covariance = inverse
    else:
        scores = centered * (y - mu)[:, None]
        covariance = inverse @ (scores.T @ scores) @ inverse
        if cov_type == "HC1":
            covariance = covariance * len(y) / (len(y) - k - len(totals))
    bse = np.sqrt(np.diag(covariance))
    pvalues, interval = _wald_statistics(beta, bse)

    unique, inverse_index = np.unique(y, return_inverse=True)
    log_factorial = np.array([math.lgamma(v + 1.0) for v in unique])[inverse_index]
    llf = float(np.sum(y * np.log(mu) - mu - log_factorial))
    return _PoissonResults(
        params=beta,
        bse=bse,
        pvalues=pvalues,
        interval=interval,
        deviance=_poisson_deviance(y, mu),
        null_deviance=_poisson_deviance(y, np.full_like(y, y.mean())),
        nobs=len(y),
        llf=llf,
        pearson_chi2=float(np.sum((y - mu) ** 2 / mu)),
        df_resid=len(y) - k - len(totals),
    )


def _scaled(results: GLMResults, factor: float) -> _PoissonResults:
    """The results with the covariance multiplied by ``factor`` (the small-sample correction of HC1)."""
    bse = np.asarray(results.bse) * math.sqrt(factor)
    params = np.asarray(results.params)
    pvalues, interval = _wald_statistics(params, bse)
    return _PoissonResults(
        params=params,
        bse=bse,
        pvalues=pvalues,
        interval=interval,
        deviance=results.deviance,
        null_deviance=results.null_deviance,
        nobs=results.nobs,
        llf=results.llf,
        pearson_chi2=results.pearson_chi2,
        df_resid=results.df_resid,
    )


class Gravity:
    """Gravity model: flows between places from their sizes and the distance between them.

    The Gravity model of human migration. In its original formulation, the probability
    :math:`T_{ij}` of moving from location :math:`i` to location :math:`j` is
    proportional to [Z1946]:

    .. math::

        T_{ij} \\propto \\frac{P_i P_j}{r_{ij}}

    where :math:`P_i` and :math:`P_j` are the populations (or relevances) of locations
    :math:`i` and :math:`j` and :math:`r_{ij}` is the distance between them. The general
    form is [BBGJLLMRST2018]:

    .. math::

        T_{ij} = K m_i m_j f(r_{ij})

    where :math:`K` is a constant and :math:`f(r_{ij})` is a *deterrence function* — a
    decreasing function of distance commonly modelled as a power law or exponential.

    **Singly constrained variant.** When the total outflow :math:`O_i` from each origin
    is known, the model estimates destinations only:

    .. math::

        T_{ij} = O_i \\frac{m_j f(r_{ij})}{\\sum_k m_k f(r_{ik})}.

    **Globally constrained variant.** Only the total flow of the whole system is fixed, through a
    single constant :math:`K`:

    .. math::

        T_{ij} = K m_i^{a} m_j^{b} f(r_{ij}), \\qquad \\sum_{ij} T_{ij} = \\sum_i O_i.

    Parameters
    ----------
    deterrence_func_type : str, optional
        The deterrence function to use. Accepted values: ``"power_law"`` and
        ``"exponential"``; another value prints a message and uses ``"power_law"``. The default is
        ``"power_law"``.
    deterrence_func_args : list, optional
        Arguments for the deterrence function. For ``"power_law"`` this is the
        exponent; for ``"exponential"`` it is the decay rate. The default is
        ``[-2.0]``.
    origin_exp : float, optional
        Exponent applied to the origin's relevance (only used in the globally
        constrained model). The default is ``1.0``.
    destination_exp : float, optional
        Exponent applied to the destination's relevance. The default is ``1.0``.
    gravity_type : str, optional
        The model variant. Accepted values: ``"singly constrained"`` and
        ``"globally constrained"``. The default is ``"singly constrained"``.
    name : str, optional
        Human-readable label for this model instance. The default is
        ``"Gravity model"``.

    Attributes
    ----------
    deterrence_func_type : str
        The deterrence function in use.
    deterrence_func_args : list
        Arguments for the deterrence function.
    origin_exp : float
        Exponent applied to the origin's relevance.
    destination_exp : float
        Exponent applied to the destination's relevance.
    gravity_type : str
        The model variant (``"singly constrained"`` or ``"globally constrained"``).
    name : str
        Human-readable label of this model instance.

    Notes
    -----
    The places are given as a ``Locations`` catalogue (``Locations.from_tessellation`` builds one from a table with
    a tile id, latitude, longitude, a relevance column and, to generate flows, a total outflow column).

    Raises
    ------
    ValueError
        If ``gravity_type`` is not one of the two accepted values.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> from fastmob.models import Gravity
    >>> tessellation = pd.DataFrame({
    ...     "tile_id": [0, 1, 2, 3],
    ...     "lat": [40.71, 41.88, 37.77, 33.44],
    ...     "lng": [-74.01, -87.62, -122.42, -112.07],
    ...     "relevance": [1_000_000, 2_700_000, 880_000, 1_600_000],
    ...     "tot_outflow": [100_000, 250_000, 90_000, 150_000],
    ... })
    >>> locations = Locations.from_tessellation(tessellation, tile_id_col="tile_id", lat_col="lat", lng_col="lng")
    >>> gravity = Gravity(gravity_type="singly constrained")
    >>> print(gravity)
    Gravity(name="Gravity model", deterrence_func_type="power_law", deterrence_func_args=[-2.0], origin_exp=1.0, destination_exp=1.0, gravity_type="singly constrained")
    >>> flows = gravity.generate(locations, out_format="flows")
    >>> int(round(flows.to_pandas()["flow"].sum()))
    590000

    References
    ----------
    .. [Z1946] Zipf, G. K. (1946). The P1 P2/D Hypothesis: On the Intercity Movement
       of Persons. *American Sociological Review*, 11(6), 677–686.
    .. [W1971] Wilson, A. G. (1971). A family of spatial interaction models, and
       associated developments. *Environment and Planning A*, 3(1), 1–32.
    .. [BBGJLLMRST2018] Barbosa, H. et al. (2018). Human mobility: Models and
       applications. *Physics Reports*, 734, 1–74.

    See Also
    --------
    Radiation
    """

    def __init__(
        self,
        deterrence_func_type: str = "power_law",
        deterrence_func_args: list[float] | None = None,
        origin_exp: float = 1.0,
        destination_exp: float = 1.0,
        gravity_type: str = "singly constrained",
        name: str = "Gravity model",
    ) -> None:
        if gravity_type not in _GRAVITY_TYPES:
            raise ValueError(f"gravity_type must be one of {list(_GRAVITY_TYPES)}, got {gravity_type!r}")
        if deterrence_func_args is None:
            deterrence_func_args = [-2.0]
        self._name = name
        self._deterrence_func_args = deterrence_func_args
        self._origin_exp = origin_exp
        self._destination_exp = destination_exp
        self._gravity_type = gravity_type
        if deterrence_func_type not in ("power_law", "exponential"):
            print(
                f'Deterrence function type "{deterrence_func_type}" not available. Power law will be used.\n'
                "Available deterrence functions are [power_law, exponential]"
            )
            deterrence_func_type = "power_law"
        self._deterrence_func_type = deterrence_func_type

    @property
    def name(self) -> str:
        return self._name

    @property
    def deterrence_func_type(self) -> str:
        return self._deterrence_func_type

    @property
    def deterrence_func_args(self) -> list[float]:
        return self._deterrence_func_args

    @property
    def origin_exp(self) -> float:
        return self._origin_exp

    @property
    def destination_exp(self) -> float:
        return self._destination_exp

    @property
    def gravity_type(self) -> str:
        return self._gravity_type

    def __str__(self) -> str:
        return (
            f'Gravity(name="{self._name}", deterrence_func_type="{self._deterrence_func_type}", deterrence_func_args={self._deterrence_func_args}, '
            f'origin_exp={self._origin_exp}, destination_exp={self._destination_exp}, gravity_type="{self._gravity_type}")'
        )

    def generate(
        self,
        locations: Locations,
        tot_outflows_column: str = TOT_OUTFLOW,
        relevance_column: str = RELEVANCE,
        out_format: str = "flows",
        random_state: int | None = None,
    ) -> FlowDataFrame:
        """Generate synthetic flows with the Gravity model.

        1. Take the coordinates, relevances and outflows of the locations.
        2. Compute the flow or probability of every pair in Rust.
        3. For ``"flows_sample"``, draw each origin's trips from a multinomial distribution (`_sample_flows`).
        4. Replace the row positions by location ids.

        Parameters
        ----------
        locations : Locations
            Global locations on which to run the model. They must provide a
            relevance column and, for ``"flows"`` and ``"flows_sample"`` output,
            a total-outflow column.
        tot_outflows_column : str, optional
            Name of the column containing the total outflow per location. Required
            when ``out_format`` is ``"flows"`` or ``"flows_sample"``. The default is
            ``"tot_outflow"``.
        relevance_column : str, optional
            Name of the column containing the location relevance (e.g. population).
            The default is ``"relevance"``.
        out_format : str, optional
            What the ``flow`` column holds:

            - ``"flows"``: expected (average) flows between each pair of locations.
            - ``"flows_sample"``: randomly sampled integer flows.
            - ``"probabilities"``: probability of a trip (does not require ``tot_outflows_column``). It sums
              to 1 per origin in the singly constrained model, and over all pairs in the globally constrained one.

            The default is ``"flows"``; another value prints a message and uses ``"flows"``.
        random_state : int or None, optional
            Seed of ``"flows_sample"``. The default is ``None`` (non-deterministic).

        Returns
        -------
        FlowDataFrame
            Columns ``origin``, ``destination`` and ``flow``; its ``to_matrix()`` method gives the 2-D NumPy
            array.

        Raises
        ------
        TypeError
            If ``locations`` is not a ``Locations`` catalogue.
        KeyError
            If ``out_format`` requires a total-outflow column but it is absent from
            ``locations``.
        ValueError
            If the relevance column is missing.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.core import Locations
        >>> from fastmob.models import Gravity
        >>> places = pd.DataFrame(
        ...     {"tile_id": [0, 1, 2], "lat": [45.0, 45.1, 45.3], "lng": [7.0, 7.4, 7.1],
        ...      "relevance": [5, 3, 2], "tot_outflow": [100, 60, 40]}
        ... )
        >>> flows = Gravity(gravity_type="singly constrained").generate(Locations.from_tessellation(places))
        >>> matrix = flows.to_matrix()
        >>> matrix.shape, [round(float(total)) for total in matrix.sum(axis=1)]
        ((3, 3), [100, 60, 40])
        """
        prepared = require_model_locations(locations)
        n_locs = len(prepared.frame)

        if out_format not in ["flows", "flows_sample", "probabilities"]:
            print(
                f'Output format "{out_format}" not available. Flows will be used.\n'
                "Available output formats are [flows, flows_sample, probabilities]"
            )
            out_format = "flows"

        if "flows" in out_format:
            if tot_outflows_column not in prepared.frame.columns:
                raise KeyError(f"The column {tot_outflows_column!r} must be present in the tessellation.")
            tot_outflows = prepared.values(tot_outflows_column)
        else:
            tot_outflows = (
                nw.new_series("tot_outflow", [0.0] * n_locs, backend=prepared.frame.implementation)
                .cast(nw.Float64)
                .to_arrow()
            )

        origins, destinations, values = _core.model_gravity_flows_arrow(
            prepared.latitudes,
            prepared.longitudes,
            prepared.values(relevance_column),
            tot_outflows,
            self._deterrence_func_type,
            float(self._deterrence_func_args[0]),
            float(self._origin_exp),
            float(self._destination_exp),
            self._gravity_type,
            out_format,
        )
        if out_format == "flows_sample":
            quantities = self._sample_flows(origins, values, tot_outflows, random_state)
            values = nw.new_series("flow", quantities, backend=prepared.frame.implementation).to_arrow()
        return _flow_frame(locations, prepared, origins, destinations, values)

    @staticmethod
    def _sample_flows(
        origins: pa.Array, probabilities: pa.Array, tot_outflows: pa.Array, random_state: int | None
    ) -> np.ndarray:
        """Draw each origin's total outflow over its destinations, returning the trips of every pair."""
        rng = np.random.default_rng(random_state)
        origin_values = np.asarray(origins, dtype=np.int64)
        probability_values = np.asarray(probabilities, dtype=float)
        quantities = np.zeros_like(probability_values)
        outflow_values = np.asarray(tot_outflows, dtype=np.int64)
        for origin in np.unique(origin_values):
            mask = origin_values == origin
            quantities[mask] = rng.multinomial(
                int(outflow_values[origin]),
                probability_values[mask] / probability_values[mask].sum(),
            )
        return quantities

    def fit(
        self,
        flow_df: IntoDataFrame | FlowDataFrame,
        relevance_column: str = RELEVANCE,
        robust: bool = True,
        include_zeros: bool = True,
        *,
        origin_col: str = "origin",
        destination_col: str = "destination",
        flow_col: str = FLOW,
        locations: Locations | None = None,
        origin_relevance_column: str | None = None,
        destination_relevance_column: str | None = None,
        cov_type: str | None = None,
    ) -> None:
        """Fit the Gravity model parameters to observed flows via Poisson regression.

        Uses a Generalised Linear Model (GLM) with a Poisson family and log link to
        estimate ``destination_exp`` and ``deterrence_func_args`` (and
        ``origin_exp`` for the globally constrained variant) from real flows
        [FM1982].

        1. Read sizes and coordinates from the locations (`_load_fit_locations`).
        2. Build one regression row per observed pair, plus the pairs without flow (`_training_data`).
        3. Regress (`_fit_singly_constrained` or `_fit_globally_constrained`) and keep the summary (`_store_fit`).

        Parameters
        ----------
        flow_df : FlowDataFrame or dataframe
            Observed flows. Supply a ``Locations`` catalogue via ``locations`` or on the ``FlowDataFrame``
            (as on the one returned by ``Gravity.generate()``). The table must contain ``origin``,
            ``destination`` and ``flow`` columns by default. List only the pairs with flow: the pairs without flow are
            added as zeros (see ``include_zeros``).
        relevance_column : str, optional
            Name of the column of the locations catalogue that holds the location
            relevance (e.g. population). It is used for the origin and the destination unless
            ``origin_relevance_column`` or ``destination_relevance_column`` is given. The default is
            ``"relevance"``.
        robust : bool, optional
            Report heteroskedasticity-robust (sandwich) standard errors and confidence intervals. Real flows are
            usually overdispersed relative to the Poisson model, which makes the model-based errors too small;
            the point estimates are the same either way. Default True. ``cov_type`` overrides it.
        include_zeros : bool, optional
            Add every pair of locations that is missing from ``flow_df`` as a flow of 0. Tables of observed flows,
            such as the output of `trajectory_to_od`, list only the pairs with flow, and fitting those alone
            biases the distance coefficient towards zero because the long pairs that nobody travels are missing
            (Santos Silva and Tenreyro, 2006). The added pairs are the off-diagonal pairs of the catalogue whose
            origin has at least one observed flow. The singly constrained fit needs memory for one row per pair (the square
            of the number of locations: about 400 MB and 10 seconds for 1,000 locations); pass False only when the table already lists
            every pair, as complete matrices do.
            Default True.
        origin_col : str, optional
            Name of the origin column in the flow table. Default ``"origin"``.
        destination_col : str, optional
            Name of the destination column in the flow table. Default ``"destination"``.
        flow_col : str, optional
            Name of the flow column in the flow table. Default ``"flow"``.
        locations : Locations, optional
            Location catalogue to use for fitting. When supplied, it takes precedence over a catalogue
            attached to ``flow_df``. Required for a native dataframe or a flow object without a catalogue.
        origin_relevance_column : str, optional
            Column of the catalogue with the size of the origin (the outflow side, for example residents or
            departures). Default: ``relevance_column``. Only the globally constrained model has an origin size
            term (``origin_exp``); the singly constrained model absorbs the origin in one level per origin, so
            naming a column there is an error.
        destination_relevance_column : str, optional
            Column of the catalogue with the size of the destination (the inflow side, for example jobs or
            arrivals). Default: ``relevance_column``.
        cov_type : {"nonrobust", "HC0", "HC1"}, optional
            Covariance estimator of the standard errors. ``"nonrobust"`` is the model-based Poisson one, ``"HC0"``
            the sandwich estimator and ``"HC1"`` the same with the small-sample factor ``n / (n - k)``, where ``n``
            is the number of flows and ``k`` the number of fitted coefficients (including one level for each origin
            in the singly constrained model), as in statsmodels. The estimates do not depend on it. Default:
            ``"HC0"`` when ``robust`` is True, otherwise ``"nonrobust"``.

        Raises
        ------
        ImportError
            If statsmodels is not installed (only the globally constrained variant needs it).
        AttributeError
            If no ``locations`` catalogue is supplied or attached to ``flow_df``.
        TypeError
            If ``locations`` is not a ``Locations`` catalogue.
        KeyError
            If a selected flow column is missing.
        ValueError
            If the design matrix is rank-deficient (too few distinct origins or distances), ``cov_type`` is not
            one of the options, or ``origin_relevance_column`` is given for the singly constrained model.

        Notes
        -----
        Modifies ``deterrence_func_args``, ``destination_exp``, and (for the globally
        constrained variant) ``origin_exp`` in-place.

        After fitting, `fit_summary` returns the estimates with standard errors, 95% confidence intervals and
        p-values, and `fit_statistics` the number of flows used, the log-likelihood, the deviance, the
        pseudo R-squared and the dispersion. For ``"power_law"`` the distance coefficient is the exponent
        ``gamma`` of ``flow ∝ distance^gamma`` (negative: flows fall with distance); for ``"exponential"``
        the table reports the decay rate ``lambda`` of ``exp(-lambda * distance)`` in km^-1 (positive: flows fall with
        distance). Relevance that is itself made of the flows (for example check-ins counted in the destination)
        makes the destination exponent partly circular; prefer an independent size such as population or jobs.

        References
        ----------
        - [FM1982] Flowerdew, R. & Murray, A. (1982). A method of fitting the gravity model based on the Poisson
          distribution. *Journal of Regional Science*, 22(2), 191–202.
        - [ST2006] Santos Silva, J. M. C. & Tenreyro, S. (2006). The log of gravity. *The Review of Economics and
          Statistics*, 88(4), 641–658.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.core import Locations
        >>> from fastmob.models import Gravity
        >>> places = pd.DataFrame({
        ...     "tile_id": range(6),
        ...     "lat": [45.0, 45.1, 45.3, 45.2, 45.6, 45.5],
        ...     "lng": [7.0, 7.4, 7.1, 7.9, 7.6, 7.2],
        ...     "relevance": [9_000, 7_000, 5_000, 3_000, 8_000, 6_000],
        ...     "tot_outflow": [60_000, 50_000, 40_000, 30_000, 70_000, 45_000],
        ... })
        >>> locations = Locations.from_tessellation(places, tile_id_col="tile_id", lat_col="lat", lng_col="lng")
        >>> observed = Gravity(deterrence_func_args=[-2.0]).generate(locations, out_format="flows")
        >>> model = Gravity()
        >>> model.fit(observed)
        >>> float(round(model.deterrence_func_args[0], 2))
        -2.0
        >>> model.fit_summary().column("parameter").to_pylist()
        ['destination_exp', 'distance_coefficient']
        """
        singly = self._gravity_type != "globally constrained"
        cov = _resolve_cov_type(robust, cov_type)
        if singly and origin_relevance_column is not None:
            raise ValueError(
                "origin_relevance_column has no effect on the singly constrained model, which has one level for "
                "each origin; use gravity_type='globally constrained' to fit an origin size exponent"
            )
        if not singly:
            # Fail on a missing dependency before doing any work.
            try:
                import statsmodels.genmod.generalized_linear_model  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Gravity.fit with the globally constrained variant requires statsmodels. "
                    "Install it with `pip install statsmodels`."
                ) from exc

        if locations is None:
            locations = getattr(flow_df, "locations", None)
        if locations is None:
            raise AttributeError(
                "Gravity.fit requires a Locations catalogue: pass locations= or attach one to flow_df."
            )
        if not isinstance(locations, Locations):
            raise TypeError("Gravity.fit locations must be a Locations catalogue.")
        # Try native frames first: pandas exposes columns as attributes, which can
        # otherwise make a column named ``df`` look like a wrapper's table.
        try:
            frame = nw.from_native(flow_df, eager_only=True)
        except TypeError:
            frame = nw.from_native(flow_df.df, eager_only=True)
        missing = [col for col in (origin_col, destination_col, flow_col) if col not in frame.columns]
        if missing:
            raise KeyError(f"Gravity.fit missing flow columns: {missing}; available columns: {frame.columns}")
        self._load_fit_locations(
            locations.model_input(),
            origin_relevance_column or relevance_column,
            destination_relevance_column or relevance_column,
        )
        design, response, origin = self._training_data(frame, origin_col, destination_col, flow_col, include_zeros)
        if singly:
            self._fit_singly_constrained(design, response, origin, cov)
        else:
            self._fit_globally_constrained(design, response, cov)

    def _load_fit_locations(
        self,
        prepared: ModelLocations,
        origin_relevance_column: str,
        destination_relevance_column: str,
    ) -> None:
        """Keep each location's coordinates, origin size, destination size and row position by id."""
        self.lats_lngs = np.column_stack((np.asarray(prepared.latitudes), np.asarray(prepared.longitudes)))
        self.weights = np.asarray(prepared.values(destination_relevance_column), dtype=float)
        self.origin_weights = np.asarray(prepared.values(origin_relevance_column), dtype=float)
        self.tileid2index = {tileid: i for i, tileid in enumerate(prepared.location_ids().to_list())}

    def _training_data(
        self,
        flows: nw.DataFrame,
        origin_col: str,
        destination_col: str,
        flow_col: str,
        include_zeros: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build the regression arrays.

        1. Turn each usable observed pair into a design row (`_observed_row`).
        2. With ``include_zeros``, append the pairs without flow (`_zero_rows`).

        Returns
        -------
        design : numpy.ndarray
            One row of regressors per pair.
        response : numpy.ndarray
            Flow of each pair.
        origin : numpy.ndarray
            Row position of the origin of each pair.

        Raises
        ------
        ValueError
            If no observed pair is usable.
        """
        rows: list[list[float]] = []
        trips: list[float] = []
        pairs: list[tuple[int, int]] = []
        for flow in flows.iter_rows(named=True):
            observed = self._observed_row(flow[origin_col], flow[destination_col])
            if observed is None:
                continue
            pair, row = observed
            rows.append(row)
            trips.append(float(flow[flow_col]))
            pairs.append(pair)
        if not pairs:
            raise ValueError("flow_df has no usable origin-destination pair to fit")

        design = np.asarray(rows, dtype=float)
        response = np.asarray(trips, dtype=float)
        origin = np.asarray([pair[0] for pair in pairs])
        if include_zeros:
            extra, extra_origin = self._zero_rows(np.asarray(pairs))
            if len(extra):
                design = np.vstack([design, extra])
                response = np.concatenate([response, np.zeros(len(extra))])
                origin = np.concatenate([origin, extra_origin])
        return design, response, origin

    def _observed_row(
        self,
        id_origin: Hashable,
        id_destination: Hashable,
    ) -> tuple[tuple[int, int], list[float]] | None:
        """Return the positions and design row of an observed pair, or None when it cannot be used.

        A pair is left out when both ends are the same place, an id is not in the catalogue, a size it needs is not
        positive, or the two places have the same coordinates.
        """
        if id_origin == id_destination:
            return None
        try:
            origin = self.tileid2index[id_origin]
            destination = self.tileid2index[id_destination]
        except KeyError:
            return None
        weight_origin = self.origin_weights[origin]
        weight_destination = self.weights[destination]
        if weight_destination <= 0 or (self._gravity_type == "globally constrained" and weight_origin <= 0):
            return None
        distance = float(_core.haversine_km(*self.lats_lngs[origin], *self.lats_lngs[destination]))
        if distance <= 0:
            return None
        if self._gravity_type == "globally constrained":
            row = [1.0, np.log(weight_origin), np.log(weight_destination), self._distance_term(distance)]
        else:  # the origin enters through its own level, see _concentrated_poisson
            row = [np.log(weight_destination), self._distance_term(distance)]
        return (origin, destination), row

    def _distance_term(self, distance_km: float | np.ndarray) -> float | np.ndarray:
        """The regressor whose coefficient is the deterrence argument (``-d`` or ``log d``)."""
        return -distance_km if self._deterrence_func_type == "exponential" else np.log(distance_km)

    def _fit_singly_constrained(
        self,
        design: np.ndarray,
        response: np.ndarray,
        origin: np.ndarray,
        cov_type: str,
    ) -> None:
        """Fit ``destination_exp`` and the deterrence argument, with one level per origin."""
        results = _concentrated_poisson(design, response, origin, cov_type)
        self._store_fit(results, cov_type)
        self._origin_exp = 1.0
        self._destination_exp = results.params[0]
        self._deterrence_func_args = [results.params[1]]

    def _fit_globally_constrained(self, design: np.ndarray, response: np.ndarray, cov_type: str) -> None:
        """Fit both size exponents and the deterrence argument with a statsmodels GLM."""
        import statsmodels as sm
        from statsmodels.genmod.generalized_linear_model import GLM

        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError(
                "The gravity design matrix is rank-deficient: too few distinct origins or distances to fit"
            )
        poisson_model = GLM(
            response,
            design,
            family=sm.genmod.families.family.Poisson(
                link=getattr(sm.genmod.families.links, "Log", sm.genmod.families.links.log)()
            ),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The design matrix is rank-deficient")
            results = poisson_model.fit() if cov_type == "nonrobust" else poisson_model.fit(cov_type="HC0")
        if cov_type == "HC1":  # statsmodels' GLM does not apply the n / (n - k) factor itself
            results = _scaled(results, results.nobs / (results.nobs - len(results.params)))
        self._store_fit(results, cov_type)
        self._origin_exp = results.params[1]
        self._destination_exp = results.params[2]
        self._deterrence_func_args = [results.params[3]]

    def _zero_rows(self, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Design rows and origins of the pairs with no observed flow, among origins that have at least one.

        ``seen`` holds the observed ``(origin, destination)`` positions, one pair per row.
        """
        n = len(self.weights)
        missing = np.ones((n, n), dtype=bool)
        missing[seen[:, 0], seen[:, 1]] = False
        np.fill_diagonal(missing, False)
        has_flow = np.zeros(n, dtype=bool)
        has_flow[seen[:, 0]] = True
        missing &= has_flow[:, None] & (self.weights > 0)[None, :]
        if self._gravity_type == "globally constrained":
            missing &= (self.origin_weights > 0)[:, None]
        origin, destination = np.nonzero(missing)
        lat1, lng1 = np.radians(self.lats_lngs[origin]).T
        lat2, lng2 = np.radians(self.lats_lngs[destination]).T
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
        distance = 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        keep = distance > 0
        origin, destination, distance = origin[keep], destination[keep], distance[keep]
        distance_term = self._distance_term(distance)
        destination_term = np.log(self.weights[destination])
        if self._gravity_type == "globally constrained":
            return (
                np.column_stack(
                    [np.ones(len(origin)), np.log(self.origin_weights[origin]), destination_term, distance_term]
                ),
                origin,
            )
        return np.column_stack([destination_term, distance_term]), origin

    def _store_fit(self, results: _PoissonResults | GLMResults, cov_type: str) -> None:
        """Keep the summary table and the fit statistics of the Poisson regression."""
        if self._gravity_type == "globally constrained":
            names, positions = ["intercept", "origin_exp", "destination_exp", "distance_coefficient"], [0, 1, 2, 3]
        else:
            last = len(results.params) - 1
            names, positions = ["destination_exp", "distance_coefficient"], [last - 1, last]
        interval = np.asarray(results.conf_int())
        rows: dict[str, list] = {
            "parameter": [],
            "estimate": [],
            "std_error": [],
            "ci_low": [],
            "ci_high": [],
            "p_value": [],
        }
        for name, i in zip(names, positions):
            decay = name == "distance_coefficient" and self._deterrence_func_type == "exponential"
            low, high = interval[i, 0], interval[i, 1]
            rows["parameter"].append("distance_decay" if decay else name)
            rows["estimate"].append(float(results.params[i]))
            rows["std_error"].append(float(results.bse[i]))
            rows["ci_low"].append(float(low))
            rows["ci_high"].append(float(high))
            rows["p_value"].append(float(results.pvalues[i]))
        self._fit_summary = pa.table(rows)
        deviance, null = float(results.deviance), float(results.null_deviance)
        self._fit_statistics: _FitStatistics = {
            "n_observations": int(results.nobs),
            "log_likelihood": float(results.llf),
            "deviance": deviance,
            "pseudo_r_squared": 1.0 - deviance / null if null > 0 else float("nan"),
            "dispersion": float(results.pearson_chi2 / results.df_resid) if results.df_resid > 0 else float("nan"),
            "robust_errors": cov_type != "nonrobust",
            "cov_type": cov_type,
        }

    def fit_summary(self) -> pa.Table:
        """The fitted parameters with standard errors, confidence intervals and p-values.

        Returns
        -------
        pyarrow.Table
            One row per model parameter with ``parameter``, ``estimate``, ``std_error``, ``ci_low``,
            ``ci_high`` (95%) and ``p_value``. For the exponential deterrence function the distance row is
            ``distance_decay``, the decay rate lambda of ``exp(-lambda * distance)`` in km^-1; otherwise ``distance_coefficient`` is the exponent of
            the distance.

        Raises
        ------
        RuntimeError
            If `fit` has not been called.
        """
        if not hasattr(self, "_fit_summary"):
            raise RuntimeError("Call fit() before fit_summary()")
        return self._fit_summary

    def fit_statistics(self) -> _FitStatistics:
        """Goodness-of-fit statistics of the last fit.

        Returns
        -------
        dict
            ``n_observations`` (flows used), ``log_likelihood``, ``deviance``, ``pseudo_r_squared`` (one minus
            the ratio of the deviance to the null deviance), ``dispersion`` (Pearson chi-squared per degree of
            freedom; well above 1 means overdispersion), ``robust_errors`` and ``cov_type`` (the covariance
            estimator of the standard errors).

        Raises
        ------
        RuntimeError
            If `fit` has not been called.
        """
        if not hasattr(self, "_fit_statistics"):
            raise RuntimeError("Call fit() before fit_statistics()")
        return self._fit_statistics
