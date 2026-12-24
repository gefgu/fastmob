"""Fit one family to positive values: binning, maximum likelihood, bootstrap and goodness of fit."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._families import _MAX_CUTOFF_FACTOR, _Param, _specs
from ._likelihood import _Grid, _ks
from ._optimise import _fit_counts, _starts
from ._results import DistributionFit
from ._transforms import _at_edge, _to_params

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, DTypeLike


class _Binned(NamedTuple):
    """The values of a fit, binned on the fitted range.

    Parameters
    ----------
    counts : numpy.ndarray
        ``float64`` number of values per bin.
    n_excluded : int
        Finite values left out because they are not positive or fall outside the range.
    xmin : float
        Lower end of the fitted range.
    xmax : float
        Upper end of the fitted range.
    per_group : numpy.ndarray or None
        ``(n_groups, bins)`` counts per group label, or None without groups.
    values : numpy.ndarray
        The values inside the range.
    codes : numpy.ndarray or None
        Dense group code of each of ``values``, or None without groups.
    """

    counts: np.ndarray
    n_excluded: int
    xmin: float
    xmax: float
    per_group: np.ndarray | None
    values: np.ndarray
    codes: np.ndarray | None


def _flat_array(values: ArrayLike, dtype: DTypeLike | None = None) -> np.ndarray:
    """Return an array-like or a column of any backend as a 1-D NumPy array."""
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()
    return np.asarray(values, dtype=dtype).ravel()


def _prepare(
    values: ArrayLike, xmin: float | None, xmax: float | None, bins: int, groups: ArrayLike | None = None
) -> _Binned:
    """Clean the input values and count them into geometric bins.

    1. Keep the finite, positive values, with their group labels.
    2. Take the range from the data where ``xmin`` or ``xmax`` is not given, and check it.
    3. Count the values inside the range, in total and, with ``groups``, per group.

    Parameters
    ----------
    values : array-like
        The values to fit.
    xmin : float or None
        Lower end of the range; None for the smallest positive value.
    xmax : float or None
        Upper end of the range; None for the largest value.
    bins : int
        Number of geometric bins, at least 10.
    groups : array-like, optional
        One label per value.

    Returns
    -------
    _Binned
        The counts, the range and the values that were kept.

    Raises
    ------
    ValueError
        If ``groups`` has the wrong length, fewer than 20 values are usable, or the range or ``bins`` is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> binned = _prepare(np.arange(-1.0, 100.0), None, None, 10)
    >>> binned.xmin, binned.xmax, int(binned.counts.sum()), binned.n_excluded
    (1.0, 99.0, 99, 2)
    """
    raw = _flat_array(values, float)
    label = None
    if groups is not None:
        label = _flat_array(groups)
        if len(label) != len(raw):
            raise ValueError("groups must have one entry per value")
    finite = np.isfinite(raw)
    array = raw[finite]
    label = label[finite] if label is not None else None
    keep = array > 0
    positive = array[keep]
    label = label[keep] if label is not None else None
    if positive.size < 20:
        raise ValueError("At least 20 positive finite values are needed to fit a distribution")
    lo = float(positive.min()) if xmin is None else float(xmin)
    hi = float(positive.max()) if xmax is None else float(xmax)
    if not 0 < lo < hi:
        raise ValueError("xmin and xmax must satisfy 0 < xmin < xmax")
    if bins < 10:
        raise ValueError("bins must be at least 10")
    in_range = (positive >= lo) & (positive <= hi)
    inside = positive[in_range]
    if inside.size < 20:
        raise ValueError("Fewer than 20 values lie inside [xmin, xmax]")
    edges = np.geomspace(lo, hi, bins + 1)
    counts, _ = np.histogram(inside, bins=edges)
    per_group = None
    codes = None
    if label is not None:
        codes = np.unique(label[in_range], return_inverse=True)[1]
        which = np.clip(np.searchsorted(edges, inside, side="right") - 1, 0, bins - 1)
        per_group = np.zeros((codes.max() + 1, bins))
        np.add.at(per_group, (codes, which), 1.0)
    return _Binned(counts.astype(float), int(array.size - inside.size), lo, hi, per_group, inside, codes)


def _bootstrap_parameters(
    family: str,
    specs: list[_Param],
    grid: _Grid,
    binned: _Binned,
    u: np.ndarray,
    exact: np.ndarray | None,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Refit bootstrap resamples of the data and return the parameters of each.

    1. Resample whole groups when the data have groups, since their values are not independent; else resample
       single values (grouped likelihood: a multinomial draw of the bin counts).
    2. Refit each resample from the solution ``u``.

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    specs : list of _Param
        The parameters and their ranges.
    grid : _Grid
        The bins.
    binned : _Binned
        The data of the fit.
    u : numpy.ndarray
        The fitted solution in the unconstrained space.
    exact : numpy.ndarray or None
        The values when the likelihood is exact, else None.
    n_bootstrap : int
        Number of resamples.
    rng : numpy.random.Generator
        Source of the draws; consumed in resample order.

    Returns
    -------
    numpy.ndarray
        ``(n_bootstrap, n_parameters)`` estimates.

    Examples
    --------
    >>> import numpy as np
    >>> from ._families import _default_specs
    >>> binned = _prepare(np.random.default_rng(0).pareto(1.5, size=500) + 1.0, None, None, 20)
    >>> specs, grid = _default_specs("powerlaw", binned.xmin, binned.xmax, 1e5), _Grid(binned.xmin, binned.xmax, 20)
    >>> _bootstrap_parameters(
    ...     "powerlaw", specs, grid, binned, np.array([0.0]), None, 3, np.random.default_rng(0)
    ... ).shape
    (3, 1)
    """
    counts, per_group, codes = binned.counts, binned.per_group, binned.codes
    n = int(counts.sum())
    draws = np.empty((n_bootstrap, len(specs)))
    if exact is not None and codes is not None:
        order = np.argsort(codes, kind="stable")
        by_group = np.split(exact[order], np.cumsum(np.bincount(codes))[:-1])
    for b in range(n_bootstrap):
        resampled_values = None
        if exact is not None:
            if codes is None:
                resampled_values = rng.choice(exact, size=n)
            else:
                chosen = rng.integers(0, len(by_group), len(by_group))
                resampled_values = np.concatenate([by_group[i] for i in chosen])
            resampled = counts
        elif per_group is None:
            resampled = rng.multinomial(n, counts / n).astype(float)
        else:
            resampled = per_group[rng.integers(0, len(per_group), len(per_group))].sum(axis=0)
        ub, _ = _fit_counts(family, specs, grid, resampled, [u], step=0.1, max_iter=200, values=resampled_values)
        draws[b] = _to_params(ub, specs)
    return draws


def _gof_p_value(
    family: str,
    specs: list[_Param],
    grid: _Grid,
    mass: np.ndarray,
    n: int,
    u: np.ndarray,
    ks: float,
    n_gof: int,
    rng: np.random.Generator,
) -> float:
    """Parametric-bootstrap p-value of the Kolmogorov-Smirnov distance.

    1. Simulate ``n`` values from the fitted bin probabilities.
    2. Refit them and measure their distance to their own fit.
    3. Count how often the distance is at least the observed one, with one added to both numbers.

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    specs : list of _Param
        The parameters and their ranges.
    grid : _Grid
        The bins.
    mass : numpy.ndarray
        Fitted probability of each bin.
    n : int
        Number of values fitted.
    u : numpy.ndarray
        The fitted solution in the unconstrained space.
    ks : float
        The observed distance.
    n_gof : int
        Number of simulations.
    rng : numpy.random.Generator
        Source of the draws.

    Returns
    -------
    float
        The p-value.

    Examples
    --------
    >>> import numpy as np
    >>> from ._families import _default_specs
    >>> specs, grid = _default_specs("powerlaw", 1.0, 100.0, 1e5), _Grid(1.0, 100.0, 20)
    >>> mass = grid.masses("powerlaw", [2.0])
    >>> _gof_p_value("powerlaw", specs, grid, mass, 100, np.array([0.0]), 1.0, 3, np.random.default_rng(0))
    0.25
    """
    exceed = 0
    for _ in range(n_gof):
        simulated = rng.multinomial(n, mass).astype(float)
        us, _ = _fit_counts(family, specs, grid, simulated, [u], step=0.1, max_iter=200)
        exceed += _ks(simulated, grid.masses(family, _to_params(us, specs))) >= ks
    return (exceed + 1) / (n_gof + 1)


class _Uncertainty(NamedTuple):
    """Bootstrap uncertainty by parameter name, NaN where there is none.

    Parameters
    ----------
    std_errors : dict
        Standard errors.
    ci_low : dict
        Lower ends of the percentile intervals.
    ci_high : dict
        Upper ends of the percentile intervals.
    """

    std_errors: dict[str, float]
    ci_low: dict[str, float]
    ci_high: dict[str, float]


def _summarise_draws(specs: list[_Param], draws: np.ndarray | None, confidence: float) -> _Uncertainty:
    """Turn bootstrap estimates into standard errors and percentile intervals.

    1. Start with NaN for every parameter.
    2. Without draws, stop there. Otherwise take each column's standard deviation (NaN for a single draw) and
       its ``(1 - confidence) / 2`` quantiles.

    Parameters
    ----------
    specs : list of _Param
        The parameters, one per column of ``draws``.
    draws : numpy.ndarray or None
        ``(n_bootstrap, n_parameters)`` estimates, or None without a bootstrap.
    confidence : float
        Confidence level of the intervals.

    Returns
    -------
    _Uncertainty
        The errors and interval ends.

    Examples
    --------
    >>> import numpy as np
    >>> _summarise_draws([_Param("beta", 1.0, 3.0)], np.array([[1.0], [2.0], [3.0]]), 0.5).ci_low
    {'beta': 1.5}
    """
    uncertainty = _Uncertainty(*({s.name: math.nan for s in specs} for _ in range(3)))
    if draws is None:
        return uncertainty
    alpha = (1.0 - confidence) / 2.0
    for i, s in enumerate(specs):
        uncertainty.std_errors[s.name] = float(draws[:, i].std(ddof=1)) if len(draws) > 1 else math.nan
        uncertainty.ci_low[s.name] = float(np.quantile(draws[:, i], alpha))
        uncertainty.ci_high[s.name] = float(np.quantile(draws[:, i], 1.0 - alpha))
    return uncertainty


def fit_distance_distribution(
    values: ArrayLike,
    family: str = "truncated_powerlaw",
    *,
    xmin: float | None = None,
    xmax: float | None = None,
    bins: int = 200,
    n_bootstrap: int = 100,
    confidence: float = 0.95,
    n_gof: int = 0,
    groups: ArrayLike | None = None,
    max_cutoff: float | None = None,
    bounds: dict[str, tuple[float, float]] | None = None,
    likelihood: str = "grouped",
    random_state: int | None = 0,
) -> DistributionFit:
    """Fit a distribution to positive values by maximum likelihood, with confidence intervals.

    The values are grouped into geometric bins on ``[xmin, xmax]`` and the family is fitted by maximising the
    multinomial log-likelihood of the bin counts. The confidence intervals are percentile intervals of a
    bootstrap of the bin counts, which treats the values as independent: when they come from a limited number
    of people pass ``groups`` so that whole people are resampled. When ``n_gof`` is positive, a parametric
    bootstrap gives a p-value for the Kolmogorov-Smirnov distance. Values that are zero, negative, not finite or outside the range are left
    out and counted in ``n_excluded``, so state the range when you report a fit: the estimates depend on it.

    The families are ``f(x) ∝ x^-beta`` (``"powerlaw"``), ``exp(-x / kappa)`` (``"exponential"``),
    a log-normal with parameters ``mu`` and ``sigma`` (``"lognormal"``), ``(x + r0)^-beta``
    (``"shifted_powerlaw"``) and ``(x + r0)^-beta exp(-x / kappa)`` (``"truncated_powerlaw"``, as in
    González et al., 2008). Comparing the last two shows whether the cutoff adds anything beyond the shift
    ``r0``. A parameter that
    ends on the edge of its search range is listed in ``at_bound``; for the truncated power law this
    typically means that the data have no cutoff.

    1. Keep the positive finite values and count them into the bins (`_prepare`).
    2. Maximise the likelihood from several random starting points (`_fit_counts`).
    3. Bootstrap the standard errors and intervals, then the goodness-of-fit p-value, when asked.
    4. Mark the parameters that ended on the edge of their range, which get no error or interval.

    Parameters
    ----------
    values : array-like
        Positive values such as jump lengths in kilometres. Pass a flat array; use ``numpy.concatenate`` on
        the lists returned by `jump_lengths`.
    family : str, optional
        One of ``"truncated_powerlaw"`` (default), ``"shifted_powerlaw"``, ``"powerlaw"``, ``"exponential"`` or
        ``"lognormal"``.
    xmin : float, optional
        Lower end of the fitted range. Default: the smallest positive value. Raise it to ignore GPS noise.
    xmax : float, optional
        Upper end of the fitted range. Default: the largest value, which makes the sample maximum a hard limit of
        the distribution and can hide a cutoff (the likelihood cannot tell a cutoff from the end of the data). When
        the study area has a known largest distance (the diagonal of its bounding box, or half the Earth's
        circumference for global data) pass it here; a warning is issued for the families with a cutoff when
        ``xmax`` is left out.
    bins : int, optional
        Number of geometric bins, at least 10. Default 200.
    n_bootstrap : int, optional
        Bootstrap replicates for the standard errors and intervals; 0 skips them. Default 100.
    confidence : float, optional
        Confidence level of the intervals, between 0 and 1. Default 0.95.
    n_gof : int, optional
        Parametric-bootstrap replicates for the goodness-of-fit p-value; 0 skips it. Default 0. The test treats
        the values as independent, so with clustered values (many jumps per user) it is too optimistic.
    groups : array-like, optional
        One label per value (for example the user id of each jump). When given, the bootstrap for the standard
        errors and intervals resamples whole groups instead of single values, which widens the intervals when
        the values of a group are alike. Use it whenever the values come from a limited number of people.
    max_cutoff : float, optional
        Largest value that ``kappa`` can take. Default 1,000 times ``xmax``, so that the cutoff factor is practically 1 over the whole range.
    bounds : dict, optional
        Search range ``{parameter: (low, high)}`` of any parameter, in the units of the values for ``r0`` and
        ``kappa``. It overrides the defaults (and ``max_cutoff``). Use it to check that a conclusion does not
        depend on the range; the defaults are ``beta`` 0.01 to 10 (6 for the shifted and truncated power laws),
        ``r0`` ``0.01 xmin`` to ``xmax``, ``kappa`` ``0.01 xmin`` (``xmin`` for the truncated power law) to
        ``1000 xmax``, ``mu`` ``log(xmin) - 5`` to ``log(xmax) + 5`` and ``sigma`` 0.02 to 10. ``r0``, ``kappa`` and
        ``sigma`` are searched on a log scale, so their lower bound must be positive.
    likelihood : {"grouped", "exact"}, optional
        ``"grouped"`` (default) maximises the likelihood of the bin counts, whose cost does not grow with the
        number of values. ``"exact"`` maximises the likelihood of the individual values (the density
        normalised on ``[xmin, xmax]``); it removes the approximation of the bins but every evaluation
        passes over all values, so it is slow beyond about 10^5 values, and ``n_gof`` is not available. The
        two likelihoods are not comparable with each other.
    random_state : int, optional
        Seed of the bootstrap. Default 0.

    Returns
    -------
    DistributionFit
        The estimates, intervals, likelihood, AIC, BIC, KS distance and the parameters at their bounds.

    Raises
    ------
    ValueError
        If ``family`` is unknown, fewer than 20 positive values (or 20 inside the range) are given, or the
        range, ``bins``, ``confidence``, ``likelihood`` or ``bounds`` is invalid, or ``n_gof`` is positive with
        ``likelihood="exact"``.

    See Also
    --------
    DistributionFit.profile : Profile-likelihood interval, also for a parameter at its bound.
    compare_distance_distributions : Fit several families and rank them by AIC.
    fit_values_to_truncated_powerlaw : The earlier histogram grid search.

    Examples
    --------
    >>> import numpy as np
    >>> from fastmob.measures.fitting import fit_distance_distribution
    >>> rng = np.random.default_rng(1)
    >>> jumps = rng.lognormal(mean=1.0, sigma=0.8, size=5000)
    >>> fit = fit_distance_distribution(jumps, "lognormal", n_bootstrap=20)
    >>> round(fit.parameters["mu"], 1), round(fit.parameters["sigma"], 1)
    (1.0, 0.8)
    >>> fit.at_bound
    ()
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if likelihood not in ("grouped", "exact"):
        raise ValueError('likelihood must be "grouped" or "exact"')
    if likelihood == "exact" and n_gof > 0:
        raise ValueError('n_gof needs likelihood="grouped"')
    binned = _prepare(values, xmin, xmax, bins, groups)
    lo, hi = binned.xmin, binned.xmax
    if xmax is None and family in ("truncated_powerlaw", "exponential"):
        warnings.warn(
            "xmax was not given, so the largest value is the upper limit of the fitted range; this can hide a "
            "cutoff. Pass xmax= the largest distance that is possible in your study area.",
            UserWarning,
            stacklevel=2,
        )
    cutoff = float(max_cutoff) if max_cutoff is not None else _MAX_CUTOFF_FACTOR * hi
    specs = _specs(family, lo, hi, cutoff, bounds)
    grid = _Grid(lo, hi, bins)
    rng = np.random.default_rng(random_state)
    exact = binned.values if likelihood == "exact" else None
    u, neg_ll = _fit_counts(family, specs, grid, binned.counts, _starts(specs, rng), values=exact)
    params = _to_params(u, specs)
    mass = grid.masses(family, params)
    n = int(binned.counts.sum())
    k = len(specs)
    ks = _ks(binned.counts, mass)

    draws = None
    if n_bootstrap > 0:
        draws = _bootstrap_parameters(family, specs, grid, binned, u, exact, n_bootstrap, rng)
    std_errors, ci_low, ci_high = _summarise_draws(specs, draws, confidence)

    p_value = _gof_p_value(family, specs, grid, mass, n, u, ks, n_gof, rng) if n_gof > 0 else None

    at_bound = tuple(s.name for i, s in enumerate(specs) if _at_edge(params[i], s))
    for name in at_bound:  # a parameter on the edge of its range has no meaningful error or interval
        std_errors[name] = ci_low[name] = ci_high[name] = math.nan
    return DistributionFit(
        family=family,
        parameters={s.name: float(params[i]) for i, s in enumerate(specs)},
        std_errors=std_errors,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=confidence,
        n=n,
        n_excluded=binned.n_excluded,
        xmin=lo,
        xmax=hi,
        log_likelihood=-neg_ll,
        n_parameters=k,
        aic=2.0 * k + 2.0 * neg_ll,
        bic=k * math.log(n) + 2.0 * neg_ll,
        ks_statistic=ks,
        gof_p_value=p_value,
        at_bound=at_bound,
        edges=grid.edges,
        counts=binned.counts,
        likelihood=likelihood,
        bounds={sp.name: (sp.low, sp.high) for sp in specs},
        values=exact,
    )
