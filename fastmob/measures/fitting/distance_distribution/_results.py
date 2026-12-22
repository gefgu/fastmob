"""The result of a distance-distribution fit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from ._families import _LIMITS, _MAX_CUTOFF_FACTOR, _default_specs, _log_density, _Param
from ._likelihood import _Grid
from ._profile import ProfileInterval, _profile_interval
from ._transforms import _position

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


@dataclass(frozen=True)
class DistributionFit:
    """A fitted distribution of positive values, with its uncertainty and fit quality.

    Parameters
    ----------
    family : str
        ``"powerlaw"``, ``"shifted_powerlaw"``, ``"exponential"``, ``"lognormal"`` or ``"truncated_powerlaw"``.
    parameters : dict
        Maximum-likelihood estimates by name.
    std_errors : dict
        Bootstrap standard errors (NaN when ``n_bootstrap=0`` and for parameters at a bound).
    ci_low : dict
        Lower bounds of the percentile bootstrap confidence intervals (NaN as for ``std_errors``).
    ci_high : dict
        Upper bounds of the percentile bootstrap confidence intervals.
    confidence : float
        Confidence level of the intervals.
    n : int
        Number of values inside ``[xmin, xmax]`` that were fitted.
    n_excluded : int
        Number of values left out because they are not positive or fall outside the range.
    xmin : float
        Lower end of the fitted range, in the units of the values.
    xmax : float
        Upper end of the fitted range.
    log_likelihood : float
        Grouped-data log-likelihood. Compare it between families fitted on the same range and bins;
        its absolute value is not meaningful.
    n_parameters : int
        Number of fitted parameters.
    aic : float
        Akaike information criterion, ``2k - 2 log L``.
    bic : float
        Bayesian information criterion, ``k log(n) - 2 log L``.
    ks_statistic : float
        Largest distance between the empirical and the fitted cumulative distribution at the bin edges.
    gof_p_value : float or None
        Parametric-bootstrap p-value of the KS distance, or None when ``n_gof=0``. With many observations
        every simple model is rejected, so read it together with the KS distance.
    at_bound : tuple of str
        Parameters that ended on the edge of their search range, so are not identified by the data (for
        example a cutoff ``kappa`` at its upper bound means that the data show no cutoff).
    edges : numpy.ndarray
        The bin edges.
    counts : numpy.ndarray
        The observed counts per bin.
    likelihood : str
        ``"grouped"`` (the likelihood of the bin counts) or ``"exact"`` (the likelihood of the individual values).
    bounds : dict
        The search range ``(low, high)`` of each parameter. A parameter that ends on one of these edges is in
        ``at_bound``.
    values : numpy.ndarray or None
        The fitted values inside the range, kept only for ``likelihood="exact"``.

    Examples
    --------
    >>> import numpy as np
    >>> from fastmob.measures.fitting import fit_distance_distribution
    >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
    >>> fit = fit_distance_distribution(x, "lognormal", n_bootstrap=0)
    >>> fit.family, sorted(fit.parameters)
    ('lognormal', ['mu', 'sigma'])
    """

    family: str
    parameters: dict[str, float]
    std_errors: dict[str, float]
    ci_low: dict[str, float]
    ci_high: dict[str, float]
    confidence: float
    n: int
    n_excluded: int
    xmin: float
    xmax: float
    log_likelihood: float
    n_parameters: int
    aic: float
    bic: float
    ks_statistic: float
    gof_p_value: float | None
    at_bound: tuple[str, ...]
    edges: np.ndarray = field(repr=False)
    counts: np.ndarray = field(repr=False)
    likelihood: str = "grouped"
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    values: np.ndarray | None = field(default=None, repr=False)

    @property
    def limits(self) -> dict[str, str]:
        """Parameters on the edge of their range that are a legitimate limit of the family, by the model they give.

        ``r0`` at its lower edge turns the shifted power law into the plain power law and the truncated power
        law into a power law with an exponential cutoff; ``kappa`` at its upper edge turns the truncated power
        law into the shifted one. These are simpler models inside the family, not a distorted shape.
        """
        found = {}
        for sp in self._specs():
            if sp.name not in self.at_bound:
                continue
            side = -1 if _position(self.parameters[sp.name], sp) < 0.5 else 1
            if (self.family, sp.name, side) in _LIMITS:
                found[sp.name] = _LIMITS[self.family, sp.name, side]
        return found

    @property
    def degenerate(self) -> tuple[str, ...]:
        """Parameters on the edge of their range that are not a legitimate limit (see ``limits``).

        These mark a distorted fit, for example a shifted power law whose ``beta`` is at its upper limit, which
        imitates an exponential, so its likelihood and AIC rank say little.
        """
        return tuple(n for n in self.at_bound if n not in self.limits)

    def _specs(self) -> list[_Param]:
        """Return the fit's parameters with the search ranges it used."""
        specs = _default_specs(self.family, self.xmin, self.xmax, _MAX_CUTOFF_FACTOR * self.xmax)
        return [_Param(sp.name, *self.bounds.get(sp.name, (sp.low, sp.high)), sp.log) for sp in specs]

    def _loglik_terms(self) -> tuple[np.ndarray, np.ndarray]:
        """Log-likelihood contribution of each bin (grouped) or value (exact), and how many values it stands for."""
        grid, p = self._grid()
        if self.values is None:
            mass = grid.masses(self.family, p)
            seen = self.counts > 0
            return np.log(mass[seen]), self.counts[seen]
        shift, total = grid.normaliser(self.family, p)
        return _log_density(self.family, self.values, p) - (shift + np.log(total)), np.ones(len(self.values))

    def _grid(self) -> tuple[_Grid, np.ndarray]:
        """Return the fit's bins and its parameter values in order."""
        grid = _Grid(self.xmin, self.xmax, len(self.counts))
        return grid, np.array(list(self.parameters.values()))

    def pdf(self, x: ArrayLike) -> np.ndarray:
        """Probability density at ``x`` of the fitted distribution, normalised on ``[xmin, xmax]``.

        Parameters
        ----------
        x : array-like
            Positive points, in the units of the fitted values.

        Returns
        -------
        numpy.ndarray
            The density at each point; 0 outside ``[xmin, xmax]``.

        Examples
        --------
        >>> import numpy as np
        >>> from fastmob.measures.fitting import fit_distance_distribution
        >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
        >>> fit = fit_distance_distribution(x, "lognormal", n_bootstrap=0)
        >>> float(fit.pdf(fit.xmax * 2))
        0.0
        """
        grid, p = self._grid()
        x = np.asarray(x, dtype=float)
        shift, total = grid.normaliser(self.family, p)
        inside = (x >= self.xmin) & (x <= self.xmax)
        with np.errstate(all="ignore"):
            values = np.exp(_log_density(self.family, np.where(inside, x, self.xmin), p) - shift) / total
        return np.where(inside, values, 0.0)

    def cdf(self, x: ArrayLike) -> np.ndarray:
        """Cumulative distribution function at ``x`` of the fitted distribution.

        Parameters
        ----------
        x : array-like
            Positive points, in the units of the fitted values.

        Returns
        -------
        numpy.ndarray
            The probability of a value at most ``x``, interpolated between the bin edges.

        Examples
        --------
        >>> import numpy as np
        >>> from fastmob.measures.fitting import fit_distance_distribution
        >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
        >>> fit = fit_distance_distribution(x, "lognormal", n_bootstrap=0)
        >>> round(float(fit.cdf(fit.xmax)), 6)
        1.0
        """
        grid, p = self._grid()
        cumulative = np.concatenate([[0.0], np.cumsum(grid.masses(self.family, p))])
        x = np.asarray(x, dtype=float)
        return np.interp(np.log(np.clip(x, self.xmin, self.xmax)), np.log(self.edges), cumulative)

    def profile(self, parameter: str, confidence: float | None = None) -> ProfileInterval:
        """Profile-likelihood interval of one parameter.

        The parameter is fixed at a value, the other parameters are refitted (from several starting points), and
        the interval is where the likelihood-ratio statistic ``2 (log L_max - log L_profile)`` stays below the
        chi-squared quantile with one degree of freedom. Each end is found by bisection from the estimate, so
        the result does not depend on a grid. Unlike the percentile bootstrap it is defined for a parameter that
        the data cannot pin down: when the statistic is still below the quantile at the edge of the search
        range, that end is reported as open (for a cutoff ``kappa`` it reads "kappa is at least X km"). The
        interval treats the values as independent, and it is the contiguous region around the estimate.
        ``nuisance_at_bound`` lists the other parameters that reach the edge of their range at the ends of
        the interval: then the interval is partly decided by a degenerate shape (for example a steep shifted
        power law standing in for an exponential), not only by the parameter.

        Parameters
        ----------
        parameter : str
            Name of a parameter of the fitted family, as in ``parameters``.
        confidence : float, optional
            Confidence level. Default: the level of the fit.

        Returns
        -------
        ProfileInterval
            The interval, which ends are open, the nuisance parameters at a bound, and the profile curve as a
            table of the points that were evaluated.

        Raises
        ------
        ValueError
            If ``parameter`` is not a parameter of the family, or ``confidence`` is invalid.

        Examples
        --------
        >>> import numpy as np
        >>> from fastmob.measures.fitting import fit_distance_distribution
        >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
        >>> interval = fit_distance_distribution(x, "lognormal", n_bootstrap=0).profile("mu")
        >>> interval.low < interval.estimate < interval.high
        True
        """
        return _profile_interval(self, parameter, self.confidence if confidence is None else confidence)

    def summary(self) -> pa.Table:
        """The estimates as a table.

        Returns
        -------
        pyarrow.Table
            One row per parameter with ``parameter``, ``estimate``, ``std_error``, ``ci_low``, ``ci_high`` and
            ``at_bound`` (True when the estimate is on the edge of its search range).

        Examples
        --------
        >>> import numpy as np
        >>> from fastmob.measures.fitting import fit_distance_distribution
        >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
        >>> fit_distance_distribution(x, "lognormal", n_bootstrap=0).summary().column("parameter").to_pylist()
        ['mu', 'sigma']
        """
        names = list(self.parameters)
        return pa.table(
            {
                "parameter": names,
                "estimate": [self.parameters[n] for n in names],
                "std_error": [self.std_errors[n] for n in names],
                "ci_low": [self.ci_low[n] for n in names],
                "ci_high": [self.ci_high[n] for n in names],
                "at_bound": [n in self.at_bound for n in names],
            }
        )
