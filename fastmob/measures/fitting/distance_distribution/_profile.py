"""Profile-likelihood intervals of one parameter of a fitted distribution."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from ._likelihood import _neg_ll
from ._optimise import _nelder_mead
from ._transforms import _BOUND_MARGIN, _at_edge, _position, _to_params, _to_unconstrained, _value_at

if TYPE_CHECKING:
    from ._results import DistributionFit


@dataclass(frozen=True)
class ProfileInterval:
    """Profile-likelihood interval of one parameter, from `DistributionFit.profile`.

    Parameters
    ----------
    parameter : str
        The parameter name.
    estimate : float
        The maximum-likelihood estimate.
    low : float
        Lower end of the interval. When ``low_open`` this is the lower edge of the search range.
    high : float
        Upper end of the interval. When ``high_open`` this is the upper edge of the search range.
    low_open : bool
        True when the likelihood is still within the interval at the lower edge of the search range, so the
        data give no lower limit.
    high_open : bool
        True when the data give no upper limit (for a cutoff: no evidence of a cutoff below ``high``).
    confidence : float
        Confidence level.
    table : pyarrow.Table
        The profile curve at the points that were evaluated: ``value``, ``delta_deviance`` and ``inside``.
    nuisance_at_bound : tuple of str
        Other parameters of the family that reach the edge of their range at the ends of the interval. When
        there are any, a degenerate shape helps to decide the interval.

    Examples
    --------
    >>> import pyarrow as pa
    >>> from fastmob.measures.fitting import ProfileInterval
    >>> interval = ProfileInterval("kappa", 2000.0, 1039.0, 1e5, False, True, 0.95, pa.table({"value": [2000.0]}))
    >>> print(interval)
    kappa >= 1039 (95%; no upper limit), estimate 2000
    """

    parameter: str
    estimate: float
    low: float
    high: float
    low_open: bool
    high_open: bool
    confidence: float
    table: pa.Table = field(repr=False)
    nuisance_at_bound: tuple[str, ...] = ()

    def __str__(self) -> str:
        """The interval in words, such as ``kappa >= 1039 (95%; no upper limit)``."""
        level = f"{100 * self.confidence:g}%"
        if self.low_open and self.high_open:
            text = f"{self.parameter}: not identified (the whole search range is within the {level} interval)"
        elif self.high_open:
            text = f"{self.parameter} >= {self.low:.4g} ({level}; no upper limit), estimate {self.estimate:.4g}"
        elif self.low_open:
            text = f"{self.parameter} <= {self.high:.4g} ({level}; no lower limit), estimate {self.estimate:.4g}"
        else:
            text = f"{self.parameter} in [{self.low:.4g}, {self.high:.4g}] ({level}), estimate {self.estimate:.4g}"
        if self.nuisance_at_bound:
            text += f"; {', '.join(self.nuisance_at_bound)} at a bound along the profile"
        return text


class _Profile:
    """The profile likelihood of one parameter: fix it, refit the others, and record what was found.

    Positions ``t`` run from 0 (lower end of the parameter's range) to 1 (upper end). The refits start from the
    previous solution, so the order of the calls to `deviance` matters.
    """

    def __init__(self, fit: DistributionFit, parameter: str) -> None:
        specs = fit._specs()
        names = [sp.name for sp in specs]
        if parameter not in names:
            raise ValueError(f"{parameter!r} is not a parameter of {fit.family!r}; its parameters are {names}")
        self.fit = fit
        self.index = names.index(parameter)
        self.spec = specs[self.index]
        self.grid, _ = fit._grid()
        self.mle = np.array([fit.parameters[n] for n in names])
        self.free = [sp for i, sp in enumerate(specs) if i != self.index]
        self.rng = np.random.default_rng(0)
        # value of the parameter -> (likelihood-ratio statistic, other parameters on an edge there)
        self.evaluated: dict[float, tuple[float, tuple[str, ...]]] = {}
        self.start_from_mle()

    def start_from_mle(self) -> None:
        """Start the next refit of the other parameters from their maximum-likelihood estimates."""
        self.last = _to_unconstrained(np.delete(self.mle, self.index), self.free)

    def deviance(self, t: float) -> float:
        """Return ``2 (log L_max - log L_profile)`` with the parameter fixed at position ``t``.

        1. Fix the parameter and refit the others from the last solution, the estimates and two random points.
        2. Record the statistic and which of the other parameters ended on the edge of their range.

        Parameters
        ----------
        t : float
            Position of the fixed value in the parameter's range.

        Returns
        -------
        float
            The likelihood-ratio statistic, at least 0.

        Examples
        --------
        >>> import numpy as np
        >>> from ._fit import fit_distance_distribution
        >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
        >>> profile = _Profile(fit_distance_distribution(x, "lognormal", n_bootstrap=0), "mu")
        >>> profile.deviance(0.0) > profile.deviance(_position(profile.mle[0], profile.spec))
        True
        """
        fit = self.fit
        value = _value_at(t, self.spec)
        if not self.free:
            best, edge = _neg_ll(fit.family, self.grid, fit.counts, fit.values, np.array([value])), ()
        else:

            def objective(u: np.ndarray) -> float:
                p = np.insert(_to_params(u, self.free), self.index, value)
                return _neg_ll(fit.family, self.grid, fit.counts, fit.values, p)

            starts = [self.last, _to_unconstrained(np.delete(self.mle, self.index), self.free)]
            starts += [starts[0] + self.rng.normal(0.0, 1.0, len(self.free)) for _ in range(2)]
            best, best_u = math.inf, None
            for start in starts:
                u, f = _nelder_mead(objective, start, step=0.3, max_iter=300)
                if f < best:
                    best, best_u = f, u
            self.last = best_u
            fitted = _to_params(best_u, self.free)
            edge = tuple(sp.name for sp, v in zip(self.free, fitted) if _at_edge(v, sp))
        delta = max(2.0 * (best + fit.log_likelihood), 0.0)
        self.evaluated[value] = (delta, edge)
        return delta

    def interval_end(self, bound: float, critical: float) -> tuple[float, bool, tuple[str, ...]]:
        """Find one end of the interval, on the side of the range edge ``bound`` (0.0 or 1.0).

        1. If the estimate already sits on that edge, the end is open.
        2. If the statistic at the edge is still below ``critical``, the data give no limit: the end is open.
        3. Otherwise bisect between the estimate and the edge for the point where it crosses ``critical``.

        Parameters
        ----------
        bound : float
            0.0 for the lower end, 1.0 for the upper one.
        critical : float
            Largest statistic inside the interval.

        Returns
        -------
        value : float
            The end of the interval, in the units of the parameter.
        is_open : bool
            True when it is the edge of the search range rather than a limit set by the data.
        nuisance : tuple of str
            Other parameters on the edge of their range at that point.

        Examples
        --------
        >>> import numpy as np
        >>> from ._fit import fit_distance_distribution
        >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
        >>> profile = _Profile(fit_distance_distribution(x, "lognormal", n_bootstrap=0), "mu")
        >>> value, is_open, _ = profile.interval_end(0.0, 3.84)
        >>> bool(value < profile.mle[0]), is_open
        (True, False)
        """
        t_hat = min(max(_position(self.mle[self.index], self.spec), 0.0), 1.0)
        if abs(t_hat - bound) < _BOUND_MARGIN:  # the estimate is on this edge: no search on this side
            return _value_at(bound, self.spec), True, ()
        if self.deviance(bound) <= critical:
            value = _value_at(bound, self.spec)
            return value, True, self.evaluated[value][1]
        inner, outer = t_hat, bound  # deviance(inner) <= critical < deviance(outer)
        if self.free:
            self.start_from_mle()
        for _ in range(40):
            middle = 0.5 * (inner + outer)
            if abs(outer - inner) < 1e-4:
                break
            if self.deviance(middle) <= critical:
                inner = middle
            else:
                outer = middle
        value = _value_at(inner, self.spec)
        return value, False, self.evaluated[value][1]


def _profile_interval(fit: DistributionFit, parameter: str, confidence: float) -> ProfileInterval:
    """Compute the profile-likelihood interval of one parameter of a fit.

    1. Take the chi-squared quantile with one degree of freedom at ``confidence``.
    2. Search for the lower end and then the upper end with `_Profile.interval_end`.
    3. Collect every evaluated point, and the estimate itself, into the profile table.

    Parameters
    ----------
    fit : DistributionFit
        The fitted distribution.
    parameter : str
        Name of one of its parameters.
    confidence : float
        Confidence level, between 0 and 1.

    Returns
    -------
    ProfileInterval
        The interval and the profile curve.

    Raises
    ------
    ValueError
        If ``confidence`` or ``parameter`` is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> from ._fit import fit_distance_distribution
    >>> x = np.random.default_rng(1).lognormal(1.0, 0.8, size=500)
    >>> interval = _profile_interval(fit_distance_distribution(x, "lognormal", n_bootstrap=0), "mu", 0.95)
    >>> interval.low < interval.estimate < interval.high
    True
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    profile = _Profile(fit, parameter)
    critical = NormalDist().inv_cdf(0.5 + confidence / 2.0) ** 2
    low, low_open, low_nuisance = profile.interval_end(0.0, critical)
    high, high_open, high_nuisance = profile.interval_end(1.0, critical)
    estimate = float(profile.mle[profile.index])
    profile.evaluated[estimate] = (0.0, ())
    points = sorted(profile.evaluated)
    table = pa.table(
        {
            "value": points,
            "delta_deviance": [profile.evaluated[v][0] for v in points],
            "inside": [profile.evaluated[v][0] <= critical for v in points],
        }
    )
    return ProfileInterval(
        parameter=parameter,
        estimate=estimate,
        low=float(low),
        high=float(high),
        low_open=low_open,
        high_open=high_open,
        confidence=confidence,
        table=table,
        nuisance_at_bound=tuple(sorted({*low_nuisance, *high_nuisance})),
    )
