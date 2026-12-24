"""The distribution families: their parameters, search ranges and densities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

FAMILIES = ("powerlaw", "shifted_powerlaw", "exponential", "lognormal", "truncated_powerlaw")

# By default a cutoff ``kappa`` can grow to this many times ``xmax``, where ``exp(-x / kappa)`` is practically 1.
_MAX_CUTOFF_FACTOR = 1000.0

# A parameter on this edge is a legitimate limit of the family, a simpler model, not a distorted shape.
# Keys are ``(family, parameter, edge)``, where edge -1 is the lower one and 1 the upper one.
_LIMITS = {
    ("shifted_powerlaw", "r0", -1): "powerlaw",
    ("truncated_powerlaw", "r0", -1): "power law with exponential cutoff (r0 = 0)",
    ("truncated_powerlaw", "kappa", 1): "shifted_powerlaw",
}


@dataclass(frozen=True)
class _Param:
    """One parameter of a family and its search range; ``log`` searches the range on a log scale."""

    name: str
    low: float
    high: float
    log: bool = False


def _default_specs(family: str, xmin: float, xmax: float, max_cutoff: float) -> list[_Param]:
    """List the parameters of a family with their default search ranges.

    1. Look up the family.
    2. Scale the ranges of the length parameters (``r0``, ``kappa``, ``mu``) with the fitted range.

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    xmin : float
        Lower end of the fitted range.
    xmax : float
        Upper end of the fitted range.
    max_cutoff : float
        Upper end of the range of ``kappa``.

    Returns
    -------
    list of _Param
        The parameters, in the order `_log_density` reads them.

    Raises
    ------
    ValueError
        If ``family`` is unknown.

    Examples
    --------
    >>> [spec.name for spec in _default_specs("truncated_powerlaw", 1.0, 100.0, 1e5)]
    ['r0', 'beta', 'kappa']
    """
    if family == "powerlaw":
        return [_Param("beta", 0.01, 10.0)]
    if family == "exponential":
        return [_Param("kappa", xmin * 0.01, max_cutoff, log=True)]
    if family == "lognormal":
        return [_Param("mu", math.log(xmin) - 5.0, math.log(xmax) + 5.0), _Param("sigma", 0.02, 10.0, log=True)]
    if family == "shifted_powerlaw":
        return [_Param("r0", xmin * 0.01, xmax, log=True), _Param("beta", 0.01, 6.0)]
    if family == "truncated_powerlaw":
        return [
            _Param("r0", xmin * 0.01, xmax, log=True),
            _Param("beta", 0.01, 6.0),
            _Param("kappa", xmin, max_cutoff, log=True),
        ]
    raise ValueError(f"Unknown family {family!r}; choose from {sorted(FAMILIES)}")


def _specs(
    family: str,
    xmin: float,
    xmax: float,
    max_cutoff: float,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> list[_Param]:
    """List the parameters of a family, with the caller's search ranges in place of the default ones.

    1. Take the default parameters from `_default_specs`.
    2. Reject names in ``bounds`` that the family does not have.
    3. Replace the range of each named parameter after checking it.

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    xmin : float
        Lower end of the fitted range.
    xmax : float
        Upper end of the fitted range.
    max_cutoff : float
        Upper end of the default range of ``kappa``.
    bounds : dict of str to tuple of float, optional
        ``(low, high)`` per parameter name.

    Returns
    -------
    list of _Param
        The parameters with their final ranges.

    Raises
    ------
    ValueError
        If ``family`` or a name in ``bounds`` is unknown, or a range is empty (or not positive on a log scale).

    Examples
    --------
    >>> _specs("powerlaw", 1.0, 100.0, 1e5, {"beta": (1, 3)})
    [_Param(name='beta', low=1.0, high=3.0, log=False)]
    """
    specs = _default_specs(family, xmin, xmax, max_cutoff)
    if not bounds:
        return specs
    names = [sp.name for sp in specs]
    unknown = sorted(set(bounds) - set(names))
    if unknown:
        raise ValueError(f"bounds names {unknown} are not parameters of {family!r}; its parameters are {names}")
    out = []
    for sp in specs:
        if sp.name in bounds:
            low, high = (float(b) for b in bounds[sp.name])
            if not low < high or (sp.log and low <= 0):
                raise ValueError(f"bounds for {sp.name!r} must satisfy low < high" + (" and low > 0" if sp.log else ""))
            sp = _Param(sp.name, low, high, sp.log)
        out.append(sp)
    return out


def _log_density(family: str, x: np.ndarray, p: Sequence[float]) -> np.ndarray:
    """Evaluate the unnormalised log-density of a family.

    1. Pick the family's formula; an unknown name falls through to the truncated power law. The optimiser has the
       same formulas in Rust.
    2. Apply it elementwise. The normalising constant is left out, since it depends on the range (see `_Grid`).

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    x : numpy.ndarray
        Positive points, of any shape.
    p : sequence of float
        The parameters, in the order of `_default_specs`.

    Returns
    -------
    numpy.ndarray
        ``log f(x)`` up to a constant, with the shape of ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> _log_density("exponential", np.array([2.0, 4.0]), [2.0]).tolist()
    [-1.0, -2.0]
    """
    if family == "powerlaw":
        return -p[0] * np.log(x)
    if family == "exponential":
        return -x / p[0]
    if family == "lognormal":
        z = np.log(x)
        return -z - (z - p[0]) ** 2 / (2.0 * p[1] ** 2)
    if family == "shifted_powerlaw":
        return -p[1] * np.log(x + p[0])
    return -p[1] * np.log(x + p[0]) - x / p[2]  # truncated_powerlaw: r0, beta, kappa
