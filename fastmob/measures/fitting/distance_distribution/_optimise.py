"""Derivative-free maximum-likelihood search (Nelder-Mead with several starting points)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ._families import _Param
from ._likelihood import _Grid, _neg_ll
from ._transforms import _to_params


def _nelder_mead(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    step: float = 0.5,
    max_iter: int = 400,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Minimise a function with the Nelder-Mead simplex method.

    1. Build the starting simplex: ``x0`` and one point ``step`` away along each axis.
    2. Each iteration replaces the worst point by its reflection, expansion or contraction through the others.
    3. If none of those helps, shrink the simplex towards the best point.
    4. Stop when the values and the points have both converged, or after ``max_iter`` iterations.

    Parameters
    ----------
    f : callable
        Function of a 1-D array to minimise.
    x0 : numpy.ndarray
        Starting point.
    step : float, optional
        Size of the starting simplex.
    max_iter : int, optional
        Most iterations.
    tol : float, optional
        Relative spread of the values below which the search can stop.

    Returns
    -------
    x : numpy.ndarray
        The best point found.
    value : float
        ``f(x)``.

    Examples
    --------
    >>> import numpy as np
    >>> x, _ = _nelder_mead(lambda v: float(((v - 3.0) ** 2).sum()), np.array([0.0]))
    >>> round(float(x[0]), 3)
    3.0
    """
    n = len(x0)
    simplex = np.vstack([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
    values = np.array([f(v) for v in simplex])
    for _ in range(max_iter):
        order = np.argsort(values)
        simplex, values = simplex[order], values[order]
        if abs(values[-1] - values[0]) < tol * (1.0 + abs(values[0])) and np.ptp(simplex, axis=0).max() < 1e-6:
            break
        centroid = simplex[:-1].mean(axis=0)
        reflected = centroid + (centroid - simplex[-1])
        fr = f(reflected)
        if fr < values[0]:
            expanded = centroid + 2.0 * (centroid - simplex[-1])
            fe = f(expanded)
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = centroid + 0.5 * ((reflected if fr < values[-1] else simplex[-1]) - centroid)
            fc = f(contracted)
            if fc < min(fr, values[-1]):
                simplex[-1], values[-1] = contracted, fc
            else:
                simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                values[1:] = [f(v) for v in simplex[1:]]
    best = int(np.argmin(values))
    return simplex[best], float(values[best])


def _starts(specs: list[_Param], rng: np.random.Generator, n: int = 6) -> list[np.ndarray]:
    """Draw ``n`` random starting points in the unconstrained space."""
    return [rng.normal(0.0, 1.5, size=len(specs)) for _ in range(n)]


def _fit_counts(
    family: str,
    specs: list[_Param],
    grid: _Grid,
    counts: np.ndarray,
    starts: list[np.ndarray],
    *,
    step: float = 0.5,
    max_iter: int = 400,
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit a family to binned counts by maximum likelihood.

    1. Run `_nelder_mead` from every starting point and keep the best result.
    2. Polish it with one more search from there with a small simplex.

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    specs : list of _Param
        The parameters and their ranges.
    grid : _Grid
        The bins.
    counts : numpy.ndarray
        Observed count per bin.
    starts : list of numpy.ndarray
        Starting points in the unconstrained space.
    step : float, optional
        Size of the starting simplex.
    max_iter : int, optional
        Most iterations of each search.
    values : numpy.ndarray, optional
        The individual values; when given the exact likelihood is used instead of the grouped one.

    Returns
    -------
    u : numpy.ndarray
        The best point in the unconstrained space (see `_to_params`).
    neg_ll : float
        Its negative log-likelihood.

    Examples
    --------
    >>> import numpy as np
    >>> from ._families import _default_specs
    >>> specs, grid = _default_specs("powerlaw", 1.0, 100.0, 1e5), _Grid(1.0, 100.0, 20)
    >>> counts = 1000 * grid.masses("powerlaw", [2.0])
    >>> u, _ = _fit_counts("powerlaw", specs, grid, counts, [np.array([0.0])])
    >>> round(float(_to_params(u, specs)[0]), 3)
    2.0
    """

    def objective(u: np.ndarray) -> float:
        return _neg_ll(family, grid, counts, values, _to_params(u, specs))

    best_u, best_f = None, math.inf
    for start in starts:
        u, value = _nelder_mead(objective, start, step=step, max_iter=max_iter)
        if value < best_f:
            best_u, best_f = u, value
    u, value = _nelder_mead(objective, best_u, step=0.05, max_iter=max_iter)  # polish
    return (u, value) if value < best_f else (best_u, best_f)
