"""Maximum-likelihood search: the Nelder-Mead simplex from several starting points, run in Rust."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fastmob._core import fit_distance_counts

from ._families import _Param
from ._likelihood import _Grid


def _starts(specs: list[_Param], rng: np.random.Generator, n: int = 6) -> list[np.ndarray]:
    """Draw ``n`` random starting points in the unconstrained space."""
    return [rng.normal(0.0, 1.5, size=len(specs)) for _ in range(n)]


def _fit_counts(
    family: str,
    specs: list[_Param],
    grid: _Grid,
    counts: np.ndarray,
    starts: Sequence[np.ndarray],
    *,
    step: float = 0.5,
    max_iter: int = 400,
    values: np.ndarray | None = None,
    fixed: tuple[int, float] | None = None,
    polish: bool = True,
) -> tuple[np.ndarray, float]:
    """Fit a family to binned counts by maximum likelihood.

    1. Search from every starting point with the Nelder-Mead simplex and keep the best result.
    2. Unless ``polish`` is off, search once more from there with a small simplex.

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
    starts : sequence of numpy.ndarray
        Starting points in the unconstrained space, one number per searched parameter.
    step : float, optional
        Size of the starting simplex.
    max_iter : int, optional
        Most iterations of each search.
    values : numpy.ndarray, optional
        The individual values; when given the exact likelihood is used instead of the grouped one.
    fixed : tuple of (int, float), optional
        Index and value of one parameter to hold instead of searching it.
    polish : bool, optional
        Whether to search once more around the best solution.

    Returns
    -------
    u : numpy.ndarray
        The best point of the searched parameters in the unconstrained space (see `_to_params`).
    neg_ll : float
        Its negative log-likelihood, ``1e300`` when it is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> from ._families import _default_specs
    >>> from ._transforms import _to_params
    >>> specs, grid = _default_specs("powerlaw", 1.0, 100.0, 1e5), _Grid(1.0, 100.0, 20)
    >>> counts = 1000 * grid.masses("powerlaw", [2.0])
    >>> u, _ = _fit_counts("powerlaw", specs, grid, counts, [np.array([0.0])])
    >>> round(float(_to_params(u, specs)[0]), 3)
    2.0
    """
    u, neg_ll = fit_distance_counts(
        family,
        [(sp.low, sp.high, sp.log) for sp in specs],
        grid.x.ravel(),
        grid.w.ravel(),
        np.ascontiguousarray(counts, dtype=float),
        None if values is None else np.ascontiguousarray(values, dtype=float),
        [float(v) for start in starts for v in start],
        step,
        max_iter,
        polish,
        fixed,
    )
    return np.array(u), neg_ll
