"""The geometric bins, the likelihood of a family on them and the Kolmogorov-Smirnov distance."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._families import _log_density

# Gauss-Legendre rule used to integrate the density inside each bin.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)


class _Grid:
    """Geometric bins between ``xmin`` and ``xmax`` and the quadrature nodes inside them.

    Parameters
    ----------
    xmin : float
        Lower end of the first bin, positive.
    xmax : float
        Upper end of the last bin.
    bins : int
        Number of bins.

    Examples
    --------
    >>> _Grid(1.0, 4.0, 2).masses("powerlaw", [1.0]).tolist()
    [0.5, 0.5]
    """

    def __init__(self, xmin: float, xmax: float, bins: int) -> None:
        self.edges = np.geomspace(xmin, xmax, bins + 1)
        half = (self.edges[1:] - self.edges[:-1]) / 2.0
        mid = (self.edges[1:] + self.edges[:-1]) / 2.0
        self.x = mid[:, None] + half[:, None] * _NODES[None, :]
        self.w = half[:, None] * _WEIGHTS[None, :]

    def masses(self, family: str, p: Sequence[float]) -> np.ndarray:
        """Return the probability of each bin under the family, summing to 1 over the range."""
        logf = _log_density(family, self.x, p)
        logf -= logf.max()
        mass = (self.w * np.exp(logf)).sum(axis=1)
        return mass / mass.sum()

    def normaliser(self, family: str, p: Sequence[float]) -> tuple[float, float]:
        """Return ``(shift, total)`` such that the integral over the range is ``exp(shift) * total``.

        The largest log-density is factored out so that the exponential does not overflow or underflow.
        """
        logf = _log_density(family, self.x, p)
        shift = logf.max()
        return shift, (self.w * np.exp(logf - shift)).sum()


def _neg_ll(family: str, grid: _Grid, counts: np.ndarray, values: np.ndarray | None, p: Sequence[float]) -> float:
    """Return the negative log-likelihood of a family.

    1. Without ``values``, use the grouped likelihood of the bin counts.
    2. With ``values``, use the exact likelihood of the individual values, normalised on the grid's range.
    3. Return a huge number instead of NaN or infinity, so that the optimiser moves away.

    Parameters
    ----------
    family : str
        One of ``FAMILIES``.
    grid : _Grid
        The bins.
    counts : numpy.ndarray
        Observed count per bin.
    values : numpy.ndarray or None
        The individual values for the exact likelihood, or None for the grouped one.
    p : sequence of float
        The parameters.

    Returns
    -------
    float
        The negative log-likelihood, ``1e300`` when it is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> grid = _Grid(1.0, 4.0, 2)
    >>> round(_neg_ll("powerlaw", grid, np.array([3.0, 1.0]), None, [2.0]), 4)
    2.315
    """
    with np.errstate(all="ignore"):
        if values is None:
            mass = grid.masses(family, p)
            if not np.all(np.isfinite(mass)):
                return 1e300
            return float(-(counts * np.log(np.clip(mass, 1e-300, None))).sum())
        shift, total = grid.normaliser(family, p)
        ll = _log_density(family, values, p).sum() - len(values) * (shift + np.log(total))
    return float(-ll) if np.isfinite(ll) else 1e300


def _ks(counts: np.ndarray, mass: np.ndarray) -> float:
    """Return the largest gap between the observed and fitted cumulative distributions at the bin edges."""
    return float(np.abs(np.cumsum(counts) / counts.sum() - np.cumsum(mass)).max())
