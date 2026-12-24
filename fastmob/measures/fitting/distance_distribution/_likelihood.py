"""The geometric bins, a family's probabilities on them and the Kolmogorov-Smirnov distance."""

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


def _ks(counts: np.ndarray, mass: np.ndarray) -> float:
    """Return the largest gap between the observed and fitted cumulative distributions at the bin edges."""
    return float(np.abs(np.cumsum(counts) / counts.sum() - np.cumsum(mass)).max())
