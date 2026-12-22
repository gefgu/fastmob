"""Jensen-Shannon divergence and 1-D Wasserstein distance: inputs become Arrow ``float64`` arrays for Rust kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa

from fastmob._core import jensen_shannon as _jensen_shannon_divergence
from fastmob._core import wasserstein as _wasserstein
from fastmob.utils._common import _finite_arrow_array

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def jensen_shannon_divergence(distribution1: ArrayLike, distribution2: ArrayLike) -> float:
    """Return the Jensen-Shannon divergence between two distributions.

    Unlike `wasserstein_distance`, the two arrays are paired by index (one entry per category or bin), not
    independent samples.

    1. Convert both to Arrow ``float64``.
    2. In Rust, normalise each to sum to 1 (so raw counts work), counting non-finite entries as zero.
    3. Average the two Kullback-Leibler divergences (natural logarithm) to the midpoint distribution.

    Parameters
    ----------
    distribution1 : array-like
        Counts or probabilities per category.
    distribution2 : array-like
        Counts or probabilities for the same categories, in the same order.

    Returns
    -------
    float
        Between 0 (identical) and ``log(2)`` (no category in common).

    Raises
    ------
    ValueError
        If the two inputs have different lengths.

    Examples
    --------
    >>> from fastmob.measures.evaluation import jensen_shannon_divergence
    >>> round(jensen_shannon_divergence([1, 0], [0, 1]), 4)
    0.6931
    """
    p = pa.array(distribution1, type=pa.float64())
    q = pa.array(distribution2, type=pa.float64())
    return float(_jensen_shannon_divergence(p, q))


def wasserstein_distance(values1: ArrayLike, values2: ArrayLike) -> float:
    """Return the 1-D Wasserstein (earth mover's) distance between two empirical samples.

    The distance is the average amount by which the values of one sample must be moved to turn it into the
    other, in the units of the values.

    1. Convert both samples to Arrow ``float64`` and drop non-finite values.
    2. Compare their empirical distributions in Rust.

    Parameters
    ----------
    values1 : array-like
        First sample.
    values2 : array-like
        Second sample; its length may differ.

    Returns
    -------
    float
        Non-negative distance, 0 for identical samples; ``nan`` if a sample is empty.

    Examples
    --------
    >>> from fastmob.measures.evaluation import wasserstein_distance
    >>> wasserstein_distance([1.0, 2.0], [2.0, 3.0])
    1.0
    """
    v1 = _finite_arrow_array(values1)
    v2 = _finite_arrow_array(values2)
    if len(v1) == 0 or len(v2) == 0:
        return float("nan")
    return float(_wasserstein(v1, v2))
