"""Information-theoretic metrics for comparing predicted and true mobility flows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from fastmob._core import kullback_leibler_divergence as _kullback_leibler_divergence

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def information_gain(true: ArrayLike, pred: ArrayLike) -> float:
    """Return the information gain (KL divergence variant) of true over pred.

    \\[
    \\mathrm{IG} = \\sum_i \\frac{y_i}{N} \\log\\left(\\frac{y_i}{\\hat{y}_i}\\right)
    \\]

    where \\(N = \\sum_i y_i\\). A term with \\(y_i = 0\\) is 0, the limit of \\(y \\log y\\).

    Only ``true`` is scaled by its total; ``pred`` is used as given, unlike in `kullback_leibler_divergence`.

    Parameters
    ----------
    true : array-like
        Ground truth target values, zero or positive.
    pred : array-like
        Estimated target values, positive wherever ``true`` is; a 0 there gives infinity.

    Returns
    -------
    float
        Information gain; 0.0 when ``pred`` equals ``true`` or when ``true`` sums to 0.

    Examples
    --------
    >>> from fastmob import information_gain
    >>> observed = [10, 20, 30, 40]
    >>> predicted = [12, 18, 33, 37]
    >>> print(round(information_gain(observed, predicted), 3))
    0.005
    """
    t = np.asarray(true, dtype=float)
    p = np.asarray(pred, dtype=float)
    n = float(np.sum(t))
    if n == 0.0:
        return 0.0
    t, p = np.broadcast_arrays(t, p)
    observed = t != 0
    return float(np.sum((t[observed] / n) * np.log(t[observed] / p[observed])))


def kullback_leibler_divergence(true: ArrayLike, pred: ArrayLike) -> float:
    """Return the Kullback–Leibler divergence \\(D_\\mathrm{KL}(\\mathrm{true}\\,\\|\\,\\mathrm{pred})\\).

    \\[
    D_\\mathrm{KL}(P \\,\\|\\, Q) = \\sum_k p_k \\log\\left(\\frac{p_k}{q_k}\\right)
    \\]

    Inputs are normalized to probability distributions before evaluation, as
    ``scipy.stats.entropy(true, pred)`` does.

    Parameters
    ----------
    true : array-like
        Probability distribution P (reference), or raw counts.
    pred : array-like
        Probability distribution Q (approximation), or raw counts, of the same length.

    Returns
    -------
    float
        KL divergence; 0.0 when the distributions are identical, infinity when ``true`` has mass where
        ``pred`` has none.

    Raises
    ------
    ValueError
        If the inputs have different lengths.

    Examples
    --------
    >>> from fastmob import kullback_leibler_divergence
    >>> observed = [10, 20, 30, 40]
    >>> predicted = [12, 18, 33, 37]
    >>> print(round(kullback_leibler_divergence(observed, predicted), 3))
    0.005
    """
    p = pa.array(true, type=pa.float64())
    q = pa.array(pred, type=pa.float64())
    return float(_kullback_leibler_divergence(p, q))
