"""Truncated power-law fitting by grid search on a log histogram."""

from __future__ import annotations

import numpy as np

from fastmob._core import fit_truncated_powerlaw_grid


def log_truncated_powerlaw(x: np.ndarray, c: float, r0: float, beta: float, kappa: float) -> np.ndarray:
    """Evaluate ``log(c * (x + r0)**(-beta) * exp(-x / kappa))``.

    Parameters
    ----------
    x : numpy.ndarray
        Points with ``x + r0 > 0``.
    c : float
        Prefactor, positive.
    r0 : float
        Shift of the power law.
    beta : float
        Exponent.
    kappa : float
        Cutoff scale.

    Returns
    -------
    numpy.ndarray
        The logarithm of the law at each point.

    Examples
    --------
    >>> import numpy as np
    >>> from fastmob.measures.fitting import log_truncated_powerlaw
    >>> log_truncated_powerlaw(np.array([1.0]), c=1.0, r0=0.0, beta=2.0, kappa=1.0).tolist()
    [-1.0]
    """
    return np.log(c) - beta * np.log(x + r0) - (x / kappa)


def fit_values_to_truncated_powerlaw(
    values: list[float] | np.ndarray,
    bins: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a truncated power law to positive values using a log histogram.

    For estimates with uncertainty use `fit_distance_distribution`; a grid search on a histogram is approximate.

    1. In Rust, turn the positive finite values into densities at the geometric centres of log-spaced bins,
       leaving out empty bins.
    2. Search a coarse grid of ``(r0, beta, kappa)`` for the smallest squared error of the log-densities, with
       ``c`` solved in closed form for every candidate.
    3. Search a finer grid around the best point.

    Parameters
    ----------
    values : list of float or numpy.ndarray
        The values; non-positive and non-finite ones are ignored.
    bins : int, optional
        Number of histogram bins, at most the number of usable values. Default 100.

    Returns
    -------
    parameters : numpy.ndarray
        ``[c, r0, beta, kappa]``.
    x : numpy.ndarray
        Centres of the occupied bins.
    y : numpy.ndarray
        Density in each of them.

    Raises
    ------
    ValueError
        If fewer than two usable values are given, they are all equal, or fewer than two bins are occupied.

    Examples
    --------
    >>> import numpy as np
    >>> from fastmob.measures.fitting import fit_values_to_truncated_powerlaw
    >>> values = np.random.default_rng(1).pareto(1.5, size=2000) + 1.0
    >>> parameters, x, y = fit_values_to_truncated_powerlaw(values, bins=20)
    >>> parameters.shape, len(x) == len(y)
    ((4,), True)
    """
    values_array = np.ascontiguousarray(values, dtype=np.float64)
    (c, r0, beta, kappa), x_data, y_data = fit_truncated_powerlaw_grid(values_array, bins)
    return np.array([c, r0, beta, kappa]), np.asarray(x_data), np.asarray(y_data)
