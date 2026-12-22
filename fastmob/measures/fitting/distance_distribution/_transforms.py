"""Map parameters between their search ranges and the optimiser's unconstrained space.

The optimiser moves a free number ``u`` per parameter. The logistic function turns it into a position in
``(0, 1)``, and that position is placed inside the parameter's range, linearly or on a log scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ._families import _Param

# A parameter this close to the end of its range (as a fraction of the range) counts as being on the edge.
_BOUND_MARGIN = 1e-3


def _value_at(t: float, sp: _Param) -> float:
    """Return the parameter value at position ``t`` (0 = low, 1 = high) of its range."""
    if sp.log:
        return math.exp(math.log(sp.low) + (math.log(sp.high) - math.log(sp.low)) * t)
    return sp.low + (sp.high - sp.low) * t


def _position(value: float, sp: _Param) -> float:
    """Return the position of a parameter value in its range (0 = low, 1 = high)."""
    if sp.log:
        return (math.log(value) - math.log(sp.low)) / (math.log(sp.high) - math.log(sp.low))
    return (value - sp.low) / (sp.high - sp.low)


def _at_edge(value: float, sp: _Param) -> bool:
    """True when the value sits on either end of its range, so the data do not identify it."""
    position = _position(value, sp)
    return position < _BOUND_MARGIN or position > 1 - _BOUND_MARGIN


def _to_params(u: np.ndarray, specs: list[_Param]) -> np.ndarray:
    """Turn unconstrained numbers into parameter values inside their ranges.

    1. Squash each number into ``(0, 1)`` with the logistic function, clipped to avoid overflow.
    2. Place that position in the parameter's range with `_value_at`.

    Parameters
    ----------
    u : numpy.ndarray
        One unconstrained number per parameter.
    specs : list of _Param
        The parameters and their ranges.

    Returns
    -------
    numpy.ndarray
        The parameter values.

    Examples
    --------
    >>> import numpy as np
    >>> _to_params(np.array([0.0]), [_Param("beta", 1.0, 3.0)]).tolist()
    [2.0]
    """
    s = 1.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0)))
    out = np.empty(len(specs))
    for i, sp in enumerate(specs):
        out[i] = _value_at(s[i], sp)
    return out


def _to_unconstrained(p: Sequence[float], specs: list[_Param]) -> np.ndarray:
    """Turn parameter values back into unconstrained numbers, the inverse of `_to_params`.

    1. Find the position of each value in its range.
    2. Keep it inside ``(0, 1)`` so that a value on the edge still has a finite image.
    3. Apply the logit.

    Parameters
    ----------
    p : sequence of float
        One value per parameter.
    specs : list of _Param
        The parameters and their ranges.

    Returns
    -------
    numpy.ndarray
        One unconstrained number per parameter.

    Examples
    --------
    >>> _to_unconstrained([2.0], [_Param("beta", 1.0, 3.0)]).tolist()
    [0.0]
    """
    u = np.empty(len(specs))
    for i, sp in enumerate(specs):
        s = min(max(_position(p[i], sp), 1e-9), 1 - 1e-9)
        u[i] = math.log(s / (1.0 - s))
    return u
