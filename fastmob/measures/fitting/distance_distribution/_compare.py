"""Rank several families fitted to the same values."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from ._families import FAMILIES, _default_specs
from ._fit import fit_distance_distribution

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def compare_distance_distributions(
    values: ArrayLike,
    families: Sequence[str] = FAMILIES,
    *,
    degenerate_last: bool = True,
    **kwargs: Any,
) -> pa.Table:
    """Fit several families to the same values and rank them by AIC.

    Every family is fitted on the same range and bins, so their likelihoods, AIC and BIC are comparable.
    A small AIC difference (under about 2) means the data cannot tell the families apart.

    A family with a parameter on the edge of its search range (``at_bound``) is a degenerate fit when the edge is
    not a legitimate limit of the family: the shape it reached is not the one the family is meant to describe (a
    shifted power law with ``beta`` at its upper limit is an exponential in disguise), so its AIC says little.
    ``r0`` at its lower edge (a power law, or a power law with an exponential cutoff) and ``kappa`` at its upper
    edge (no cutoff) are legitimate limits, so those fits are ranked normally; see `DistributionFit.limits`. With ``degenerate_last=True`` (the default)
    those families are listed after the others, ``delta_aic`` is measured from the best family that is not
    degenerate, and ``akaike_weight`` is computed among the families that are not degenerate only (it is
    missing for the others). A negative ``delta_aic`` on a degenerate row means that its likelihood is
    higher, which is what the degeneracy buys; do not read it as support.

    1. Fit each family, passing it the entries of ``bounds`` that name its parameters.
    2. Sort by AIC and, with ``degenerate_last``, move the degenerate fits to the end.
    3. Compute ``delta_aic`` and the Akaike weights against the reference set (the non-degenerate fits).

    Parameters
    ----------
    values : array-like
        Positive values, as for `fit_distance_distribution`.
    families : sequence of str, optional
        Families to compare. Default: all five.
    degenerate_last : bool, optional
        Rank families with a parameter at its bound after the others and leave them out of the Akaike
        weights. With False every family is ranked by AIC alone. Default True.
    **kwargs
        Passed to `fit_distance_distribution` (``xmin``, ``xmax``, ``bins``, ``n_bootstrap``, ``n_gof``,
        ``max_cutoff``, ``bounds``, ``likelihood``, ``random_state``). ``n_bootstrap`` defaults to 0 here,
        because only the criteria are needed. ``bounds`` may name parameters that some families do not have;
        each family uses the entries that apply to it.

    Returns
    -------
    pyarrow.Table
        One row per family with ``family``, ``n_parameters``, ``log_likelihood``, ``aic``, ``bic``,
        ``delta_aic``, ``akaike_weight``, ``ks_statistic``, ``gof_p_value``, ``at_bound`` (the parameters on
        the edge of their range) and ``degenerate`` (True when one of them is not a legitimate limit). The AIC and the Akaike weights
        treat the values as independent, so they overstate the evidence when many values come from the same people.

    See Also
    --------
    fit_distance_distribution : Fit one family with confidence intervals.
    likelihood_ratio_test : Test a family against the one that extends it.
    vuong_test : Test two families that are not nested.

    Examples
    --------
    >>> import numpy as np
    >>> from fastmob.measures.fitting import compare_distance_distributions
    >>> jumps = np.random.default_rng(1).lognormal(1.0, 0.8, size=5000)
    >>> table = compare_distance_distributions(jumps, ["exponential", "lognormal"])
    >>> table.column("family").to_pylist()[0]
    'lognormal'
    """
    kwargs.setdefault("n_bootstrap", 0)
    bounds = kwargs.pop("bounds", None)
    fits = []
    for family in families:
        names = {sp.name for sp in _default_specs(family, 1.0, 2.0, 20.0)}
        own = {k: v for k, v in bounds.items() if k in names} if bounds else None
        fits.append(fit_distance_distribution(values, family, bounds=own, **kwargs))
    fits.sort(key=lambda f: f.aic)
    clean = [f for f in fits if not f.degenerate]
    if degenerate_last and clean:
        fits = clean + [f for f in fits if f.degenerate]
        reference = clean
    else:
        reference = fits
    aic = np.array([f.aic for f in fits])
    best_aic = min(f.aic for f in reference)
    delta = aic - best_aic
    support = np.exp(-(np.array([f.aic for f in reference]) - best_aic) / 2.0)
    support /= support.sum()
    by_fit = {id(f): float(w) for f, w in zip(reference, support)}
    weights = [by_fit.get(id(f), math.nan) for f in fits]
    return pa.table(
        {
            "family": [f.family for f in fits],
            "n_parameters": [f.n_parameters for f in fits],
            "log_likelihood": [f.log_likelihood for f in fits],
            "aic": aic.tolist(),
            "bic": [f.bic for f in fits],
            "delta_aic": delta.tolist(),
            "akaike_weight": weights,
            "ks_statistic": [f.ks_statistic for f in fits],
            "gof_p_value": [f.gof_p_value for f in fits],
            "at_bound": [", ".join(f.at_bound) for f in fits],
            "degenerate": [bool(f.degenerate) for f in fits],
        }
    )
