"""Maximum-likelihood fits of positive distance-like values, with uncertainty and model comparison.

The values (jump lengths, trip lengths, radii of gyration, ...) are grouped into geometric bins between
``xmin`` and ``xmax``. Each family is fitted by maximising the grouped-data (multinomial) log-likelihood

.. math:: \\ell(\\theta) = \\sum_j n_j \\log P_j(\\theta), \\qquad P_j(\\theta) = \\frac{\\int_{\\text{bin } j} f(x;\\theta)\\,dx}{\\int_{x_{min}}^{x_{max}} f(x;\\theta)\\,dx},

so every family is normalised on the same range and their likelihoods, AIC and BIC are comparable. Uncertainty
comes from a bootstrap of the bin counts, and the goodness of fit from a parametric bootstrap of the
Kolmogorov-Smirnov distance. Only NumPy is needed.

The package is split by role:

- ``_families``: the distribution families, their parameters and search ranges.
- ``_transforms``: parameters to and from the optimiser's unconstrained space.
- ``_likelihood``: the bins, the likelihood and the Kolmogorov-Smirnov distance.
- ``_optimise``: the Nelder-Mead search.
- ``_fit``: `fit_distance_distribution` (binning, fit, bootstrap).
- ``_results`` and ``_profile``: the result dataclasses and profile-likelihood intervals.
- ``_compare``: `compare_distance_distributions`.
- ``significance``: the likelihood-ratio and Vuong tests between two fits.
- ``xmin_selection``: `select_xmin`.
"""

from inspect import isfunction

from ._compare import compare_distance_distributions
from ._families import FAMILIES
from ._fit import fit_distance_distribution
from ._profile import ProfileInterval
from ._results import DistributionFit

# Public names, methods included, are documented and recorded under the package, not under the private module that
# defines them (``scripts/update_reference_tables.py`` matches examples to reference entries by these names).
for _public in (DistributionFit, ProfileInterval, compare_distance_distributions, fit_distance_distribution):
    _members = [_public, *vars(_public).values()] if isinstance(_public, type) else [_public]
    for _member in _members:
        _member = getattr(_member, "fget", _member)
        if isinstance(_member, type) or isfunction(_member):
            _member.__module__ = __name__
del _public, _members, _member

__all__ = [
    "FAMILIES",
    "DistributionFit",
    "ProfileInterval",
    "compare_distance_distributions",
    "fit_distance_distribution",
]
