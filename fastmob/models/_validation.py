"""Input validation shared by the generation models."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fastmob.core import Locations

if TYPE_CHECKING:
    from fastmob.core.locations_dataframe import ModelLocations


def require_positive_finite(name: str, value: object) -> float:
    """Return ``value`` as a float, raising ``ValueError`` unless it is finite and > 0.

    The waiting-time sampler in the Rust kernels rejects draws until one is accepted, so a
    zero minimum wait or an infinite time scale would make it loop forever.
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Argument '{name}' must be a finite number > 0, got {value!r}.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Argument '{name}' must be a finite number > 0, got {value!r}.")
    return number


def require_model_locations(locations: Locations) -> ModelLocations:
    """Return the Arrow-ready view of a global `Locations` catalogue, raising ``TypeError`` for any other input."""
    if not isinstance(locations, Locations):
        raise TypeError(
            "Spatial generation models require Locations(scope='global'); use Locations.from_tessellation(...) "
            "for legacy inputs"
        )
    return locations.model_input()
