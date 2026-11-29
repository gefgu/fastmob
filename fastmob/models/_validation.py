"""Parameter validation shared by the trajectory generation models."""

from __future__ import annotations

import math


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
