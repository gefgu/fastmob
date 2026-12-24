"""Opt-in stage timing, for use while profiling a change.

`StageTimer` is a development tool: add it to a function to find where the time goes, then take it out again.
No module under ``fastmob/`` may import it in committed code (ruff rule ``TID251``, configured in
``pyproject.toml``).
"""

from __future__ import annotations

import os
import sys
import time


class StageTimer:
    """Time the consecutive stages of a function and print them when an environment variable is set.

    1. Starts the clock when created.
    2. `checkpoint` records the time since the previous checkpoint (or since creation) under a stage name.
    3. `emit` prints one line to stderr with every stage and the total.

    Nothing is recorded or printed unless ``environment_variable`` is set (to any value, the empty string included)
    when the timer is created.

    Parameters
    ----------
    environment_variable : str
        Name of the variable that switches the timer on, for example ``"FASTMOB_PROFILE_WAITING_TIMES"``.
    label : str
        Prefix of the printed line.

    Examples
    --------
    Temporary instrumentation inside the function being profiled::

        from fastmob.utils._profiling import StageTimer

        timer = StageTimer("FASTMOB_PROFILE", "[waiting_times]")
        uid_values, indices, ends = _build_user_ranges_auto(n_rows, uids, timestamps)
        timer.checkpoint("user_ranges")
        flat_values = waiting_times_indexed(timestamps, indices, ends)
        timer.checkpoint("kernel")
        timer.emit()

    Running with ``FASTMOB_PROFILE=1`` then prints a line such as
    ``[waiting_times]: user_ranges=0.012000s kernel=0.003000s total=0.015000s``.

    >>> timer = StageTimer("FASTMOB_PROFILE_UNSET_VARIABLE", "[demo]")
    >>> timer.checkpoint("work")
    >>> timer.emit()  # silent: the variable is not set
    """

    def __init__(self, environment_variable: str, label: str) -> None:
        self._enabled = os.environ.get(environment_variable) is not None
        self._label = label
        self._started = time.perf_counter()
        self._stage_started = self._started
        self._timings: dict[str, float] = {}

    def checkpoint(self, name: str) -> None:
        """Record elapsed time since the preceding checkpoint when enabled."""
        if not self._enabled:
            return
        now = time.perf_counter()
        self._timings[name] = now - self._stage_started
        self._stage_started = now

    def emit(self) -> None:
        """Write the collected timings to stderr when profiling is enabled."""
        if not self._enabled:
            return
        detail = " ".join(f"{name}={value:.6f}s" for name, value in self._timings.items())
        print(
            f"{self._label}: {detail} total={time.perf_counter() - self._started:.6f}s",
            file=sys.stderr,
            flush=True,
        )
