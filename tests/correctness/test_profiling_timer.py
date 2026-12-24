"""`StageTimer`, the development tool for timing the stages of a function."""

from __future__ import annotations

import pytest
from fastmob.utils import _profiling


@pytest.fixture()
def clock(monkeypatch):
    """A clock that only moves when told to."""
    now = [100.0]
    monkeypatch.setattr(_profiling.time, "perf_counter", lambda: now[0])
    return now


def test_stages_and_total_are_printed_to_stderr(monkeypatch, capsys, clock) -> None:
    monkeypatch.setenv("FASTMOB_TEST_PROFILE", "")
    timer = _profiling.StageTimer("FASTMOB_TEST_PROFILE", "[demo]")

    clock[0] = 101.5
    timer.checkpoint("read")
    clock[0] = 102.0
    timer.checkpoint("kernel")
    clock[0] = 103.0
    timer.emit()

    captured = capsys.readouterr()
    assert captured.err == "[demo]: read=1.500000s kernel=0.500000s total=3.000000s\n"
    assert captured.out == ""


def test_nothing_is_recorded_when_the_variable_is_unset(monkeypatch, capsys, clock) -> None:
    monkeypatch.delenv("FASTMOB_TEST_PROFILE", raising=False)
    timer = _profiling.StageTimer("FASTMOB_TEST_PROFILE", "[demo]")

    timer.checkpoint("read")
    timer.emit()

    assert capsys.readouterr().err == ""
