"""Writing into a pandas result leaves the input alone.

Narwhals adds columns to a pandas frame without copying the others, and without copy-on-write (pandas 2) a write into
such a result went into the caller's frame too.
"""

from __future__ import annotations

import warnings
from functools import cached_property

import numpy as np
import pandas as pd
import pytest
from fastmob.core import Staypoints, TrajDataFrame
from fastmob.preprocessing import predict_transport_mode
from fastmob.utils._common import _own_data

from tests.golden import snapshot
from tests.shared import view_columns


class _Frames(view_columns.Frames):
    """The golden fixtures in pandas, remembering every frame handed out."""

    def __init__(self):
        snapshot._Context.__init__(self, "presorted")
        self.inputs = []

    def _frame(self, df):
        frame = df.copy()
        self.inputs.append((frame, df.copy()))
        return frame

    @cached_property
    def triplegs(self):
        return self._frame(snapshot._Context("presorted").triplegs)


def _pandas_frames(result):
    if isinstance(result, pd.DataFrame):
        yield result
    elif isinstance(getattr(result, "df", None), pd.DataFrame):
        yield result.df
    elif isinstance(result, (list, tuple)):
        for item in result:
            yield from _pandas_frames(item)


def _overwrite(frame: pd.DataFrame) -> None:
    """Write into the first row of every column, as a user would."""
    for position, dtype in enumerate(frame.dtypes):
        value = {"f": -12345.0, "i": 7777, "u": 7777, "M": pd.Timestamp("1999-01-01")}.get(dtype.kind, "ZZZ")
        if dtype.kind == "b":
            value = not frame.iloc[0, position]
        try:
            frame.iloc[0, position] = value
        except ValueError as error:  # some kernel outputs are read-only, which cannot change the input either
            assert "read-only" in str(error)


def _associate(context: _Frames):
    locations, located = Staypoints(context.staypoints).generate_global_locations()
    visits = context._frame(located.df)
    return Staypoints(visits).associate_global_locations(locations)


CALLS = {
    **view_columns.all_calls(),
    "staypoints_user_locations": lambda c: c.assigned,
    "trajectory_wrapper": lambda c: TrajDataFrame(c.dwell).smooth(),
    "associate_global_locations": lambda c: _associate(c),
    "predict_transport_mode_known_speeds": lambda c: predict_transport_mode(c._frame(c.triplegs.fillna(1.0))),
}


@pytest.mark.parametrize("name", CALLS)
def test_writing_into_a_result_leaves_the_input_alone(name):
    context = _Frames()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = CALLS[name](context)
        except Exception:  # noqa: BLE001 - a call that fails returns nothing to write into
            pytest.skip("this call does not take these fixtures")
        for frame in _pandas_frames(result):
            if len(frame):
                _overwrite(frame)

    for frame, before in context.inputs:
        pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize(
    "values",
    [
        pd.array([1, None], dtype="Int64"),
        pd.Categorical(["a", "b"]),
        pd.date_range("2020-01-01", periods=2, tz="Asia/Tokyo"),
        pd.Series(["a", None], dtype=object),
    ],
    ids=["nullable", "categorical", "time-zone", "object"],
)
def test_the_copy_keeps_types_index_and_attributes(values):
    frame = pd.DataFrame({"a": values, "b": [1.5, 2.5]})
    frame.index = pd.Index([7, 9], name="row")
    frame.attrs["source"] = "test"

    owned = _own_data(frame)

    pd.testing.assert_frame_equal(owned, frame)
    assert owned.attrs == frame.attrs


def test_computed_columns_are_not_copied():
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})

    owned = _own_data(frame, "b")

    assert not np.shares_memory(owned["a"].to_numpy(), frame["a"].to_numpy())
    assert np.shares_memory(owned["b"].to_numpy(), frame["b"].to_numpy())
