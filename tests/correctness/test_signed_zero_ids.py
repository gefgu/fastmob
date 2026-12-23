"""The float user ids ``-0.0`` and ``0.0`` are one user, in every public call and on every backend.

Each call runs on the golden fixtures with the first user's id written as ``0.0`` throughout, then with some of its
rows as ``-0.0``: in one block, which the paths that read sorted rows in place see as a run of its own, or in every
other row.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.measures import individual

from tests.golden import snapshot
from tests.shared import view_columns

BACKENDS = ["pandas", "polars", "pyarrow"]


def _with_float_ids(df: pd.DataFrame, negative: str | None) -> pd.DataFrame:
    """Number the users as floats, writing some of the first one's ids as ``-0.0``."""
    if "uid" not in df.columns:
        return df
    codes = pd.factorize(df["uid"], sort=True)[0].astype(float)
    first = np.flatnonzero(codes == 0)
    if negative == "block":
        codes[first[: len(first) // 2]] = -0.0
    elif negative == "alternate":
        codes[first[::2]] = -0.0
    return df.assign(uid=codes)


class _Frames(view_columns.Frames):
    def __init__(self, backend: str, negative: str | None):
        super().__init__(pa.large_string(), pandas=backend == "pandas")
        self.backend, self.negative = backend, negative

    def _frame(self, df):
        df = _with_float_ids(df, self.negative)
        if self.backend == "polars":
            return pl.from_pandas(df)
        return pa.Table.from_pandas(df, preserve_index=False) if self.backend == "pyarrow" else df


def _normalise(value, sort_rows: bool):
    """Read ``-0.0`` as ``0.0``; off pandas, where group order is not fixed, compare rows as a set."""
    if value == "-0.0":  # a result that hands the input's values back as text
        return "0.0"
    if isinstance(value, float) and value == 0:
        return 0.0
    if isinstance(value, dict):
        out = {key: _normalise(item, sort_rows) for key, item in value.items()}
        if sort_rows and "rows" in out:
            out["rows"] = sorted(out["rows"], key=repr)
        return out
    return [_normalise(item, sort_rows) for item in value] if isinstance(value, list) else value


def _outcome(fn, context: _Frames) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = _normalise(snapshot._plain(fn(context)), context.backend != "pandas")
        except Exception as exc:  # noqa: BLE001 - what one id cannot do either is not about signed zeros
            return type(exc).__name__
        return json.dumps(result, sort_keys=True, default=repr)


@pytest.mark.parametrize("negative", ["block", "alternate"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_every_public_call_takes_signed_zeros_for_one_user(backend, negative):
    plain, signed = _Frames(backend, None), _Frames(backend, negative)

    differing = [name for name, fn in view_columns.all_calls().items() if _outcome(fn, plain) != _outcome(fn, signed)]

    assert differing == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_radius_of_gyration_of_a_user_written_with_both_zeros(backend):
    frame = pd.DataFrame(
        {
            "uid": [-0.0, -0.0, 0.0, 0.0],
            "datetime": pd.date_range("2020-01-01", periods=4, freq="h"),
            "lat": [0.0, 0.0, 1.0, 1.0],
            "lng": [0.0] * 4,
        }
    )
    data = {"pandas": frame, "polars": pl.from_pandas(frame), "pyarrow": pa.Table.from_pandas(frame)}[backend]

    result = individual.radius_of_gyration(data)

    assert len(result) == 1
