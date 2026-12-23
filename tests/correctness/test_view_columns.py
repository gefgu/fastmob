"""Arrow view columns (``string_view``, ``binary_view``) work like ``large_string`` and ``large_binary`` ones.

PyArrow (24.0 at least) segfaults when it exports a view array whose values all fit inline, which is what
``cast(pa.string_view())`` builds, and fastmob hands its columns to Rust through that export. Every case here runs in
a child process, so that a segfault fails the test and leaves pytest running.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pyarrow as pa
import pytest

pytestmark = pytest.mark.skipif(not hasattr(pa, "string_view"), reason="this PyArrow has no view types")

ROOT = Path(__file__).resolve().parents[2]


def _child(*arguments: str) -> str:
    """Run Python with ``arguments`` from the repository root and return what it printed."""
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, f"exit code {done.returncode}\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return done.stdout


@pytest.mark.parametrize("variant", ["string_view", "binary_view", "dictionary", "pandas"])
def test_every_public_call_reads_view_columns_like_offset_columns(variant):
    *_, differing = _child("-m", "tests.shared.view_columns", variant).splitlines()

    assert json.loads(differing) == []


@pytest.mark.parametrize(
    "values",
    [
        'pa.array(["a", "b"]).cast(pa.string_view())',
        'pa.chunked_array([["a"], ["b"]], type=pa.string()).cast(pa.string_view())',
        'pd.Series(pd.arrays.ArrowExtensionArray(pa.array(["a", "b"]).cast(pa.string_view())))',
        'pa.ListArray.from_arrays([0, 1, 2], pa.array(["a", "b"]).cast(pa.string_view()))',
        'pa.StructArray.from_arrays([pa.array(["a", "b"]).cast(pa.string_view())], ["name"])',
        'pa.DictionaryArray.from_arrays(pa.array([0, 1], pa.int32()), pa.array(["a", "b"]).cast(pa.string_view()))',
    ],
    ids=["array", "chunked", "pandas", "list", "struct", "dictionary"],
)
def test_the_arrow_conversion_returns_no_view_array(values):
    """`_as_arrow` also takes bare arrays and series, which do not pass through a dataframe."""
    script = textwrap.dedent(f"""
        import pandas as pd
        import pyarrow as pa
        from fastmob.utils._common import _as_arrow

        array = _as_arrow({values})
        assert "view" not in str(array.type), array.type
        array = array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array
        array.__arrow_c_array__()
        print(len(array))
    """)

    assert _child("-c", script).strip() == "2"


def test_the_predictability_of_view_ids():
    script = textwrap.dedent("""
        import datetime as dt
        import pyarrow as pa
        from fastmob.measures import individual

        table = pa.table({
            "uid": pa.array(["a", "a", "b", "b"]).cast(pa.string_view()),
            "datetime": [dt.datetime(2020, 1, 1, hour) for hour in range(4)],
            "location_id": [1, 2, 1, 2],
        })
        result = individual.trajectory_predictability(
            table, user_id_col="uid", location_id_col="location_id", timestamp_col="datetime"
        )
        print(result.column("uid").to_pylist())
    """)

    assert _child("-c", script).strip() == "['a', 'b']"
