"""Correctness tests for the Arrow coercion helpers."""

from __future__ import annotations

import pandas as pd
import pytest


class TestArrowCoercion:
    def test_converts_pandas_backed_narwhals_series(self):
        import narwhals as nw
        import pyarrow as pa
        from fastmob.utils._arrow import _as_arrow

        values = _as_arrow(nw.from_native(pd.DataFrame({"x": [1, 2]}), eager_only=True).get_column("x"))
        assert isinstance(values, pa.Array)
        assert values.to_pylist() == [1, 2]

    def test_preserves_chunked_arrow_input(self):
        import pyarrow as pa
        from fastmob.utils._arrow import _as_arrow

        values = pa.chunked_array([["a"], ["b"]])
        assert _as_arrow(values) is values

    def test_materializes_selected_columns_as_flat_arrow_arrays(self):
        import narwhals as nw
        import pyarrow as pa
        from fastmob.utils._arrow import _to_arrow_columns

        df = nw.from_native(pd.DataFrame({"lat": [1.0, 2.0], "lng": [3.0, 4.0]}), eager_only=True)
        values = _to_arrow_columns(df, ("lat", "lng", "lat", None))

        assert set(values) == {"lat", "lng"}
        assert all(isinstance(value, pa.Array) for value in values.values())
        assert values["lat"].to_pylist() == [1.0, 2.0]


class TestFloatArrow:
    """`_float_arrow` shares NumPy float buffers; NaN must stay a value, never become a null."""

    def test_numpy_backed_pandas_shares_the_buffer_and_keeps_nan_as_a_value(self):
        import narwhals as nw
        import numpy as np
        from fastmob.utils._arrow import _float_arrow

        values = np.array([1.0, np.nan, 3.0, np.inf])
        native = pd.DataFrame({"x": values})
        series = nw.from_native(native, eager_only=True).get_column("x")

        out = _float_arrow(series)

        assert out.null_count == 0
        assert out.buffers()[1].address == native["x"].to_numpy().ctypes.data
        assert np.array_equal(out.to_numpy(), values, equal_nan=True)

    def test_regular_conversion_turns_nan_into_null_so_the_helper_differs_on_purpose(self):
        import narwhals as nw
        import numpy as np
        from fastmob.utils._arrow import _float_arrow

        series = nw.from_native(pd.DataFrame({"x": [1.0, np.nan]}), eager_only=True).get_column("x")

        assert series.to_arrow().null_count == 1
        assert _float_arrow(series).null_count == 0

    @pytest.mark.parametrize("backend", ["polars", "arrow_pandas", "float32"])
    def test_other_inputs_keep_the_regular_conversion(self, backend):
        import narwhals as nw
        import numpy as np
        import pyarrow as pa
        from fastmob.utils._arrow import _float_arrow

        if backend == "polars":
            pl = pytest.importorskip("polars", reason="Polars not installed")
            native = pl.DataFrame({"x": [1.0, None, 3.0]})
        elif backend == "arrow_pandas":
            native = pd.DataFrame({"x": pd.array([1.0, None, 3.0], dtype=pd.ArrowDtype(pa.float64()))})
        else:
            native = pd.DataFrame({"x": np.array([1.0, np.nan, 3.0], dtype=np.float32)})
        series = nw.from_native(native, eager_only=True).get_column("x")

        assert _float_arrow(series).to_pylist() == series.to_arrow().to_pylist()
