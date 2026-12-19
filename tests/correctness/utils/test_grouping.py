"""Correctness tests for factorization and per-user range builders."""

from __future__ import annotations

import math
import random

import pandas as pd
import pytest


class TestArrowFactorization:
    @staticmethod
    def _reference(values, sort):
        """Reference the documented first-seen/null-last factorization contract."""

        def key(value):
            if value is None:
                return (2, None)
            if isinstance(value, float) and math.isnan(value):
                return (1, None)
            return (0, value)

        representatives = []
        codes = []
        seen = []
        for index, value in enumerate(values):
            value_key = key(value)
            try:
                code = seen.index(value_key)
            except ValueError:
                code = len(seen)
                seen.append(value_key)
                representatives.append(index)
            codes.append(code)
        if not sort:
            return codes, representatives
        order = sorted(range(len(seen)), key=lambda code: seen[code])
        ranks = [0] * len(order)
        for rank, code in enumerate(order):
            ranks[code] = rank
        return [ranks[code] for code in codes], [representatives[code] for code in order]

    def test_preserves_first_seen_order_and_groups_nulls(self):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        codes, representatives = factorize_arrow(pa.array(["b", None, "a", "b", None]))

        assert pa.array(codes).to_pylist() == [0, 1, 2, 0, 1]
        assert pa.array(representatives).to_pylist() == [0, 1, 2]

    def test_codes_dtype_is_uint32_and_representatives_uint64(self):
        # Dense categorical codes stay narrow at the Arrow boundary; row
        # representatives remain UInt64 because they are positional indices.
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        codes, representatives = factorize_arrow(pa.array(["b", None, "a", "b", None]))

        assert pa.array(codes).type == pa.uint32()
        assert pa.array(representatives).type == pa.uint64()

    def test_sorted_values_put_null_last(self):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        codes, representatives = factorize_arrow(pa.array([2, None, 1, 2]), True)

        assert pa.array(codes).to_pylist() == [1, 2, 0, 1]
        assert pa.array(representatives).to_pylist() == [2, 0, 1]

    def test_dense_nullable_integers_preserve_first_seen_order(self):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        codes, representatives = factorize_arrow(pa.array([3, None, 2, 3, None]))

        assert pa.array(codes).to_pylist() == [0, 1, 2, 0, 1]
        assert pa.array(representatives).to_pylist() == [0, 1, 2]

    def test_dense_nullable_integers_sort_with_null_last(self):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        codes, representatives = factorize_arrow(pa.array([3, None, 2, 3, None]), True)

        assert pa.array(codes).to_pylist() == [1, 2, 0, 1, 2]
        assert pa.array(representatives).to_pylist() == [2, 0, 1]

    def test_boolean_fast_path_preserves_both_orderings(self):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        values = pa.array([True, None, False, True, None])
        codes, representatives = factorize_arrow(values)
        assert pa.array(codes).to_pylist() == [0, 1, 2, 0, 1]
        assert pa.array(representatives).to_pylist() == [0, 1, 2]

        codes, representatives = factorize_arrow(values, True)
        assert pa.array(codes).to_pylist() == [1, 2, 0, 1, 2]
        assert pa.array(representatives).to_pylist() == [2, 0, 1]

    @pytest.mark.parametrize("sort", [False, True])
    @pytest.mark.parametrize(
        "values",
        [[], [None, None], [7, None, 7], [3, 1, 3, None, 2], [0.0, -0.0, float("nan"), None, float("nan")]],
    )
    def test_matches_reference_for_empty_null_and_float_edge_cases(self, values, sort):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        array = (
            pa.array(values, type=pa.float64())
            if not values or all(value is None for value in values)
            else pa.array(values)
        )
        codes, representatives = factorize_arrow(array, sort)
        expected_codes, expected_representatives = self._reference(values, sort)
        assert pa.array(codes).to_pylist() == expected_codes
        assert pa.array(representatives).to_pylist() == expected_representatives

    @pytest.mark.parametrize("sort", [False, True])
    def test_matches_reference_for_seeded_nullable_integers(self, sort):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        rng = random.Random(20260802)
        values = [None if rng.randrange(11) == 0 else rng.randrange(-7, 8) for _ in range(512)]
        codes, representatives = factorize_arrow(pa.array(values), sort)
        expected_codes, expected_representatives = self._reference(values, sort)
        assert pa.array(codes).to_pylist() == expected_codes
        assert pa.array(representatives).to_pylist() == expected_representatives

    @pytest.mark.parametrize("sort", [False, True])
    def test_utf8_dictionary_fast_path_matches_decoded_values(self, sort):
        import pyarrow as pa
        from fastmob._core import factorize_arrow

        dictionary = pa.DictionaryArray.from_arrays(
            pa.array([1, None, 0, 1, 2, 0], type=pa.int8()),
            pa.array(["b", "a", "a"]),
        )
        codes, representatives = factorize_arrow(dictionary, sort)
        expected_codes, expected_representatives = self._reference(dictionary.to_pylist(), sort)
        assert pa.array(codes).to_pylist() == expected_codes
        assert pa.array(representatives).to_pylist() == expected_representatives

    def test_rejects_numpy_input(self):
        import numpy as np
        from fastmob._core import factorize_arrow

        with pytest.raises(ValueError, match="expected Arrow array"):
            factorize_arrow(np.array([1, 2, 1]))


class TestMotifPurposeEncoding:
    def test_encodes_nullable_arrow_chunks_in_first_seen_order(self):
        import pyarrow as pa
        from fastmob._core import encode_motif_purposes

        codes, home_code, unmatched_code = encode_motif_purposes(
            pa.chunked_array([["WORK", None, "HOME"], ["WORK", None]])
        )

        assert pa.array(codes).type == pa.uint16()
        assert pa.array(codes).to_pylist() == [0, 1, 2, 0, 1]
        assert home_code == 2
        assert unmatched_code == 3

    def test_accepts_polars_string_view_stream(self):
        import pyarrow as pa
        from fastmob._core import encode_motif_purposes

        pl = pytest.importorskip("polars", reason="Polars not installed")
        codes, home_code, unmatched_code = encode_motif_purposes(pl.Series(["HOME", "WORK", "HOME"]))

        assert pa.array(codes).to_pylist() == [0, 1, 0]
        assert home_code == 0
        assert unmatched_code == 2


# ---------------------------------------------------------------------------
# _detect_trajectory_columns
# ---------------------------------------------------------------------------


class TestBuildTimeOrderedUserRanges:
    def test_pandas_string_uids_use_arrow_rust_path(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_indexed_user_ranges
        from fastmob.utils._time import _extract_timestamp_arrow

        df = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(
                    [
                        "2020-01-01 01:00:00",
                        "2020-01-01 02:00:00",
                        "2020-01-01 00:00:00",
                        "2020-01-01 00:30:00",
                    ]
                ),
                "lat": [0.0, 0.0, 0.0, 0.0],
                "lng": [0.0, 0.0, 0.0, 0.0],
            }
        )
        nw_df = nw.from_native(df, eager_only=True)
        timestamps = _extract_timestamp_arrow(nw_df, "datetime")

        uid_values, indices, ends = _build_indexed_user_ranges(
            len(nw_df),
            nw_df.get_column("uid").to_arrow(),
            timestamps,
        )

        assert uid_values.to_pylist() == ["b", "a"]
        assert indices.to_pylist() == [2, 0, 3, 1]
        assert ends.to_pylist() == [2, 4]

    def test_polars_string_uids_use_first_seen_arrow_rust_path(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_indexed_user_ranges
        from fastmob.utils._time import _extract_timestamp_arrow

        pl = pytest.importorskip("polars", reason="Polars not installed")
        df = pl.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": [
                    "2020-01-01 01:00:00",
                    "2020-01-01 02:00:00",
                    "2020-01-01 00:00:00",
                    "2020-01-01 00:30:00",
                ],
                "lat": [0.0, 0.0, 0.0, 0.0],
                "lng": [0.0, 0.0, 0.0, 0.0],
            }
        ).with_columns(pl.col("datetime").str.to_datetime())
        nw_df = nw.from_native(df, eager_only=True)
        timestamps = _extract_timestamp_arrow(nw_df, "datetime")

        uid_values, indices, ends = _build_indexed_user_ranges(
            len(nw_df),
            nw_df.get_column("uid").to_arrow(),
            timestamps,
        )

        assert uid_values.to_pylist() == ["b", "a"]
        assert indices.to_pylist() == [2, 0, 3, 1]
        assert ends.to_pylist() == [2, 4]

    def test_equal_timestamps_keep_original_row_order(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_indexed_user_ranges
        from fastmob.utils._time import _extract_timestamp_arrow

        df = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(["2020-01-01 00:00:00"] * 4),
            }
        )
        nw_df = nw.from_native(df, eager_only=True)
        timestamps = _extract_timestamp_arrow(nw_df, "datetime")

        uid_values, indices, ends = _build_indexed_user_ranges(
            len(nw_df),
            nw_df.get_column("uid").to_arrow(),
            timestamps,
        )

        assert uid_values.to_pylist() == ["b", "a"]
        assert indices.to_pylist() == [0, 2, 1, 3]
        assert ends.to_pylist() == [2, 4]


class TestBuildIndexedUserRangesFast:
    def test_pandas_string_uids_use_first_seen_numpy_rust_path(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_indexed_user_ranges

        df = nw.from_native(
            pd.DataFrame({"uid": ["b", "a", "b", "c", "a", "c"]}),
            eager_only=True,
        )

        uid_values, indices, ends = _build_indexed_user_ranges(len(df), df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == ["b", "a", "c"]
        assert indices.to_pylist() == [0, 2, 1, 4, 3, 5]
        assert ends.to_pylist() == [2, 4, 6]

    def test_polars_string_uids_use_first_seen_arrow_rust_path(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_indexed_user_ranges

        pl = pytest.importorskip("polars", reason="Polars not installed")
        df = nw.from_native(
            pl.DataFrame({"uid": ["b", "a", "b", "c", "a", "c"]}),
            eager_only=True,
        )

        uid_values, indices, ends = _build_indexed_user_ranges(len(df), df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == ["b", "a", "c"]
        assert indices.to_pylist() == [0, 2, 1, 4, 3, 5]
        assert ends.to_pylist() == [2, 4, 6]


# ---------------------------------------------------------------------------
# _build_presorted_user_ends
# ---------------------------------------------------------------------------


class TestBuildPresortedUserEnds:
    def test_builds_ends_from_pandas_contiguous_uid_groups(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_presorted_user_ends

        df = nw.from_native(pd.DataFrame({"uid": ["a", "a", "b", "b", "b", "c"]}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(df, df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == ["a", "b", "c"]
        assert ends.to_pylist() == [2, 5, 6]

    def test_builds_ends_from_pandas_uint64_uid_groups(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_presorted_user_ends

        df = nw.from_native(
            pd.DataFrame({"uid": pd.Series([1, 1, 3, 3, 9], dtype="uint64")}),
            eager_only=True,
        )

        uid_values, ends = _build_presorted_user_ends(df, df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == [1, 3, 9]
        assert ends.to_pylist() == [2, 4, 5]

    @pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"])
    def test_simd_scan_handles_slices_and_vector_boundaries(self, dtype):
        import pyarrow as pa
        from fastmob._core import compute_presorted_user_ends

        arrow_type = pa.type_for_alias(dtype)
        first = 0 if pa.types.is_unsigned_integer(arrow_type) else -1
        last = (1 << arrow_type.bit_width) - 1 if pa.types.is_unsigned_integer(arrow_type) else 2
        values = pa.array([last] + [first] * 65 + [1] * 64 + [last], type=arrow_type)
        sliced = values.slice(1)
        assert pa.array(compute_presorted_user_ends(sliced)).to_pylist() == [65, 129, 130]
        assert pa.array(compute_presorted_user_ends(sliced.slice(0, 0))).to_pylist() == []
        assert pa.array(compute_presorted_user_ends(sliced.slice(0, 1))).to_pylist() == [1]
        assert pa.array(compute_presorted_user_ends(pa.array([None, 1], type=arrow_type))).to_pylist() == [1, 2]

    def test_simd_scan_handles_changes_at_parallel_chunk_boundaries(self):
        import pyarrow as pa
        from fastmob._core import compute_presorted_user_ends

        chunk = 1 << 16
        values = pa.array([1] * (chunk - 1) + [2, 3] + [4] * (3 * chunk - 1) + [5])
        assert pa.array(compute_presorted_user_ends(values)).to_pylist() == [
            chunk - 1, chunk, chunk + 1, 4 * chunk, 4 * chunk + 1,
        ]

    @pytest.mark.parametrize(
        ("uids", "grouped"),
        [
            ([1, 1, 2, 2, 3], True),
            ([1, 1, 2, 2, 1], False),
            ([1] * 256 + [2, 2], True),
            ([1] * 257 + [2, 2], True),
            ([1] * 255 + [2, 1], False),
            (["a", "a", "b", "a"], False),
        ],
    )
    def test_checks_grouping_for_integer_and_string_uids(self, uids, grouped):
        import pyarrow as pa
        from fastmob.utils._grouping import _build_presorted_user_ends_with_timestamps

        checked = _build_presorted_user_ends_with_timestamps(pa.array(uids), None)
        assert (checked is not None) == grouped

    @pytest.mark.parametrize("dtype", ["int8", "uint16", "int64", "float64"])
    def test_checks_timestamp_order_only_within_runs(self, dtype):
        import pyarrow as pa
        from fastmob.utils._grouping import _build_presorted_user_ends_with_timestamps

        uids = pa.chunked_array([[9] * 63, [9, 9] + [2] * 32], type=pa.type_for_alias(dtype))
        valid = list(range(65)) + list(range(32))
        times = pa.chunked_array([valid[:40], valid[40:]], type=pa.timestamp("ns"))
        labels, ends = _build_presorted_user_ends_with_timestamps(uids, times)
        assert labels.to_pylist() == [9, 2]
        assert ends.to_pylist() == [65, 97]
        for row in (9, 96):
            invalid = valid.copy()
            invalid[row] = -1
            assert _build_presorted_user_ends_with_timestamps(
                uids, pa.array(invalid, type=pa.timestamp("ns"))
            ) is None

    def test_checks_logical_dictionary_and_float_uid_equality(self):
        import pyarrow as pa
        from fastmob.utils._grouping import _build_presorted_user_ends_with_timestamps

        dictionary = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2]), pa.array(["a", "a", "b"]))
        _, ends = _build_presorted_user_ends_with_timestamps(dictionary, None)
        assert ends.to_pylist() == [2, 3]
        values = pa.array([-0.0, 0.0, float("nan"), float("nan"), None, None])
        _, ends = _build_presorted_user_ends_with_timestamps(values, None)
        assert ends.to_pylist() == [2, 4, 6]
        assert _build_presorted_user_ends_with_timestamps(pa.array([-0.0, 1.0, 0.0]), None) is None

    @pytest.mark.parametrize("dtype,first,last", [("int16", 1, 2), ("float64", float("nan"), 0.0),
                                                ("bool", True, False), ("string_view", "x", "long" * 6)])
    def test_scan_preserves_sliced_null_runs(self, dtype, first, last):
        import pyarrow as pa
        from fastmob._core import compute_presorted_user_ends

        values = pa.array(
            [last] + [first] * 64 + [None] * 65 + [last] * 70,
            type=pa.type_for_alias(dtype),
        ).slice(1)
        ends = compute_presorted_user_ends(values)
        assert pa.array(ends).to_pylist() == [64, 129, 199]

    def test_builds_empty_ends_for_empty_uid_dataframe(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_presorted_user_ends

        df = nw.from_native(pd.DataFrame({"uid": []}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(df, df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == []
        assert ends.to_pylist() == []

    def test_builds_single_end_without_uid_column(self):
        import narwhals as nw
        from fastmob.utils._grouping import _build_presorted_user_ends

        df = nw.from_native(pd.DataFrame({"lat": [1.0, 2.0, 3.0]}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(df, None)

        assert uid_values is None
        assert ends.to_pylist() == [3]

    def test_builds_ends_from_polars_contiguous_uid_groups(self):
        pl = pytest.importorskip("polars", reason="Polars not installed")
        import narwhals as nw
        from fastmob.utils._grouping import _build_presorted_user_ends

        df = nw.from_native(pl.DataFrame({"uid": ["a", "a", "b", "b", "c"]}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(df, df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == ["a", "b", "c"]
        assert ends.to_pylist() == [2, 4, 5]

    def test_builds_ends_from_polars_uint64_uid_groups(self):
        pl = pytest.importorskip("polars", reason="Polars not installed")
        import narwhals as nw
        from fastmob.utils._grouping import _build_presorted_user_ends

        df = nw.from_native(
            pl.DataFrame({"uid": [1, 1, 3, 3, 9]}, schema={"uid": pl.UInt64}),
            eager_only=True,
        )

        uid_values, ends = _build_presorted_user_ends(df, df.get_column("uid").to_arrow())

        assert uid_values.to_pylist() == [1, 3, 9]
        assert ends.to_pylist() == [2, 4, 5]
