"""Correctness tests for shared fastmob utility helpers."""

from __future__ import annotations

import math
import random

import pandas as pd
import pytest


class TestArrowCoercion:
    def test_converts_pandas_backed_narwhals_series(self):
        import narwhals as nw
        import pyarrow as pa
        from fastmob.utils._common import _as_arrow

        values = _as_arrow(nw.from_native(pd.DataFrame({"x": [1, 2]}), eager_only=True).get_column("x"))
        assert isinstance(values, pa.Array)
        assert values.to_pylist() == [1, 2]

    def test_preserves_chunked_arrow_input(self):
        import pyarrow as pa
        from fastmob.utils._common import _as_arrow

        values = pa.chunked_array([["a"], ["b"]])
        assert _as_arrow(values) is values

    def test_materializes_selected_columns_as_flat_arrow_arrays(self):
        import narwhals as nw
        import pyarrow as pa
        from fastmob.utils._common import _to_arrow_columns

        df = nw.from_native(pd.DataFrame({"lat": [1.0, 2.0], "lng": [3.0, 4.0]}), eager_only=True)
        values = _to_arrow_columns(df, ("lat", "lng", "lat", None))

        assert set(values) == {"lat", "lng"}
        assert all(isinstance(value, pa.Array) for value in values.values())
        assert values["lat"].to_pylist() == [1.0, 2.0]


class TestArrowTimestampOrdering:
    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    def test_time_ordering_accepts_native_arrow_timestamp_units(self, unit):
        import pyarrow as pa
        from fastmob._core import time_ordered_user_indices

        timestamps = pa.array([2, 1, 1], type=pa.timestamp(unit))
        indices, ends = time_ordered_user_indices(None, timestamps)

        assert indices.to_pylist() == [1, 2, 0]
        assert ends.to_pylist() == [3]


class TestArrowTimestampNullOrdering:
    def test_time_ordering_places_null_timestamps_before_values(self):
        import pyarrow as pa
        from fastmob._core import time_ordered_user_indices

        timestamps = pa.array([2, None, 1], type=pa.timestamp("us"))
        indices, ends = time_ordered_user_indices(None, timestamps)

        assert indices.to_pylist() == [1, 2, 0]
        assert ends.to_pylist() == [3]


class TestTimestampExtraction:
    @pytest.mark.parametrize(
        "values",
        [
            ["2020-01-01 00:00:00", "2020-01-01 00:01:00"],
            [pd.Timestamp("2020-01-01"), "2020-01-01 00:01:00"],
        ],
    )
    def test_timestamp_arrow_parses_non_datetime_pandas_columns(self, values):
        import narwhals as nw
        from fastmob.utils._common import _timestamp_arrow

        df = nw.from_native(pd.DataFrame({"datetime": values}), eager_only=True)
        timestamps = _timestamp_arrow(df, "datetime", as_ms=True).to_pylist()
        arrow_timestamps = _timestamp_arrow(df, "datetime")

        assert timestamps == [1577836800000, 1577836860000]
        assert str(arrow_timestamps.type).startswith("timestamp[")

    def test_timestamp_arrow_parses_polars_strings(self):
        import narwhals as nw
        from fastmob.utils._common import _timestamp_arrow

        pl = pytest.importorskip("polars", reason="Polars not installed")
        df = nw.from_native(pl.DataFrame({"datetime": ["2020-01-01 00:00:00"]}), eager_only=True)

        assert _timestamp_arrow(df, "datetime", as_ms=True).to_pylist() == [1577836800000]


# ---------------------------------------------------------------------------
# _pick_existing_column
# ---------------------------------------------------------------------------


class TestPickExistingColumn:
    def test_returns_first_match(self):
        from fastmob.utils._common import _pick_existing_column

        assert _pick_existing_column(["lat", "latitude"], ["lat", "latitude"]) == "lat"

    def test_skips_absent_candidates(self):
        from fastmob.utils._common import _pick_existing_column

        assert _pick_existing_column(["latitude"], ["lat", "latitude"]) == "latitude"

    def test_returns_none_when_no_match(self):
        from fastmob.utils._common import _pick_existing_column

        assert _pick_existing_column(["x", "y"], ["lat", "latitude"]) is None

    def test_empty_columns(self):
        from fastmob.utils._common import _pick_existing_column

        assert _pick_existing_column([], ["lat"]) is None

    def test_empty_candidates(self):
        from fastmob.utils._common import _pick_existing_column

        assert _pick_existing_column(["lat"], []) is None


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
    def test_accepts_a_single_array(self):
        """PyArrow before 16 has no stream interface on a ChunkedArray, so one array is passed instead."""
        import pyarrow as pa
        from fastmob._core import encode_motif_purposes

        codes, home_code, _ = encode_motif_purposes(pa.array(["WORK", "HOME"]))

        assert pa.array(codes).to_pylist()[1] == home_code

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


class TestDetectTrajectoryColumns:
    def _make_nw_df(self, columns: list[str]):
        import narwhals as nw

        data = {col: [] for col in columns}
        return nw.from_native(pd.DataFrame(data), eager_only=True)

    def test_detects_standard_columns(self):
        from fastmob.utils._common import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat", "lng", "uid"])
        dt, lat, lng, uid = _detect_trajectory_columns(nw_df)
        assert dt == "datetime"
        assert lat == "lat"
        assert lng == "lng"
        assert uid == "uid"

    def test_uid_is_none_when_absent(self):
        from fastmob.utils._common import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat", "lng"])
        _dt, _lat, _lng, uid = _detect_trajectory_columns(nw_df)
        assert uid is None

    def test_explicit_override_used(self):
        from fastmob.utils._common import _detect_trajectory_columns

        nw_df = self._make_nw_df(["ts", "y", "x", "person"])
        dt, lat, lng, uid = _detect_trajectory_columns(
            nw_df,
            datetime_col="ts",
            lat_col="y",
            lng_col="x",
            uid_col="person",
        )
        assert dt == "ts"
        assert lat == "y"
        assert lng == "x"
        assert uid == "person"

    def test_raises_on_missing_required_column(self):
        from fastmob.utils._common import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat"])  # missing lng
        with pytest.raises(ValueError, match="longitude"):
            _detect_trajectory_columns(nw_df)

    def test_error_message_lists_candidates(self):
        from fastmob.utils._common import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat"])
        with pytest.raises(ValueError, match="lng"):
            _detect_trajectory_columns(nw_df)

    def test_detects_alternative_column_names(self):
        from fastmob.utils._common import _detect_trajectory_columns

        nw_df = self._make_nw_df(["check-in_time", "latitude", "longitude", "user"])
        dt, lat, lng, uid = _detect_trajectory_columns(nw_df)
        assert dt == "check-in_time"
        assert lat == "latitude"
        assert lng == "longitude"
        assert uid == "user"


# ---------------------------------------------------------------------------
# _prepare_trajectory
# ---------------------------------------------------------------------------


class TestPrepareTrajectory:
    def _make_df(self):
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2020-01-01", periods=4, freq="h"),
                "lat": [0.0, None, 2.0, 3.0],
                "lng": [10.0, 11.0, None, 13.0],
                "uid": ["u1", "u1", "u1", "u1"],
            }
        )

    def _prepare(self, df_in, **kwargs):
        import narwhals as nw
        from fastmob.utils._common import _detect_trajectory_columns, _prepare_trajectory

        nw_df = nw.from_native(df_in, eager_only=True)
        datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(nw_df)
        df, *_ = _prepare_trajectory(
            nw_df,
            datetime_col=datetime_col,
            lat_col=lat_col,
            lng_col=lng_col,
            uid_col=uid_col,
            **kwargs,
        )
        return df, datetime_col, lat_col, lng_col, uid_col

    def test_returns_dataframe(self):
        import narwhals as nw
        from fastmob.utils._common import _prepare_trajectory

        nw_df = nw.from_native(self._make_df(), eager_only=True)
        result, *_ = _prepare_trajectory(
            nw_df,
            datetime_col="datetime",
            lat_col="lat",
            lng_col="lng",
            uid_col="uid",
        )
        assert isinstance(result, nw.DataFrame)

    def test_drops_nulls_in_required_columns(self):
        df, *_ = self._prepare(self._make_df())
        # 2 rows have nulls in lat or lng — only 2 rows should survive
        assert len(df) == 2

    def test_lat_lng_cast_to_float64(self):
        import narwhals as nw

        df_in = pd.DataFrame(
            {
                "datetime": pd.date_range("2020-01-01", periods=2, freq="h"),
                "lat": [1, 2],  # integers
                "lng": [10, 20],
            }
        )
        df, _, lat_col, lng_col, _ = self._prepare(df_in)
        assert df.get_column(lat_col).dtype == nw.Float64
        assert df.get_column(lng_col).dtype == nw.Float64

    def test_datetime_strings_are_converted(self):
        import narwhals as nw

        df_in = pd.DataFrame(
            {
                "datetime": ["2020-01-01 01:00:00", "2020-01-01 00:00:00"],
                "lat": [1.0, 2.0],
                "lng": [10.0, 20.0],
            }
        )
        df, datetime_col, *_ = self._prepare(df_in)
        assert df.get_column(datetime_col).dtype == nw.Datetime
        assert df.get_column("lat").to_list() == [2.0, 1.0]

    def test_sorted_by_uid_then_datetime(self):
        from fastmob.constants import ROW_ORDER_COL

        df_in = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-01", "2020-01-01"]),
                "lat": [0.0, 1.0, 2.0, 3.0],
                "lng": [0.0, 1.0, 2.0, 3.0],
            }
        )
        df, _, _, _, uid_col = self._prepare(df_in)
        assert ROW_ORDER_COL not in df.columns
        uids = df.get_column(uid_col).to_list()
        # All "a" rows come before all "b" rows
        a_indices = [i for i, u in enumerate(uids) if u == "a"]
        b_indices = [i for i, u in enumerate(uids) if u == "b"]
        assert max(a_indices) < min(b_indices)

    def test_sort_false_preserves_row_order_after_dropping_nulls(self):
        import narwhals as nw
        from fastmob.constants import ROW_ORDER_COL

        df_in = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-01", "2020-01-01"]),
                "lat": [0, 1, None, 3],
                "lng": [10, 11, 12, 13],
            }
        )
        df, _, lat_col, lng_col, uid_col = self._prepare(df_in, sort=False)

        assert ROW_ORDER_COL not in df.columns
        assert df.get_column(uid_col).to_list() == ["b", "a", "a"]
        assert df.get_column(lat_col).to_list() == [0.0, 1.0, 3.0]
        assert df.get_column(lat_col).dtype == nw.Float64
        assert df.get_column(lng_col).dtype == nw.Float64

    def test_detect_raises_on_missing_column_before_prepare(self):
        import narwhals as nw
        from fastmob.utils._common import _detect_trajectory_columns

        df_in = pd.DataFrame({"datetime": [], "lat": []})
        nw_df = nw.from_native(df_in, eager_only=True)
        with pytest.raises(ValueError, match="longitude"):
            _detect_trajectory_columns(nw_df)


class TestBuildTimeOrderedUserRanges:
    def test_pandas_string_uids_use_arrow_rust_path(self):
        import narwhals as nw
        from fastmob.utils._common import _timestamp_arrow
        from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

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
        timestamps = _timestamp_arrow(nw_df, "datetime")

        uid_values, indices, ends = _build_indexed_user_ranges(
            len(nw_df),
            _uid_arrow(nw_df, "uid"),
            timestamps,
        )

        assert uid_values.to_pylist() == ["b", "a"]
        assert indices.to_pylist() == [2, 0, 3, 1]
        assert ends.to_pylist() == [2, 4]

    def test_polars_string_uids_use_first_seen_arrow_rust_path(self):
        import narwhals as nw
        from fastmob.utils._common import _timestamp_arrow
        from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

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
        timestamps = _timestamp_arrow(nw_df, "datetime")

        uid_values, indices, ends = _build_indexed_user_ranges(
            len(nw_df),
            _uid_arrow(nw_df, "uid"),
            timestamps,
        )

        assert uid_values.to_pylist() == ["b", "a"]
        assert indices.to_pylist() == [2, 0, 3, 1]
        assert ends.to_pylist() == [2, 4]

    def test_equal_timestamps_keep_original_row_order(self):
        import narwhals as nw
        from fastmob.utils._common import _timestamp_arrow
        from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

        df = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(["2020-01-01 00:00:00"] * 4),
            }
        )
        nw_df = nw.from_native(df, eager_only=True)
        timestamps = _timestamp_arrow(nw_df, "datetime")

        uid_values, indices, ends = _build_indexed_user_ranges(len(nw_df), _uid_arrow(nw_df, "uid"), timestamps)

        assert uid_values.to_pylist() == ["b", "a"]
        assert indices.to_pylist() == [0, 2, 1, 3]
        assert ends.to_pylist() == [2, 4]


class TestBuildIndexedUserRangesFast:
    def test_pandas_string_uids_use_first_seen_numpy_rust_path(self):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

        df = nw.from_native(
            pd.DataFrame({"uid": ["b", "a", "b", "c", "a", "c"]}),
            eager_only=True,
        )

        uid_values, indices, ends = _build_indexed_user_ranges(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == ["b", "a", "c"]
        assert indices.to_pylist() == [0, 2, 1, 4, 3, 5]
        assert ends.to_pylist() == [2, 4, 6]

    def test_polars_string_uids_use_first_seen_arrow_rust_path(self):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_indexed_user_ranges, _uid_arrow

        pl = pytest.importorskip("polars", reason="Polars not installed")
        df = nw.from_native(
            pl.DataFrame({"uid": ["b", "a", "b", "c", "a", "c"]}),
            eager_only=True,
        )

        uid_values, indices, ends = _build_indexed_user_ranges(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == ["b", "a", "c"]
        assert indices.to_pylist() == [0, 2, 1, 4, 3, 5]
        assert ends.to_pylist() == [2, 4, 6]


# ---------------------------------------------------------------------------
# _build_presorted_user_ends
# ---------------------------------------------------------------------------


class TestBuildPresortedUserEnds:
    def test_builds_ends_from_pandas_contiguous_uid_groups(self):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

        df = nw.from_native(pd.DataFrame({"uid": ["a", "a", "b", "b", "b", "c"]}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == ["a", "b", "c"]
        assert ends.to_pylist() == [2, 5, 6]

    def test_builds_ends_from_pandas_uint64_uid_groups(self):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

        df = nw.from_native(
            pd.DataFrame({"uid": pd.Series([1, 1, 3, 3, 9], dtype="uint64")}),
            eager_only=True,
        )

        uid_values, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == [1, 3, 9]
        assert ends.to_pylist() == [2, 4, 5]

    @pytest.mark.parametrize(
        ("uids", "grouped"),
        [
            ([1, 1, 2, 2, 3], True),
            ([1, 1, 2, 2, 1], False),
            ([1] * 256 + [2, 2], True),
            ([1] * 257 + [2, 2], True),
            ([1] * 255 + [2, 1], False),
            (["a", "a", "b", "b"], True),
            (["a", "a", "b", "a"], False),
        ],
    )
    def test_check_grouped_returns_none_when_a_uid_has_two_runs(self, uids, grouped):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

        df = nw.from_native(pd.DataFrame({"uid": uids}), eager_only=True)

        checked = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"), check_grouped=True)
        unchecked_labels, unchecked_ends = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"))

        if grouped:
            labels, ends = checked
            assert labels.equals(unchecked_labels)
            assert ends.equals(unchecked_ends)
        else:
            assert checked is None

    @pytest.mark.parametrize(
        ("seconds", "latitudes", "qualifies"),
        [
            ([0, 1, 0, 1], [0.0, 0.0, 0.0, 0.0], True),
            ([1, 0, 0, 1], [0.0, 0.0, 0.0, 0.0], False),
            ([0, 1, 0, 1], [0.0, float("nan"), 0.0, 0.0], False),
        ],
    )
    def test_returns_none_for_rows_out_of_time_order_or_without_coordinates(self, seconds, latitudes, qualifies):
        import pyarrow as pa
        from fastmob.utils._user_ranges import _build_presorted_user_ends

        result = _build_presorted_user_ends(
            4,
            pa.array([1, 1, 2, 2]),
            pa.array(seconds, type=pa.timestamp("s")),
            coordinates=(pa.array(latitudes), pa.array([0.0] * 4)),
        )

        assert (result is not None) is qualifies

    def test_builds_empty_ends_for_empty_uid_dataframe(self):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

        df = nw.from_native(pd.DataFrame({"uid": []}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == []
        assert ends.to_pylist() == []

    def test_builds_single_end_without_uid_column(self):
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends

        df = nw.from_native(pd.DataFrame({"lat": [1.0, 2.0, 3.0]}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(len(df), None)

        assert uid_values is None
        assert ends.to_pylist() == [3]

    def test_builds_ends_from_polars_contiguous_uid_groups(self):
        pl = pytest.importorskip("polars", reason="Polars not installed")
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

        df = nw.from_native(pl.DataFrame({"uid": ["a", "a", "b", "b", "c"]}), eager_only=True)

        uid_values, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == ["a", "b", "c"]
        assert ends.to_pylist() == [2, 4, 5]

    def test_builds_ends_from_polars_uint64_uid_groups(self):
        pl = pytest.importorskip("polars", reason="Polars not installed")
        import narwhals as nw
        from fastmob.utils._user_ranges import _build_presorted_user_ends, _uid_arrow

        df = nw.from_native(
            pl.DataFrame({"uid": [1, 1, 3, 3, 9]}, schema={"uid": pl.UInt64}),
            eager_only=True,
        )

        uid_values, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, "uid"))

        assert uid_values.to_pylist() == [1, 3, 9]
        assert ends.to_pylist() == [2, 4, 5]


class TestAsArrow:
    """`_as_arrow` keeps NaN a value, never a null, and shares NumPy float buffers."""

    def test_numpy_backed_pandas_shares_the_buffer_and_keeps_nan_as_a_value(self):
        import narwhals as nw
        import numpy as np
        from fastmob.utils._common import _as_arrow

        values = np.array([1.0, np.nan, 3.0, np.inf])
        native = pd.DataFrame({"x": values})
        series = nw.from_native(native, eager_only=True).get_column("x")

        out = _as_arrow(series)

        assert out.null_count == 0
        assert out.buffers()[1].address == native["x"].to_numpy().ctypes.data
        assert np.array_equal(out.to_numpy(), values, equal_nan=True)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_nan_stays_a_value_where_the_backend_conversion_would_make_it_null(self, dtype):
        import narwhals as nw
        import numpy as np
        from fastmob.utils._common import _as_arrow

        native = pd.Series(np.array([1.0, np.nan], dtype=dtype))
        series = nw.from_native(native, series_only=True)

        assert series.to_arrow().null_count == 1
        assert _as_arrow(series).null_count == 0
        assert _as_arrow(native).null_count == 0

    @pytest.mark.parametrize("backend", ["polars", "arrow_pandas", "masked_pandas", "pyarrow"])
    def test_nulls_stay_nulls(self, backend):
        import narwhals as nw
        import pyarrow as pa
        from fastmob.utils._common import _as_arrow

        if backend == "polars":
            pl = pytest.importorskip("polars", reason="Polars not installed")
            native = pl.DataFrame({"x": [1.0, None, 3.0]})
        elif backend == "arrow_pandas":
            native = pd.DataFrame({"x": pd.array([1.0, None, 3.0], dtype=pd.ArrowDtype(pa.float64()))})
        elif backend == "masked_pandas":
            native = pd.DataFrame({"x": pd.array([1.0, None, 3.0], dtype="Float64")})
        else:
            native = pa.table({"x": [1.0, None, 3.0]})
        series = nw.from_native(native, eager_only=True).get_column("x")

        assert _as_arrow(series).to_pylist() == [1.0, None, 3.0]

    @pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
    def test_several_columns_keep_nan_as_a_value(self, backend):
        import narwhals as nw
        from fastmob.utils._common import _to_arrow_columns

        data = {"x": [1.0, float("nan")], "y": [1, 2]}
        if backend == "pandas":
            native = pd.DataFrame(data)
        elif backend == "polars":
            native = pytest.importorskip("polars", reason="Polars not installed").DataFrame(data)
        else:
            native = pytest.importorskip("pyarrow").table(data)

        columns = _to_arrow_columns(nw.from_native(native, eager_only=True), ["x", "y"])

        assert columns["x"].null_count == 0
        assert columns["y"].to_pylist() == [1, 2]


# ---------------------------------------------------------------------------
# _already_sorted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("uids", "days", "expected"),
    [
        ([1, 1, 2], [1, 2, 1], True),
        ([1, 1, 2], [1, 1, 1], True),
        (["a", "a", "b"], [1, 2, 1], True),
        ([7], [1], True),
        ([2, 2, 1], [1, 2, 1], False),
        (["b", "a", "a"], [1, 1, 2], False),
        ([1, 2, 1], [1, 1, 2], False),
        ([1, 1, 2], [2, 1, 1], False),
        ([1.0, 1.0, 2.0], [1, 2, 1], False),
        (["a", None, "b"], [1, 2, 1], False),
    ],
)
def test_already_sorted_is_true_only_when_a_sort_would_move_no_row(uids, days, expected):
    import narwhals as nw
    from fastmob.utils._user_ranges import _already_sorted

    frame = pd.DataFrame({"uid": uids, "datetime": pd.to_datetime([f"2020-01-0{day}" for day in days])})
    assert _already_sorted(nw.from_native(frame, eager_only=True), "uid", "datetime") is expected


def test_already_sorted_is_false_for_unparsed_or_missing_columns():
    import narwhals as nw
    from fastmob.utils._user_ranges import _already_sorted

    df = nw.from_native(pd.DataFrame({"uid": [1], "datetime": ["2020-01-01"]}), eager_only=True)
    assert _already_sorted(df, "uid", "datetime") is False
    assert _already_sorted(df, "user", "datetime") is False


@pytest.mark.parametrize("name", ["filter", "simplify", "compress", "stay_locations"])
def test_preprocessing_in_place_matches_the_indexed_path(name):
    """Sorted rows are read in place; the same rows with the users interleaved go through row numbers."""
    import numpy as np
    from fastmob import preprocessing

    rng = np.random.default_rng(4)
    n = 600
    rows = pd.DataFrame(
        {
            "uid": np.repeat([1, 2, 3], n // 3),
            "datetime": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.tile(np.arange(n // 3) * 600, 3), unit="s"),
            "lat": np.repeat(rng.normal(45, 0.01, n // 12), 12),
            "lng": np.repeat(rng.normal(3, 0.01, n // 12), 12) + rng.normal(0, 1e-5, n),
        }
    )
    # A stable sort by time interleaves the users and keeps each one's order.
    interleaved = rows.sort_values("datetime", kind="stable")
    function = getattr(preprocessing, name)
    expected = function(rows).sort_values(["uid", "datetime"]).reset_index(drop=True)
    result = function(interleaved).sort_values(["uid", "datetime"]).reset_index(drop=True)

    assert len(expected) > 0
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("time_zone", [None, "America/Sao_Paulo"])
def test_timestamps_in_milliseconds_round_down_and_keep_nulls(unit, time_zone):
    """Ticks before 1970 round down to the millisecond, a null becomes the sentinel, a time zone keeps the instant."""
    import narwhals as nw
    import numpy as np
    import polars as pl
    import pyarrow as pa
    from fastmob.utils._common import _timestamp_arrow

    ticks = np.array([-1500, -1000, -1, 0, 1, 1500], dtype="int64")
    per_second = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[unit]
    expected = [int(tick) * 1000 // per_second for tick in ticks] + [np.iinfo("int64").min]
    values = pa.array([*ticks.tolist(), None], pa.timestamp(unit, time_zone))
    frames = [pd.DataFrame({"t": values.to_pandas()}), pa.table({"t": values})]
    if unit != "s":
        frames.append(pl.DataFrame({"t": pl.from_arrow(values)}))

    for frame in frames:
        df = nw.from_native(frame, eager_only=True)
        assert _timestamp_arrow(df, "t", as_ms=True).to_pylist() == expected


def test_preparing_ordered_pandas_rows_does_not_share_memory_with_the_input():
    """Rows already in order are not sorted; the result still has its own memory."""
    from fastmob.utils._common import _prepare_trajectory

    rows = pd.DataFrame(
        {
            "uid": [1, 1, 2],
            "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"]),
            "lat": 1.0,
            "lng": 2.0,
        }
    )
    before = rows.copy()
    result = _prepare_trajectory(rows)[0].to_native()
    result.loc[:, "lat"] = -1.0

    pd.testing.assert_frame_equal(rows, before)
    assert result["uid"].tolist() == [1, 1, 2]


@pytest.mark.parametrize("time_zone", [None, "Asia/Kathmandu"])
def test_local_hours_and_weekdays_match_pandas(time_zone):
    """Hours and weekdays follow the local clock, before 1970 too, on every backend."""
    import narwhals as nw
    import polars as pl
    import pyarrow as pa
    from fastmob.utils._common import _hour_of_day, _iso_weekday

    times = pd.Series(pd.to_datetime([-400_000, -1, 0, 86_399, 90_061, 1_700_000_000], unit="s"))
    if time_zone:
        times = times.dt.tz_localize("UTC").dt.tz_convert(time_zone)
    local = times.dt.tz_localize(None) if time_zone else times
    frame = pd.DataFrame({"t": times})

    for native in (frame, pl.from_pandas(frame), pa.Table.from_pandas(frame)):
        df = nw.from_native(native, eager_only=True)
        assert _hour_of_day(df, "t").to_list() == local.dt.hour.tolist()
        assert _iso_weekday(df, "t").to_list() == (local.dt.weekday + 1).tolist()
