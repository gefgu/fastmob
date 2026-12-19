"""Correctness tests for trajectory column detection and preparation."""

from __future__ import annotations

import pandas as pd
import pytest


class TestDetectTrajectoryColumns:
    def _make_nw_df(self, columns: list[str]):
        import narwhals as nw

        data = {col: [] for col in columns}
        return nw.from_native(pd.DataFrame(data), eager_only=True)

    def test_detects_standard_columns(self):
        from fastmob.utils._trajectory import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat", "lng", "uid"])
        dt, lat, lng, uid = _detect_trajectory_columns(nw_df)
        assert dt == "datetime"
        assert lat == "lat"
        assert lng == "lng"
        assert uid == "uid"

    def test_uid_is_none_when_absent(self):
        from fastmob.utils._trajectory import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat", "lng"])
        _dt, _lat, _lng, uid = _detect_trajectory_columns(nw_df)
        assert uid is None

    def test_explicit_override_used(self):
        from fastmob.utils._trajectory import _detect_trajectory_columns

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
        from fastmob.utils._trajectory import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat"])  # missing lng
        with pytest.raises(ValueError, match="longitude"):
            _detect_trajectory_columns(nw_df)

    def test_error_message_lists_candidates(self):
        from fastmob.utils._trajectory import _detect_trajectory_columns

        nw_df = self._make_nw_df(["datetime", "lat"])
        with pytest.raises(ValueError, match="lng"):
            _detect_trajectory_columns(nw_df)

    def test_detects_alternative_column_names(self):
        from fastmob.utils._trajectory import _detect_trajectory_columns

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
        from fastmob.utils._trajectory import _detect_trajectory_columns, _prepare_trajectory

        nw_df = nw.from_native(df_in, eager_only=True)
        datetime_col, lat_col, lng_col, uid_col = _detect_trajectory_columns(nw_df)
        df = _prepare_trajectory(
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
        from fastmob.utils._trajectory import _prepare_trajectory

        nw_df = nw.from_native(self._make_df(), eager_only=True)
        result = _prepare_trajectory(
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
        from fastmob.utils._trajectory import _ROW_ORDER_COL

        df_in = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-01", "2020-01-01"]),
                "lat": [0.0, 1.0, 2.0, 3.0],
                "lng": [0.0, 1.0, 2.0, 3.0],
            }
        )
        df, _, _, _, uid_col = self._prepare(df_in)
        assert _ROW_ORDER_COL not in df.columns
        uids = df.get_column(uid_col).to_list()
        # All "a" rows come before all "b" rows
        a_indices = [i for i, u in enumerate(uids) if u == "a"]
        b_indices = [i for i, u in enumerate(uids) if u == "b"]
        assert max(a_indices) < min(b_indices)

    def test_sort_false_preserves_row_order_after_dropping_nulls(self):
        import narwhals as nw
        from fastmob.utils._trajectory import _ROW_ORDER_COL

        df_in = pd.DataFrame(
            {
                "uid": ["b", "a", "b", "a"],
                "datetime": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-01", "2020-01-01"]),
                "lat": [0, 1, None, 3],
                "lng": [10, 11, 12, 13],
            }
        )
        df, _, lat_col, lng_col, uid_col = self._prepare(df_in, sort=False)

        assert _ROW_ORDER_COL not in df.columns
        assert df.get_column(uid_col).to_list() == ["b", "a", "a"]
        assert df.get_column(lat_col).to_list() == [0.0, 1.0, 3.0]
        assert df.get_column(lat_col).dtype == nw.Float64
        assert df.get_column(lng_col).dtype == nw.Float64

    def test_drop_nulls_false_preserves_null_coordinate_rows(self):
        df, *_ = self._prepare(self._make_df(), sort=False, drop_nulls=False)
        assert len(df) == 4

    def test_detect_raises_on_missing_column_before_prepare(self):
        import narwhals as nw
        from fastmob.utils._trajectory import _detect_trajectory_columns

        df_in = pd.DataFrame({"datetime": [], "lat": []})
        nw_df = nw.from_native(df_in, eager_only=True)
        with pytest.raises(ValueError, match="longitude"):
            _detect_trajectory_columns(nw_df)
