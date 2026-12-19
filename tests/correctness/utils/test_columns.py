"""Correctness tests for column auto-detection helpers."""

from __future__ import annotations


class TestPickExistingColumn:
    def test_returns_first_match(self):
        from fastmob.utils._columns import _pick_existing_column

        assert _pick_existing_column(["lat", "latitude"], ["lat", "latitude"]) == "lat"

    def test_skips_absent_candidates(self):
        from fastmob.utils._columns import _pick_existing_column

        assert _pick_existing_column(["latitude"], ["lat", "latitude"]) == "latitude"

    def test_returns_none_when_no_match(self):
        from fastmob.utils._columns import _pick_existing_column

        assert _pick_existing_column(["x", "y"], ["lat", "latitude"]) is None

    def test_empty_columns(self):
        from fastmob.utils._columns import _pick_existing_column

        assert _pick_existing_column([], ["lat"]) is None

    def test_empty_candidates(self):
        from fastmob.utils._columns import _pick_existing_column

        assert _pick_existing_column(["lat"], []) is None
