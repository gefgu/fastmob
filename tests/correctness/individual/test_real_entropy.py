"""Correctness tests for fastmob/measures/individual/real_entropy.py."""

from __future__ import annotations

import math

import narwhals as nw
import numpy as np
import pandas as pd
import pytest


def _with_location_ids(df):
    """Add the explicit location IDs consumed by real_entropy."""
    nw_df = nw.from_native(df, eager_only=True)
    return nw_df.with_columns(
        (nw.col("lat").cast(nw.String) + nw.lit("_") + nw.col("lng").cast(nw.String)).alias("location_id")
    ).to_native()


# ---------------------------------------------------------------------------
# Known-value assertions.
#
# The synthetic fixture has 3 users, 5 GPS points each. All 5 locations per
# user are distinct and visited exactly once.
# ---------------------------------------------------------------------------

EXPECTED_ENTROPY: float = math.log2(5)


def _kontoyiannis_entropy(sequence: list) -> float:
    """``n log2(n) / sum(L)``, computed straight from the definition.

    ``L`` at position ``i`` is the length of the shortest stretch starting at ``i`` that does not occur within the
    first ``i`` visits, or one more than the visits that are left when every stretch does.
    """
    n = len(sequence)
    if n <= 1:
        return 0.0

    def occurred(stretch: list, i: int) -> bool:
        return any(sequence[j : j + len(stretch)] == stretch for j in range(i - len(stretch) + 1))

    total = 0
    for i in range(n):
        length = 1
        while i + length <= n and occurred(sequence[i : i + length], i):
            length += 1
        total += length
    return n * math.log2(n) / total


def _visits(places: list) -> pd.DataFrame:
    """One user's visits to ``places``, an hour apart."""
    return pd.DataFrame(
        {"uid": 1, "datetime": pd.date_range("2020-01-01", periods=len(places), freq="h"), "location_id": places}
    )


def _to_dict(df) -> dict:
    """Convert a real_entropy result DataFrame to {uid: entropy_value}."""
    nw_df = nw.from_native(df, eager_only=True)
    columns = nw_df.columns
    uid_col = next((c for c in ("uid", "user", "user_id") if c in columns), None)
    if uid_col is None:
        raise AssertionError("Result lacks uid/user/user_id column")
    return {row[uid_col]: row["real_entropy"] for row in nw_df.rows(named=True)}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_real_entropy_known_values(synthetic_tdf):
    """Five distinct locations visited once each gives real_entropy == log2(5)."""
    from fastmob.measures.individual.real_entropy import real_entropy

    result = real_entropy(_with_location_ids(synthetic_tdf))
    mapping = _to_dict(result)

    assert set(mapping.keys()) == {"user_a", "user_b", "user_c"}
    for uid, val in mapping.items():
        assert math.isclose(val, EXPECTED_ENTROPY, rel_tol=1e-9), f"uid={uid!r}: got {val}, expected {EXPECTED_ENTROPY}"


def test_real_entropy_repeated_location():
    """A sequence with repeated visits captures temporal correlations."""
    from fastmob.measures.individual.real_entropy import real_entropy

    # User "a": alternates between two locations — strong temporal structure
    df = pd.DataFrame(
        {
            "uid": ["a"] * 6,
            "datetime": pd.date_range("2020-01-01", periods=6, freq="h"),
            "lat": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            "lng": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    result = real_entropy(_with_location_ids(df))
    mapping = _to_dict(result)

    seq = ["1.0_0.0", "2.0_0.0", "1.0_0.0", "2.0_0.0", "1.0_0.0", "2.0_0.0"]
    expected = _kontoyiannis_entropy(seq)
    assert math.isclose(mapping["a"], expected, rel_tol=1e-9)


def test_real_entropy_single_location():
    """A user with one observation has real_entropy == 0 (length-1 sequence)."""
    from fastmob.measures.individual.real_entropy import real_entropy

    # The Kontoyiannis estimator returns 0.0 only for sequences of length <= 1.
    # Use a single observation to exercise that path.
    df = pd.DataFrame(
        {
            "uid": ["a"],
            "datetime": pd.date_range("2020-01-01", periods=1, freq="h"),
            "lat": [1.0],
            "lng": [2.0],
        }
    )
    result = real_entropy(_with_location_ids(df))
    mapping = _to_dict(result)
    assert mapping["a"] == 0.0


def test_real_entropy_no_uid():
    """Without a uid column the whole frame is treated as one individual."""
    from fastmob.measures.individual.real_entropy import real_entropy

    df = pd.DataFrame(
        {
            "datetime": pd.date_range("2020-01-01", periods=4, freq="h"),
            "lat": [1.0, 2.0, 3.0, 4.0],
            "lng": [0.0, 0.0, 0.0, 0.0],
        }
    )
    result = real_entropy(_with_location_ids(df))
    nw_result = nw.from_native(result, eager_only=True)
    assert "real_entropy" in nw_result.columns
    assert len(nw_result) == 1

    seq = ["1.0_0.0", "2.0_0.0", "3.0_0.0", "4.0_0.0"]
    expected = _kontoyiannis_entropy(seq)
    row = nw_result.rows(named=True)[0]
    assert math.isclose(row["real_entropy"], expected, rel_tol=1e-9)


def test_real_entropy_multiple_users_independent():
    """Each user's entropy is computed independently from others."""
    from fastmob.measures.individual.real_entropy import real_entropy

    df = pd.DataFrame(
        {
            "uid": ["a", "a", "b", "b", "b"],
            "datetime": pd.date_range("2020-01-01", periods=5, freq="h"),
            "lat": [1.0, 2.0, 10.0, 10.0, 10.0],
            "lng": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    result = real_entropy(_with_location_ids(df))
    mapping = _to_dict(result)

    expected_a = _kontoyiannis_entropy(["1.0_0.0", "2.0_0.0"])
    expected_b = _kontoyiannis_entropy(["10.0_0.0", "10.0_0.0", "10.0_0.0"])

    assert math.isclose(mapping["a"], expected_a, rel_tol=1e-9)
    assert math.isclose(mapping["b"], expected_b, rel_tol=1e-9)


def test_real_entropy_polars_known_values(synthetic_tdf_polars):
    """Polars input yields the same result as pandas."""
    from fastmob.measures.individual.real_entropy import real_entropy

    result = real_entropy(_with_location_ids(synthetic_tdf_polars))
    mapping = _to_dict(result)

    assert set(mapping.keys()) == {"user_a", "user_b", "user_c"}
    for uid, val in mapping.items():
        assert math.isclose(val, EXPECTED_ENTROPY, rel_tol=1e-9), (
            f"uid={uid!r}: got {val}, expected {EXPECTED_ENTROPY} (Polars)"
        )


def test_real_entropy_output_backend_matches_input(synthetic_tdf):
    """Result backend matches the input backend (pandas in, pandas out)."""
    from fastmob.measures.individual.real_entropy import real_entropy

    result = real_entropy(_with_location_ids(synthetic_tdf))
    assert isinstance(result, pd.DataFrame), f"Expected pandas DataFrame, got {type(result)}"


@pytest.mark.parametrize(
    ("places", "expected"),
    [
        ("AAAA", 1.0),  # L = 1, 2, 3, 2
        ("AAAB", 4 * 2 / 6),  # L = 1, 2, 2, 1: the last visit counts
        ("ABABAB", 6 * math.log2(6) / 13),  # L = 1, 1, 3, 3, 3, 2
    ],
)
def test_real_entropy_follows_its_definition(places, expected):
    """Values worked out by hand; a repeat must lie entirely before the position it is counted at."""
    from fastmob.measures.individual.real_entropy import real_entropy

    result = real_entropy(_visits(list(places)))

    assert result["real_entropy"].iloc[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("n_places", [1, 2, 5, 50])
def test_real_entropy_of_long_sequences_follows_its_definition(n_places):
    """Sequences long enough for the kernel's linear-time path."""
    from fastmob.measures.individual.real_entropy import real_entropy

    places = np.random.default_rng(3).integers(0, n_places, 300).tolist()

    result = real_entropy(_visits(places))

    assert result["real_entropy"].iloc[0] == pytest.approx(_kontoyiannis_entropy(places), rel=1e-12)
