"""Tests for the diversity DataFrame-level measure."""

import narwhals as nw
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from fastmob.measures.individual.diversity import diversity


def _diversity_visits():
    """Two users with predictable diversity patterns.

    u1: alternating A/B → moderate diversity
    u2: always same → low diversity (close to 0)
    """
    return pd.DataFrame(
        {
            "agent_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2", "u2"],
            "location_id": ["home", "work", "home", "work", "home", "home", "home", "home"],
        }
    )


def test_diversity_result_shape():
    """Result has one row per user and columns [user_id_col, 'diversity']."""
    df = _diversity_visits()
    result = diversity(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert "agent_id" in result.columns
    assert "diversity" in result.columns


def test_diversity_polars_backend_matches_input():
    pl = pytest.importorskip("polars", reason="Polars not installed")
    result = diversity(pl.from_pandas(_diversity_visits()))
    assert isinstance(result, pl.DataFrame)
    assert set(result.columns) == {"agent_id", "diversity"}
    assert result.height == 2


def test_diversity_range():
    """diversity values must be in [0, 1]."""
    df = _diversity_visits()
    result = diversity(df)
    assert (result["diversity"] >= 0).all()
    assert (result["diversity"] <= 1.0 + 1e-9).all()


def test_diversity_constant_user_has_lower_diversity_than_varied():
    """User who only visits one location has lower diversity than one who varies.

    A constant sequence still has some distinct substrings (same location_key
    repeated gives "AA", "AAA", etc.), so diversity is not exactly 0.
    However, it is strictly less than a fully varied sequence.
    """
    df_const = pd.DataFrame(
        {
            "agent_id": ["u1", "u1", "u1", "u1"],
            "location_id": ["home", "home", "home", "home"],
        }
    )
    df_varied = pd.DataFrame(
        {
            "agent_id": ["u2", "u2", "u2", "u2"],
            "location_id": ["a", "b", "c", "d"],
        }
    )
    r_const = diversity(df_const).iloc[0]["diversity"]
    r_varied = diversity(df_varied).iloc[0]["diversity"]
    assert r_const < r_varied


def test_diversity_varied_user_beats_constant_user():
    """More varied visit sequence produces higher diversity."""
    df = _diversity_visits()
    result = diversity(df).set_index("agent_id")
    # u2 is constant (all home_HOME) → diversity close to 0
    # u1 alternates → higher diversity
    assert result.loc["u1", "diversity"] > result.loc["u2", "diversity"]


def test_diversity_column_autodetection_user_id():
    """Auto-detects 'user_id' when 'agent_id' is absent."""
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "location_id": ["a", "b", "c", "c"],
        }
    )
    result = diversity(df)
    assert "user_id" in result.columns
    assert len(result) == 2


def test_diversity_multi_user_count():
    """Returns exactly one row per user."""
    df = pd.DataFrame(
        {
            "agent_id": ["u1", "u2", "u3", "u1", "u2"],
            "location_id": ["a", "b", "c", "a", "a"],
        }
    )
    result = diversity(df)
    assert len(result) == 3
    assert set(result["agent_id"]) == {"u1", "u2", "u3"}


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_diversity_reads_each_users_visits_in_time_order(backend):
    """The value must not depend on how the rows are laid out."""
    rng = np.random.default_rng(0)
    visits = pd.DataFrame(
        {
            "user_id": np.repeat(["u1", "u2", "u3"], 40),
            "start_timestamp": np.tile(pd.date_range("2020-01-01", periods=40, freq="h"), 3),
            "location_id": np.tile(["a", "a", "a", "b", "b", "c", "c", "c"], 15),
        }
    )
    ordered = diversity(visits).to_dict("list")
    shuffled = visits.iloc[rng.permutation(len(visits))].reset_index(drop=True)

    result = nw.from_native(diversity(_on_backend(shuffled, backend)), eager_only=True)

    assert result["user_id"].to_list() == ordered["user_id"]
    assert result["diversity"].to_list() == pytest.approx(ordered["diversity"])


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("with_times", [True, False])
def test_diversity_keeps_the_input_order_for_ties_and_without_a_datetime_column(backend, with_times):
    sequence = list("aaaaaaaabcbcbcbc") * 4
    visits = pd.DataFrame({"user_id": np.repeat(["u2", "u1"], len(sequence)), "location_id": sequence * 2})
    visits = visits.sample(frac=1.0, random_state=1).reset_index(drop=True)
    if with_times:
        visits["start_timestamp"] = pd.Timestamp("2020-01-01")  # every visit ties

    result = nw.from_native(diversity(_on_backend(visits, backend)), eager_only=True)

    expected = [_diversity_of(visits.loc[visits["user_id"] == user, "location_id"]) for user in ("u1", "u2")]
    assert result["diversity"].to_list() == pytest.approx(expected)


def test_diversity_datetime_column_can_be_named():
    visits = pd.DataFrame(
        {"user_id": "u1", "when": pd.date_range("2020-01-01", periods=6), "location_id": list("aaabbb")}
    )
    reordered = visits.iloc[[0, 3, 1, 4, 2, 5]].reset_index(drop=True)

    result = diversity(reordered, datetime_col="when")

    assert result["diversity"].tolist() == pytest.approx([_diversity_of(visits["location_id"])])
    with pytest.raises(ValueError, match="nope"):
        diversity(reordered, datetime_col="nope")


def _diversity_of(sequence) -> float:
    """Share of the substrings of a sequence that are distinct."""
    items = tuple(sequence)
    substrings = [items[i:j] for i in range(len(items)) for j in range(i + 1, len(items) + 1)]
    return len(set(substrings)) / len(substrings)


def _on_backend(data: pd.DataFrame, backend: str):
    if backend == "polars":
        return pytest.importorskip("polars").from_pandas(data)
    if backend == "pyarrow":
        return pa.Table.from_pandas(data, preserve_index=False)
    return data


def test_diversity_without_a_location_column_says_which_one_is_missing():
    visits = pd.DataFrame({"uid": [1], "datetime": pd.to_datetime(["2020-01-01"])})

    with pytest.raises(ValueError, match="location id column is required"):
        diversity(visits)
