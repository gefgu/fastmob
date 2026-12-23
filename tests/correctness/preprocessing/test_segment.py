"""Correctness tests for fastmob.preprocessing.segment.

Each hand-crafted fixture in ``conftest.py`` (``segment_tdf`` /
``segment_tdf_polars``) isolates one documented behavior per algorithm; see
the fixture docstring comments there for the exact geometry/timing choices.

fastmob's segmentation has a hard row-preservation contract: every method
adds a ``segment_id`` column without ever dropping rows. This is a
deliberate, documented semantic difference from MovingPandas'
``trajectory_splitter.py`` splitters, which drop rows outright (a
``min_length`` cutoff, or every row strictly inside a detected stop /
non-moving run / observation gap). Where MovingPandas would drop those rows,
fastmob instead folds them forward into a neighboring segment (or, for
``stop``, gives the stop its own bracketed segment) — see
``test_segment_short_non_moving_run_is_folded_forward_not_dropped`` below,
and each method's Rust kernel docstring, for the exact adaptation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from fastmob.preprocessing import segment


def _user(df, uid: str):
    if hasattr(df, "loc"):
        return df[df["uid"] == uid].reset_index(drop=True)
    import polars as pl

    return df.filter(pl.col("uid") == uid)


def test_observation_gap_a_two_hour_gap_splits_into_two_segments(segment_tdf):
    """A 2-hour gap (above a 10-minute gap_s threshold) between points 2 and
    3 starts a new segment there; every other point stays in segment 0."""
    user = _user(segment_tdf, "gap_case")
    result = segment(user, method="observation_gap", gap_s=600.0)
    assert result["segment_id"].tolist() == [0, 0, 0, 1, 1]


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_observation_gap_reads_arrow_milliseconds_without_narwhals_conversion(monkeypatch, order, backend):
    from fastmob.preprocessing import _segment

    timestamp_arrow = _segment._timestamp_arrow

    def native_only(df, datetime_col, *, as_ms=False):
        if as_ms:
            pytest.fail("contiguous Arrow millisecond timestamps should share their value buffer")
        return timestamp_arrow(df, datetime_col)

    monkeypatch.setattr(_segment, "_timestamp_arrow", native_only)
    times = pa.array([0, 1_000, 3_600_000], type=pa.timestamp("ms", tz="UTC")).take(order)
    df = pd.DataFrame(
        {
            "uid": ["u1"] * 3,
            "datetime": pd.Series(times, dtype=pd.ArrowDtype(times.type)),
            "lat": [10.0] * 3,
            "lng": [10.0] * 3,
        }
    )
    if backend == "polars":
        import polars as pl

        df = pl.from_pandas(df)

    result = segment(df, method="observation_gap", gap_s=600.0)
    assert result["segment_id"].to_list() == [[0, 0, 1][i] for i in order]


def test_observation_gap_row_count_is_preserved(segment_tdf):
    """segment() never drops rows, unlike MovingPandas' ObservationGapSplitter."""
    user = _user(segment_tdf, "gap_case")
    result = segment(user, method="observation_gap", gap_s=600.0)
    assert len(result) == len(user)


def test_value_change_creates_three_segments(segment_tdf):
    """poi values [a, a, b, b, c] change twice → 3 segments."""
    user = _user(segment_tdf, "value_case")
    result = segment(user, method="value_change", col_name="poi")
    assert result["segment_id"].tolist() == [0, 0, 1, 1, 2]


def test_temporal_hour_mode_matches_value_change_on_truncated_hour(segment_tdf):
    """temporal(mode='hour') buckets by truncated hour; 5 points 1 minute
    apart all share the same hour bucket → a single segment (0 minutes
    through 4 minutes never crosses an hour boundary)."""
    user = _user(segment_tdf, "value_case")
    result = segment(user, method="temporal", mode="hour")
    assert result["segment_id"].tolist() == [0, 0, 0, 0, 0]


def test_temporal_drops_a_null_datetime_row():
    """A null datetime anywhere in the trajectory must not crash the
    bucket-id builder on pandas: casting a NaT-derived NaN straight to
    Int64 raises there (unlike Polars' nullable Int64), discovered via a
    real Brightkite benchmark run where the raw dataset's few unparseable
    timestamps (`errors="coerce"` -> NaT) slipped into a large slice.
    """
    df = pd.DataFrame(
        {
            "uid": ["u1"] * 4,
            "datetime": pd.to_datetime(
                ["2020-01-01 00:00:00", "2020-01-01 00:30:00", None, "2020-01-01 02:00:00"], errors="coerce"
            ),
            "lat": [10.0, 10.0, 10.0, 10.0],
            "lng": [10.0, 10.0, 10.0, 10.0],
        }
    )
    with pytest.warns(UserWarning, match=r"1 row\(s\) with a null datetime"):
        result = segment(df, method="temporal", mode="hour")
    assert len(result) == len(df) - 1


def test_angle_change_a_ninety_degree_turn_starts_a_new_segment(segment_tdf):
    """0->1 heads due north, 1->2 heads due east: a 90 deg change, well
    above the default min_angle=45, starts a new segment at the turn point."""
    user = _user(segment_tdf, "angle_case")
    result = segment(user, method="angle_change")
    assert result["segment_id"].tolist() == [0, 0, 1]


def test_speed_a_long_parked_run_brackets_a_new_segment(segment_tdf):
    """Points 2,3 are parked (~0 km/h, below a speed_kmh=5.0 "moving" floor)
    for 300s, at the default duration_s=300 threshold: they get their own
    bracketing segment between the two moving legs."""
    user = _user(segment_tdf, "speed_case")
    result = segment(user, method="speed", speed_kmh=5.0)
    assert result["segment_id"].tolist() == [0, 0, 1, 1, 2, 2]


def test_segment_short_non_moving_run_is_folded_forward_not_dropped(segment_tdf):
    """A single parked point (60s, well under the 300s duration_s threshold)
    does not start a new segment at all — it is folded into the surrounding
    segment. MovingPandas' SpeedSplitter would instead drop every
    "non-moving" row outright (filtering them out before running
    ObservationGapSplitter on what remains); fastmob's row-preservation
    contract means the row survives, merged forward, rather than
    disappearing."""
    user = _user(segment_tdf, "short_parked_case")
    result = segment(user, method="speed", speed_kmh=5.0)
    assert result["segment_id"].tolist() == [0, 0, 0, 0]
    assert len(result) == len(user)


def test_stop_is_bracketed_by_two_moving_segments(segment_tdf):
    """A detected 40-minute stop (above the default 20-minute threshold)
    gets its own segment, bracketed by the moving segment before it and the
    moving segment after it."""
    user = _user(segment_tdf, "stop_case")
    result = segment(user, method="stop")
    assert result["segment_id"].tolist() == [0, 0, 1, 1, 1, 1, 2]


def test_segment_single_point_user():
    """Single-point user gets segment_id 0 (nothing to split)."""
    df = pd.DataFrame(
        {
            "uid": ["u1"],
            "datetime": [pd.Timestamp("2020-01-01")],
            "lat": [48.8566],
            "lng": [2.3522],
        }
    )
    result = segment(df, method="observation_gap", gap_s=60.0)
    assert result["segment_id"].tolist() == [0]


def test_segment_multiuser_segment_ids_restart_at_zero_per_user(segment_tdf):
    """Every uid's segment_id sequence restarts at 0, independent of other users."""
    result = segment(segment_tdf, method="value_change", col_name="poi")
    for uid, group in result.groupby("uid"):
        assert group["segment_id"].min() == 0, uid


def test_segment_returns_same_backend_type(segment_tdf):
    """Pandas input -> pandas output."""
    result = segment(segment_tdf, method="value_change", col_name="poi")
    assert isinstance(result, type(segment_tdf))


def test_segment_polars_backend(segment_tdf_polars):
    """Polars input -> Polars output, row count preserved, segment_id present."""
    import polars as pl

    result = segment(segment_tdf_polars, method="observation_gap", gap_s=600.0)
    assert isinstance(result, pl.DataFrame)
    assert len(result) == len(segment_tdf_polars)
    gap_case = result.filter(pl.col("uid") == "gap_case").sort("datetime")
    assert gap_case["segment_id"].to_list() == [0, 0, 0, 1, 1]


def test_segment_unknown_method_raises(segment_tdf):
    """An unrecognized ``method`` raises ValueError listing valid choices."""
    with pytest.raises(ValueError, match="unknown segment method"):
        segment(segment_tdf, method="not_a_real_method")


def test_segment_value_change_requires_col_name(segment_tdf):
    """``method='value_change'`` without ``col_name`` raises ValueError."""
    user = _user(segment_tdf, "value_case")
    with pytest.raises(ValueError, match="col_name"):
        segment(user, method="value_change")


def test_segment_unknown_temporal_mode_raises(segment_tdf):
    """An unrecognized ``mode`` for ``method='temporal'`` raises ValueError."""
    user = _user(segment_tdf, "value_case")
    with pytest.raises(ValueError, match="unknown temporal mode"):
        segment(user, method="temporal", mode="fortnight")


def _rand_index(row_ids: list, partition_a: dict, partition_b: dict) -> float:
    """Fraction of row-index pairs where two segment-id partitions agree on same/different-segment.

    A partition-equality-flavored similarity score (a co-membership Rand
    index) rather than strict set equality: two partitions can disagree on
    exact segment boundaries while still mostly agreeing on which rows
    travel together, which is what this measures. ``1.0`` means the two
    partitions are identical (up to relabeling); lower scores indicate
    genuine structural disagreement.

    @usedBy `test_segment_matches_cached_movingpandas_reference_partitions`.
    """
    n = len(row_ids)
    if n < 2:
        return 1.0
    agree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_a = partition_a[row_ids[i]] == partition_a[row_ids[j]]
            same_b = partition_b[row_ids[i]] == partition_b[row_ids[j]]
            if same_a == same_b:
                agree += 1
            total += 1
    return agree / total


def _mean_rand_index_over_kept_rows(result_df, cached: dict) -> float:
    """Mean per-uid Rand index between fastmob's segment_id and cached partitions.

    MovingPandas' splitters drop rows outright (a `min_length` cutoff, a
    detected stop's interior, an entire "non-moving"/gap run) — those rows
    never appear in ``cached``. fastmob never drops rows, so the comparison
    is restricted to exactly the row-index universe MovingPandas kept per
    user (``kept_rows``), isolating the actual grouping-structure question
    from that documented, deliberate row-preservation difference — the same
    spirit as `test_simplify.py`'s Jaccard-over-kept-row-index comparison
    for the row-dropping `simplify()` methods.

    @usedBy `test_segment_matches_cached_movingpandas_reference_partitions`.
    """
    scores = []
    for uid, group in result_df.groupby("uid"):
        cached_partition = cached.get(uid)
        if cached_partition is None:
            continue
        kept_rows = sorted(set().union(*cached_partition)) if cached_partition else []
        if not kept_rows:
            continue
        cached_seg = {row: seg_id for seg_id, rows in enumerate(cached_partition) for row in rows}
        fastmob_seg = dict(zip(group["row_index"].tolist(), group["segment_id"].tolist()))
        scores.append(_rand_index(kept_rows, cached_seg, fastmob_seg))
    return sum(scores) / len(scores) if scores else 1.0


@pytest.mark.parametrize(
    ("method", "kwargs", "min_mean_rand_index"),
    [
        # observation_gap/angle_change/value_change/temporal are exact or
        # near-exact ports of MovingPandas' own grouping-key logic (see
        # tests/populate_movingpandas_cache.py's module docstring) and match
        # (Rand index == 1.0) on every cached user.
        ("observation_gap", {"gap_s": 3600.0}, 0.99),
        ("angle_change", {"min_angle": 45.0, "min_speed_kmh": 0.0}, 0.99),
        ("value_change", {"col_name": "location_id"}, 0.99),
        ("temporal", {"mode": "day"}, 0.99),
        # speed and stop are compared with a documented, wide tolerance
        # (tracks gross regressions rather than asserting tight parity):
        # speed's "moving"/non-moving classification interacts differently
        # with MovingPandas' post-filter ObservationGapSplitter delegation
        # than fastmob's single-pass non-moving-run-duration criterion on
        # this sparse, low-frequency check-in dataset (mean Rand index
        # ~0.27 on the cached Brightkite slice); stop uses a genuinely
        # different stop-detection algorithm (fastmob's anchor-point
        # expanding window vs MovingPandas' point-cluster diameter), so a
        # `stop_radius_km`-to-`max_diameter` unit conversion is only an
        # approximate correspondence, not the same criterion (mean Rand
        # index ~0.29).
        ("speed", {"speed_kmh": 0.0, "duration_s": 300.0}, 0.2),
        ("stop", {"stop_radius_km": 0.2, "minutes_for_a_stop": 20.0}, 0.2),
    ],
)
def test_segment_matches_cached_movingpandas_reference_partitions(
    movingpandas_reference, method, kwargs, min_mean_rand_index
):
    """Partition agreement with the cached MovingPandas baseline on a Brightkite slice.

    Compared by **partition equality** (groupby(segment_id) -> set of
    row-index frozensets — here summarized as a co-membership Rand index,
    see `_rand_index`), not exact segment_id values, since segment numbering
    is not guaranteed to match between libraries — only the partition
    structure is (see the project plan's "Cache schema per capability
    area" section) — and restricted to MovingPandas' own kept-row universe
    per user (see `_mean_rand_index_over_kept_rows`).
    """
    cached = movingpandas_reference.segment_partitions(method)
    if cached is None:
        pytest.skip(f"No cached MovingPandas segment result for method={method!r}")

    input_df = movingpandas_reference.input_df
    result = segment(
        input_df,
        method=method,
        uid_col="uid",
        datetime_col="datetime",
        lat_col="lat",
        lng_col="lng",
        **kwargs,
    )
    result = result.assign(row_index=input_df["row_index"].to_numpy())
    mean_rand_index = _mean_rand_index_over_kept_rows(result, cached)
    assert mean_rand_index >= min_mean_rand_index, mean_rand_index


# ---------------------------------------------------------------------------
# sorted input: contiguous (presorted) kernel vs. indexed kernel
# ---------------------------------------------------------------------------
# Rows that are already grouped by user, in time order and free of null/non-finite values go to
# the contiguous kernel, which reads rows as they are. Everything else keeps taking the indexed route,
# which skips invalid rows and regroups interleaved users. The tests below pin that the two routes
# agree and that each input shape reaches the route it should.

_SORTED_ROUTE_METHODS = [
    ("observation_gap", {"gap_s": 900.0}),
    ("angle_change", {"min_angle": 30.0, "min_speed_kmh": 0.0}),
    ("angle_change", {"min_angle": 30.0, "min_speed_kmh": 2.0}),
    ("speed", {"speed_kmh": 3.0, "duration_s": 60.0}),
    ("stop", {"stop_radius_km": 0.05, "minutes_for_a_stop": 5.0}),
    ("value_change", {"col_name": "poi"}),
    ("temporal", {"mode": "hour"}),
]

_SORTED_ROUTE_SCENARIOS = [
    "clean",
    "nan_coordinate",
    "infinite_coordinate",
    "null_datetime",
    "interleaved_users",
    "repeated_uid_not_adjacent",
    "null_uid_block",
    "null_uid_split",
    "unsorted_time_within_user",
    "tz_aware_datetime",
    "no_uid_column",
]

_UID_KINDS = ["str", "int", "categorical", "float"]


def _walk_frame(scenario: str, uid_kind: str = "str") -> pd.DataFrame:
    """Several users' random walks, sorted by (user, time), then damaged according to ``scenario``."""
    rng = np.random.default_rng(11)
    frames = []
    for u, n in enumerate([1, 2, 40, 300, 7, 650, 1]):
        step = rng.exponential(30.0, n)
        step[rng.random(n) < 0.05] += 4000.0  # occasional long gaps
        t = np.cumsum(step)
        frames.append(
            pd.DataFrame(
                {
                    "uid": u,
                    "datetime": pd.Timestamp("2020-01-01") + pd.to_timedelta(t, unit="s"),
                    "lat": 40.0 + np.cumsum(rng.normal(0, 0.0004, n)) + u,
                    "lng": -3.0 + np.cumsum(rng.normal(0, 0.0004, n)),
                    "poi": rng.integers(0, 4, n).astype(str),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    if uid_kind == "str":
        df["uid"] = "u" + df["uid"].astype(str)
    elif uid_kind == "categorical":
        df["uid"] = pd.Categorical("u" + df["uid"].astype(str))
    elif uid_kind == "float":
        df["uid"] = df["uid"].astype(float)

    if scenario == "nan_coordinate":
        df.loc[rng.choice(n, 20, replace=False), "lat"] = float("nan")
    elif scenario == "infinite_coordinate":
        df.loc[rng.choice(n, 5, replace=False), "lng"] = float("inf")
    elif scenario == "null_datetime":
        df.loc[rng.choice(n, 20, replace=False), "datetime"] = pd.NaT
    elif scenario == "interleaved_users":
        # rows of different users alternate, each user's own rows stay in time order
        df = df.assign(_k=np.arange(n) % 7).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
    elif scenario == "repeated_uid_not_adjacent":
        # A A B ... A: the first user comes back after the others, with later timestamps
        again = df[df["uid"] == df["uid"].iloc[0]].copy()
        again["datetime"] = again["datetime"] + pd.Timedelta(days=3)
        df = pd.concat([df, again], ignore_index=True)
    elif scenario in ("null_uid_block", "null_uid_split"):
        if uid_kind == "int":
            df["uid"] = df["uid"].astype("Int64")
        blocks = [4] if scenario == "null_uid_block" else [1, 5]
        mask = df["uid"].isin([df["uid"].unique()[b] for b in blocks])
        df["uid"] = df["uid"].astype(object).where(~mask, None) if uid_kind != "int" else df["uid"].mask(mask)
    elif scenario == "unsorted_time_within_user":
        df = df.groupby("uid", sort=False, group_keys=False).sample(frac=1.0, random_state=5)
        df = df.reset_index(drop=True)
    elif scenario == "tz_aware_datetime":
        df["datetime"] = df["datetime"].dt.tz_localize("Europe/Madrid", ambiguous="NaT", nonexistent="NaT")
    elif scenario == "no_uid_column":
        df = df[df["uid"] == df["uid"].iloc[-3]].drop(columns="uid").reset_index(drop=True)
    return df


def _columns(scenario: str) -> dict:
    columns = {"datetime_col": "datetime", "lat_col": "lat", "lng_col": "lng"}
    if scenario != "no_uid_column":
        columns["uid_col"] = "uid"
    return columns


def _force_indexed_route(monkeypatch):
    """Reproduce the behaviour from before the contiguous route existed: always build indexed ranges."""
    import fastmob.preprocessing._segment as seg

    def always_indexed(n_rows, uid_values, timestamps=None, *, coordinates=None):
        return seg._build_indexed_user_ranges(n_rows, uid_values, timestamps)

    monkeypatch.setattr(seg, "_build_user_ranges_auto", always_indexed)


def _to_backend(df: pd.DataFrame, backend: str):
    if backend == "pandas":
        return df
    pl = pytest.importorskip("polars", reason="Polars not installed")
    out = pl.from_pandas(df)
    if "uid" in out.columns and df["uid"].dtype == "category":
        out = out.with_columns(pl.col("uid").cast(pl.Categorical))
    return out


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("scenario", _SORTED_ROUTE_SCENARIOS)
@pytest.mark.parametrize(("method", "kwargs"), _SORTED_ROUTE_METHODS)
def test_sorted_input_segment_ids_match_the_indexed_route(monkeypatch, method, kwargs, scenario, backend):
    df = _to_backend(_walk_frame(scenario), backend)
    columns = _columns(scenario)

    got = np.asarray(segment(df, method=method, **columns, **kwargs)["segment_id"])
    with monkeypatch.context() as m:
        _force_indexed_route(m)
        want = np.asarray(segment(df, method=method, **columns, **kwargs)["segment_id"])

    n_null = 20 if scenario == "null_datetime" else 0
    assert len(got) == len(df) - n_null
    np.testing.assert_array_equal(got, want)
    if method != "value_change" or scenario == "clean":
        # guard against a vacuous comparison: the method has to split something
        assert got.max() > 0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("uid_kind", _UID_KINDS)
@pytest.mark.parametrize("scenario", ["clean", "interleaved_users", "null_uid_block", "null_uid_split"])
@pytest.mark.parametrize(("method", "kwargs"), [_SORTED_ROUTE_METHODS[0], _SORTED_ROUTE_METHODS[1]])
def test_sorted_input_matches_the_indexed_route_for_every_uid_type(
    monkeypatch, method, kwargs, scenario, uid_kind, backend
):
    df = _to_backend(_walk_frame(scenario, uid_kind), backend)
    columns = _columns(scenario)

    got = np.asarray(segment(df, method=method, **columns, **kwargs)["segment_id"])
    with monkeypatch.context() as m:
        _force_indexed_route(m)
        want = np.asarray(segment(df, method=method, **columns, **kwargs)["segment_id"])
    np.testing.assert_array_equal(got, want)
    assert got.max() > 0


def test_signed_zero_float_uids_are_one_user_on_both_routes(monkeypatch):
    """The indexed factorizer treats -0.0 and 0.0 as one user; a plain run scan would see two."""
    df = pd.DataFrame(
        {
            "uid": [0.0, 0.0, -0.0, -0.0],
            "datetime": pd.to_datetime([0, 10_000, 20_000, 30_000], unit="s"),
            "lat": [0.0] * 4,
            "lng": [0.0] * 4,
        }
    )
    kwargs = {"method": "observation_gap", "gap_s": 900.0, **_columns("clean")}
    got = segment(df, **kwargs)["segment_id"].tolist()
    with monkeypatch.context() as m:
        _force_indexed_route(m)
        want = segment(df, **kwargs)["segment_id"].tolist()
    assert got == want


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_sorted_input_with_an_empty_frame_matches_the_indexed_route(monkeypatch, backend):
    df = _to_backend(_walk_frame("clean").iloc[0:0], backend)

    def outcome():
        try:
            return len(segment(df, method="observation_gap", gap_s=900.0, **_columns("clean")))
        except Exception as exc:  # noqa: BLE001 - the point is that both routes fail the same way
            return type(exc).__name__

    got = outcome()
    assert got == 0
    with monkeypatch.context() as m:
        _force_indexed_route(m)
        assert outcome() == got


def test_sorted_input_with_a_multi_chunk_polars_frame_matches_the_indexed_route(monkeypatch):
    pl = pytest.importorskip("polars", reason="Polars not installed")
    df = _walk_frame("clean", "int")
    bounds = np.linspace(0, len(df), 6).astype(int)
    chunked = pl.concat([pl.from_pandas(df.iloc[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:])], rechunk=False)
    assert chunked["lat"].n_chunks() > 1
    columns = _columns("clean")
    got = segment(chunked, method="angle_change", **columns)["segment_id"].to_numpy()
    with monkeypatch.context() as m:
        _force_indexed_route(m)
        want = segment(chunked, method="angle_change", **columns)["segment_id"].to_numpy()
    np.testing.assert_array_equal(got, want)


def _count_kernel_calls(monkeypatch):
    import fastmob.preprocessing._segment as seg

    calls = {"presorted": 0, "indexed": 0}
    presorted, indexed = seg.segment_trajectory_presorted, seg.segment_trajectory_indexed

    def count_presorted(*args, **kwargs):
        calls["presorted"] += 1
        return presorted(*args, **kwargs)

    def count_indexed(*args, **kwargs):
        calls["indexed"] += 1
        return indexed(*args, **kwargs)

    monkeypatch.setattr(seg, "segment_trajectory_presorted", count_presorted)
    monkeypatch.setattr(seg, "segment_trajectory_indexed", count_indexed)
    return calls


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("scenario", "uid_kind", "expected"),
    [
        ("clean", "str", "presorted"),
        ("clean", "int", "presorted"),
        ("no_uid_column", "str", "presorted"),
        ("unsorted_time_within_user", "str", "indexed"),
        ("null_uid_block", "str", "presorted"),
        ("clean", "categorical", "presorted"),
        ("clean", "float", "presorted"),
        ("nan_coordinate", "str", "indexed"),
        ("infinite_coordinate", "str", "indexed"),
        ("null_datetime", "str", "presorted"),
        ("interleaved_users", "str", "indexed"),
        ("repeated_uid_not_adjacent", "str", "indexed"),
        ("null_uid_split", "str", "indexed"),
    ],
)
def test_sorted_input_reaches_the_expected_kernel(monkeypatch, scenario, uid_kind, expected, backend):
    calls = _count_kernel_calls(monkeypatch)
    df = _to_backend(_walk_frame(scenario, uid_kind), backend)
    segment(df, method="observation_gap", gap_s=900.0, **_columns(scenario))
    other = "indexed" if expected == "presorted" else "presorted"
    assert calls[expected] == 1
    assert calls[other] == 0


def test_float_uids_split_into_the_same_users_on_both_routes(monkeypatch):
    """-0.0 and 0.0 are one user, and so are all NaNs, whether the rows are read in place or through indices."""
    nan = float("nan")
    uids = [-0.0, 0.0, 0.0, nan, -nan, 2.5, 2.5]
    df = pd.DataFrame(
        {
            "uid": uids,
            "datetime": pd.to_datetime([0, 60, 120, 0, 60, 0, 4000], unit="s"),
            "lat": [48.0] * len(uids),
            "lng": [2.0] * len(uids),
        }
    )
    in_place = segment(df, method="observation_gap", gap_s=900.0)["segment_id"].tolist()
    with monkeypatch.context() as m:
        _force_indexed_route(m)
        indexed = segment(df, method="observation_gap", gap_s=900.0)["segment_id"].tolist()
    assert in_place == indexed == [0, 0, 0, 0, 0, 0, 1]


def test_presorted_kernel_rejects_inconsistent_arguments():
    from fastmob._core import SegmentConfig, segment_trajectory_presorted

    lats = pa.array([1.0, 2.0, 3.0])
    lngs = pa.array([1.0, 2.0, 3.0])
    ms = pa.array([0, 1000, 2000], type=pa.int64())
    config = SegmentConfig(method="observation_gap", gap_s=10.0)

    ok = segment_trajectory_presorted(lats, lngs, ms, pa.array([2, 3], type=pa.uint64()), config)
    assert pa.array(ok).to_pylist() == [0, 0, 0]
    with pytest.raises(ValueError, match="final group end"):
        segment_trajectory_presorted(lats, lngs, ms, pa.array([2], type=pa.uint64()), config)
    with pytest.raises(ValueError, match="within array bounds"):
        segment_trajectory_presorted(lats, lngs, ms, pa.array([2, 5], type=pa.uint64()), config)
    with pytest.raises(ValueError):
        segment_trajectory_presorted(pa.array([1.0, None, 3.0]), lngs, ms, pa.array([3], type=pa.uint64()), config)
    value_change = SegmentConfig(method="value_change")
    with pytest.raises(ValueError, match="bucket_ids"):
        segment_trajectory_presorted(
            lats, lngs, ms, pa.array([3], type=pa.uint64()), value_change, pa.array([1, 2], type=pa.int64())
        )


def test_timestamps_ms_all_valid_flags_the_null_sentinel():
    from fastmob._core import timestamps_ms_all_valid

    assert timestamps_ms_all_valid(pa.array([0, 5, 10], type=pa.int64()))
    assert timestamps_ms_all_valid(pa.array([], type=pa.int64()))
    assert not timestamps_ms_all_valid(pa.array([0, -(2**63), 10], type=pa.int64()))
    assert not timestamps_ms_all_valid(pa.array([0, None, 10], type=pa.int64()))


@pytest.mark.skip(reason="movetk segmentation deferred, see plan doc")
def test_movetk_segmentation_placeholder():
    """Placeholder for MoveTK's Monotone/Model-based/Brownian-bridge segmentation.

    All three are explicitly out of scope for this phase (see the project
    plan's "What ships vs. what's deferred" table): Monotone is a generic
    criterion-family rather than one algorithm, Model-based needs a real
    change-point/model-selection framework, and Brownian-bridge is a full
    probabilistic movement model. MovingPandas' 6 splitters (all shipped
    here) already fully satisfy "a menu of segmentation criteria", so this
    is a documented deferral, not an oversight. When implemented, this test
    should assert that each MoveTK strategy produces a `segment_id` column
    whose partitions match a real MoveTK C++ driver run on the same
    Brightkite slice used elsewhere in this file.
    """
    raise NotImplementedError


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_observation_gap_threshold_ties_are_exact_in_milliseconds(backend):
    """A gap of exactly ``gap_s`` does not split; one millisecond more does.

    The kernels read the millisecond column directly, so differences are exact. Subtracting two epoch-scale
    seconds as floats (the previous behaviour) misjudges ``1.234 s`` here: the first spacing came out as
    greater than the threshold and started a spurious segment.
    """
    base = 1_700_000_000_123  # epoch milliseconds: two such values in f64 seconds cannot all be exact
    offsets = [0, 1234, 2468, 3703, 4937]  # spacings 1234, 1234, 1235, 1234 ms
    frame = pd.DataFrame(
        {
            "uid": ["u"] * len(offsets),
            "datetime": pd.to_datetime([base + offset for offset in offsets], unit="ms"),
            "lat": [0.0] * len(offsets),
            "lng": [0.0] * len(offsets),
        }
    )

    result = segment(
        _to_backend(frame, backend),
        method="observation_gap",
        gap_s=1.234,
        **_columns("clean"),
    )

    assert np.asarray(result["segment_id"]).tolist() == [0, 0, 0, 1, 1]


def test_factorize_accepts_empty_and_all_missing_arrow_columns():
    from fastmob.utils._common import _factorize_arrow_values

    codes, labels = _factorize_arrow_values(pa.array([], pa.null()), sort=False)
    assert len(codes) == 0 and len(labels) == 0
    codes, _ = _factorize_arrow_values(pa.array([None, None]), sort=False)
    assert len(set(codes.to_pylist())) == 1


def test_segment_accepts_multi_chunk_arrow_backed_pandas_columns():
    frame = pd.DataFrame(
        {
            "uid": ["u"] * 6,
            "datetime": pd.to_datetime([0, 10, 20, 5000, 5010, 5020], unit="s"),
            "lat": [0.0, 0.0, 0.0, 0.1, 0.1, 0.1],
            "lng": [0.0, 0.0, 0.0, 0.1, 0.1, 0.1],
        }
    )
    kwargs = {"method": "observation_gap", "gap_s": 900.0}
    want = segment(frame, **kwargs)["segment_id"].tolist()
    arrow_dtypes = {"lat": "double[pyarrow]", "lng": "double[pyarrow]", "datetime": pd.ArrowDtype(pa.timestamp("ms"))}
    chunked = pd.concat([frame.iloc[:3].astype(arrow_dtypes), frame.iloc[3:].astype(arrow_dtypes)], ignore_index=True)
    assert chunked["lat"].array._pa_array.num_chunks == 2
    assert segment(chunked, **kwargs)["segment_id"].tolist() == want == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_temporal_week_starts_a_segment_each_monday(backend):
    # Sun 2024-01-07, Mon 01-08, Wed 01-10, Sun 01-14, Mon 01-15
    frame = pd.DataFrame(
        {
            "uid": ["u"] * 5,
            "datetime": pd.to_datetime(
                ["2024-01-07 23:00", "2024-01-08 01:00", "2024-01-10 12:00", "2024-01-14 23:59", "2024-01-15 00:00"]
            ),
            "lat": [0.0] * 5,
            "lng": [0.0] * 5,
        }
    )
    result = segment(_to_backend(frame, backend), method="temporal", mode="week")
    ids = pd.Series(result["segment_id"] if backend == "pandas" else result["segment_id"].to_list()).tolist()
    assert ids == [0, 1, 1, 1, 2]
