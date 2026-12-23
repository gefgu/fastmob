"""Correctness checks for trusted sorted spatial fast paths."""

from __future__ import annotations

import inspect
import warnings
from importlib import import_module

import narwhals as nw
import numpy as np
import pytest

SPATIAL_FUNCTIONS = (
    "distance_straight_line",
    "frequency_rank",
    "home_location",
    "individual_mobility_network",
    "k_radius_of_gyration",
    "location_frequency",
    "max_distance_from_home",
    "maximum_distance",
    "number_of_locations",
    "number_of_visits",
    "recency_rank",
    "waiting_times",
)

AUTO_DISPATCH_FUNCTIONS = ("jump_lengths", "radius_of_gyration")


def _tiny_unsorted_df():
    pd = pytest.importorskip("pandas")
    return pd.DataFrame(
        {
            "uid": ["b", "a", "a", "c", "b", "a"],
            "datetime": pd.to_datetime(
                [
                    "2020-01-01 01:00:00",
                    "2020-01-01 03:00:00",
                    "2020-01-01 01:00:00",
                    "2020-01-01 02:00:00",
                    "2020-01-01 02:00:00",
                    "2020-01-01 02:00:00",
                ],
                utc=True,
            ),
            "lat": [10.0, 0.0, 0.0, 5.0, 10.0, 0.0],
            "lng": [0.0, 3.0, 0.0, 5.0, 2.0, 1.0],
        }
    )


def _sorted_df(df):
    return (
        df.assign(__row_order=np.arange(len(df)))
        .sort_values(["uid", "datetime", "__row_order"], kind="mergesort")
        .drop(columns=["__row_order"])
    )


def _metric_kwargs(name: str) -> dict:
    if name in {"jump_lengths", "waiting_times"}:
        return {"merge": False}
    if name == "k_radius_of_gyration":
        return {"k": 2}
    return {}


def _to_pandas(result):
    if hasattr(result, "to_pandas"):
        return result.to_pandas()
    return result


def _assert_frames_equivalent(left, right):
    left = _to_pandas(left).sort_values(left.columns[0]).reset_index(drop=True)
    right = _to_pandas(right).sort_values(right.columns[0]).reset_index(drop=True)
    assert list(left.columns) == list(right.columns)
    assert left[left.columns[0]].tolist() == right[right.columns[0]].tolist()

    for column in left.columns[1:]:
        for left_value, right_value in zip(left[column], right[column]):
            if isinstance(left_value, (list, tuple, np.ndarray)):
                np.testing.assert_allclose(
                    np.asarray(left_value, dtype=float),
                    np.asarray(right_value, dtype=float),
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                )
            else:
                np.testing.assert_allclose(
                    float(left_value),
                    float(right_value),
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                )


@pytest.mark.parametrize("name", SPATIAL_FUNCTIONS)
def test_sorted_spatial_fast_path_matches_default_pandas(name):
    module = __import__(f"fastmob.measures.individual.{name}", fromlist=[name])
    metric = getattr(module, name)
    raw = _tiny_unsorted_df()
    sorted_input = _sorted_df(raw)
    kwargs = _metric_kwargs(name)

    default_result = metric(raw, **kwargs)
    sorted_result = metric(sorted_input, **kwargs)

    _assert_frames_equivalent(default_result, sorted_result)


@pytest.mark.parametrize("name", SPATIAL_FUNCTIONS)
def test_spatial_metric_has_no_presorted_keyword(name):
    module = __import__(f"fastmob.measures.individual.{name}", fromlist=[name])
    metric = getattr(module, name)
    assert "presorted" not in inspect.signature(metric).parameters


@pytest.mark.parametrize("name", AUTO_DISPATCH_FUNCTIONS)
def test_auto_dispatch_matches_between_sorted_and_unsorted_input(name):
    module = __import__(f"fastmob.measures.individual.{name}", fromlist=[name])
    metric = getattr(module, name)
    raw = _tiny_unsorted_df()
    kwargs = _metric_kwargs(name)

    _assert_frames_equivalent(metric(raw, **kwargs), metric(_sorted_df(raw), **kwargs))


@pytest.mark.parametrize("name", AUTO_DISPATCH_FUNCTIONS)
def test_auto_dispatch_takes_the_contiguous_path_only_when_it_may(name, monkeypatch):
    """Matching numbers alone cannot tell the two kernels apart -- watch which one gives the result."""
    pd = pytest.importorskip("pandas")
    module = __import__(f"fastmob.measures.individual.{name}", fromlist=[name])
    metric = getattr(module, name)
    kwargs = _metric_kwargs(name)

    taken = []
    # Jump lengths fall back to an index; the radius ignores time order and falls back to a code per row.
    fallback = f"{name}_indexed" if name == "jump_lengths" else f"{name}_grouped"
    for kernel in (f"{name}_try_presorted", fallback):
        original = getattr(module, kernel)

        def spy(*args, _kernel=kernel, _original=original, **kw):
            result = _original(*args, **kw)
            if result is not None:  # a ``*_try_presorted`` kernel returns None for rows it cannot read in place
                taken.append(_kernel)
            return result

        monkeypatch.setattr(module, kernel, spy)

    raw = _tiny_unsorted_df()
    sorted_input = _sorted_df(raw)

    metric(raw, **kwargs)
    assert taken == [fallback]

    taken.clear()
    metric(sorted_input, **kwargs)
    assert taken == [f"{name}_try_presorted"]

    # A NaN coordinate must fall back: the contiguous kernels have no per-row
    # validity test, so they would fold the NaN into a whole user's result.
    taken.clear()
    with_nan = sorted_input.copy()
    with_nan.loc[with_nan.index[0], "lat"] = np.nan
    metric(with_nan, **kwargs)
    assert taken == [fallback]

    # Grouped by user but not in time order, which only matters to jump lengths.
    taken.clear()
    metric(sorted_input.iloc[[1, 0, 2, 3, 4, 5]], **kwargs)
    assert taken == ([fallback] if name == "jump_lengths" else [f"{name}_try_presorted"])

    # Grouped by user but with one user's rows split in two runs.
    taken.clear()
    split_runs = pd.concat([sorted_input, sorted_input.iloc[:1]], ignore_index=True)
    metric(split_runs, **kwargs)
    assert taken == [fallback]


def test_sorted_waiting_times_and_jump_lengths_merge_match_default_single_user():
    pd = pytest.importorskip("pandas")
    from fastmob.measures.individual.jump_lengths import jump_lengths
    from fastmob.measures.individual.waiting_times import waiting_times

    raw = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                ["2020-01-01 03:00:00", "2020-01-01 01:00:00", "2020-01-01 02:00:00"],
                utc=True,
            ),
            "lat": [0.0, 0.0, 0.0],
            "lng": [3.0, 0.0, 1.0],
        }
    )
    sorted_input = raw.sort_values("datetime", kind="mergesort")

    np.testing.assert_allclose(
        jump_lengths(sorted_input, merge=True),
        jump_lengths(raw, merge=True),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        waiting_times(sorted_input, merge=True),
        waiting_times(raw, merge=True),
        rtol=1e-10,
        atol=1e-10,
    )


def test_auto_dispatch_radius_of_gyration_filters_invalid_users_either_way():
    pd = pytest.importorskip("pandas")
    from fastmob.measures.individual.radius_of_gyration import radius_of_gyration

    raw = pd.DataFrame(
        {
            "uid": ["a", "a", "b"],
            "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"], utc=True),
            "lat": [np.nan, np.nan, 0.0],
            "lng": [np.nan, np.nan, 0.0],
        }
    )
    # The contiguous kernel cannot filter users whose every coordinate is
    # invalid, so auto-dispatch has to keep this frame on the indexed path; a
    # caller who cleans the frame first gets the fast path and the same answer.
    sorted_input = _sorted_df(raw.dropna(subset=["lat", "lng"]))

    default_result = radius_of_gyration(raw)
    sorted_result = radius_of_gyration(sorted_input)

    _assert_frames_equivalent(default_result, sorted_result)


def test_sorted_spatial_fast_path_polars_smoke():
    pl = pytest.importorskip("polars")
    from fastmob.measures.individual.distance_straight_line import distance_straight_line

    raw = _tiny_unsorted_df()
    sorted_input = pl.from_pandas(_sorted_df(raw))
    result = distance_straight_line(sorted_input)

    assert result.height == 3
    assert "distance_straight_line" in result.columns


@pytest.mark.parametrize("name", ["distance_straight_line", "jump_lengths", "maximum_distance", "radius_of_gyration"])
@pytest.mark.parametrize("disorder", ["none", "time", "coordinate"])
def test_try_presorted_kernels_agree_with_the_indexed_ones_on_long_users(name, disorder):
    """Users longer than a kernel's block and piece sizes give the same values read in place or through an index."""
    pd = pytest.importorskip("pandas")
    metric = getattr(__import__(f"fastmob.measures.individual.{name}", fromlist=[name]), name)
    lengths = [1, 1025, 70_000, 2]
    rows = sum(lengths)
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "uid": np.repeat(np.arange(len(lengths)), lengths),
            "datetime": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(rows), unit="s"),
            "lat": 40.0 + rng.normal(0.0, 0.01, rows).cumsum() / 100,
            "lng": 116.0 + rng.normal(0.0, 0.01, rows).cumsum() / 100,
        }
    )
    if disorder == "time":
        frame.iloc[[66_000, 66_001]] = frame.iloc[[66_001, 66_000]].to_numpy()
    elif disorder == "coordinate":
        frame.loc[66_000, "lat"] = np.nan
    # Interleaved users force the indexed kernel, which keeps each user's rows in this order or sorts them by time.
    interleaved = frame.iloc[np.argsort(frame.groupby("uid").cumcount().to_numpy(), kind="stable")]

    in_place, indexed = metric(frame), metric(interleaved)

    for left, right in zip(in_place[in_place.columns[1]], indexed.sort_values("uid")[indexed.columns[1]]):
        np.testing.assert_allclose(
            np.asarray(left, dtype=float),
            np.asarray(right, dtype=float),
            # NumKong (in place) and `geo` (indexed) differ by a few nanometres on jumps of metres.
            rtol=1e-8,
            atol=1e-11,
            equal_nan=True,
        )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_mean_square_displacement_reads_sorted_rows_in_place(monkeypatch, backend, unit):
    """In place and through an index give the same value, in every time unit and with rows without a position."""
    pd = pytest.importorskip("pandas")
    module = import_module("fastmob.measures.collective.mean_square_displacement")
    function = module.mean_square_displacement
    taken = []
    for kernel in ("mean_square_displacement_try_presorted", "mean_square_displacement_indexed"):
        original = getattr(module, kernel)

        def spy(*args, _kernel=kernel, _original=original):
            result = _original(*args)
            if result is not None:
                taken.append(_kernel)
            return result

        monkeypatch.setattr(module, kernel, spy)

    rng = np.random.default_rng(5)
    users = np.repeat(np.arange(30), 40)
    # Gaps of up to 20 minutes around an epoch before 1970, on fractions of a second where the unit has them.
    seconds = np.concatenate([np.sort(rng.uniform(-20_000, 20_000, 40)) for _ in range(30)])
    frame = pd.DataFrame(
        {
            "uid": users,
            "datetime": pd.Series(pd.to_datetime(seconds, unit="s")).astype(f"datetime64[{unit}]"),
            "lat": np.where(rng.random(len(users)) < 0.1, np.nan, rng.normal(40.0, 1.0, len(users))),
            "lng": rng.normal(116.0, 1.0, len(users)),
        }
    )
    shuffled = frame.sample(frac=1.0, random_state=1)
    if backend == "polars":
        pl = pytest.importorskip("polars")
        if unit == "s":
            pytest.skip("Polars has no second datetimes")
        frame, shuffled = pl.from_pandas(frame, nan_to_null=False), pl.from_pandas(shuffled, nan_to_null=False)

    in_place = function(frame, hours=2)
    indexed = function(shuffled, hours=2)

    assert taken == ["mean_square_displacement_try_presorted", "mean_square_displacement_indexed"]
    assert in_place == pytest.approx(indexed, rel=1e-9)
    assert in_place > 0


@pytest.mark.parametrize("name", ["random_entropy", "uncorrelated_entropy"])
def test_entropies_read_grouped_rows_in_place(monkeypatch, name):
    """In place and through an index give the same value, with repeated places and rows without a position."""
    pd = pytest.importorskip("pandas")
    module = import_module(f"fastmob.measures.individual.{name}")
    prefix = "number_of_locations" if name == "random_entropy" else name
    taken = []
    for kernel in (f"{prefix}_presorted", f"{prefix}_indexed"):
        original = getattr(module, kernel)

        def spy(*args, _kernel=kernel, _original=original):
            taken.append(_kernel)
            return _original(*args)

        monkeypatch.setattr(module, kernel, spy)

    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "uid": np.repeat(["a", "b", "c"], [1, 50, 400]),
            "datetime": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(451), unit="s"),
            "lat": rng.integers(0, 4, 451).astype(float),
            "lng": rng.integers(0, 3, 451).astype(float),
        }
    )
    metric = getattr(module, name)

    grouped = metric(frame)
    interleaved = metric(frame.iloc[np.argsort(frame.groupby("uid").cumcount().to_numpy(), kind="stable")])

    assert taken == [f"{prefix}_presorted", f"{prefix}_indexed"]
    _assert_frames_equivalent(grouped, interleaved)


@pytest.mark.parametrize("kind", ["string", "large_string"])
@pytest.mark.parametrize("values", [[], ["a"], ["a", "a", "ab", "b", "b", "", "", "é", "e"], ["x", "y", "x"]])
def test_string_uid_runs_match_arrow(kind, values):
    """The Rust scan of a string column finds the runs Arrow finds, also in a slice of one."""
    pa = pytest.importorskip("pyarrow")
    pc = pytest.importorskip("pyarrow.compute")
    from fastmob._core import value_run_boundaries, value_run_boundaries_try_presorted

    for array in (pa.array(values, type=kind), pa.array(["z", *values, "z"], type=kind).slice(1, len(values))):
        encoded = pc.run_end_encode(array)
        starts, ends = value_run_boundaries(array)
        grouped = value_run_boundaries_try_presorted(array)[2]

        assert pa.array(ends).to_pylist() == encoded.run_ends.to_pylist()
        assert array.take(pa.array(starts)).to_pylist() == encoded.values.to_pylist()
        assert grouped == (len(set(encoded.values.to_pylist())) == len(encoded.values))


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("uids", [["b", None, "b", "a", None, "a", "c"], [7, 1, 7, 2, 1, 2, 3], None])
def test_interleaved_rows_give_each_user_the_values_of_their_own_rows(backend, uids):
    """Rows of several users in any order, with null uids, missing positions and a user without any."""
    pd = pytest.importorskip("pandas")
    from fastmob import number_of_visits, radius_of_gyration

    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2020-01-01", periods=7, freq="h"),
            "lat": [1.0, 2.0, 3.0, np.nan, 5.0, 4.0, np.nan],
            "lng": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        }
    )
    if uids is not None:
        frame.insert(0, "uid", uids)
    if backend != "pandas":
        lib = pytest.importorskip(backend)
        convert = lib.from_pandas if backend == "polars" else lib.Table.from_pandas
    else:

        def convert(value):
            return value

    # One frame per user, in order of first appearance (pandas cannot group by a null object key with ``sort=False``).
    keys = [None] * 7 if uids is None else uids
    groups = [frame[[other == key for other in keys]] for key in dict.fromkeys(keys)]
    for metric in (number_of_visits, radius_of_gyration):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = nw.from_native(metric(convert(frame)), eager_only=True)
            alone = [
                nw.from_native(metric(convert(rows.reset_index(drop=True))), eager_only=True)
                for rows in groups
                # A user without any position is in the visit counts but not in the radii.
                if metric is number_of_visits or rows["lat"].notna().any()
            ]
        column = metric.__name__
        assert result[column].to_list() == pytest.approx([one[column][0] for one in alone])
