"""The trajectory kernels of `fastmob._core`, including the variants the package does not call.

Each operation has a variant for rows grouped by user (``ranges``) and one that reaches the
rows through ``sorted_indices``; some also take plain lists. All must give the answer worked
out by hand for two small users.
"""

from __future__ import annotations

import pyarrow as pa
import pytest
from fastmob import _core

# Two users of three rows. The first jumps about 1,100 km in a minute and back; the second stands still.
LATS = [0.0, 10.0, 0.001, 5.0, 5.0, 5.0]
LNGS = [0.0] * 6
TIMES_S = [0.0, 60.0, 120.0, 0.0, 600.0, 1200.0]
RANGES = [(0, 3), (3, 6)]

# The same rows, shuffled; ``INDICES`` reads them back in the order above.
ORDER = [3, 1, 0, 5, 4, 2]
INDICES = [ORDER.index(row) for row in range(6)]


def _floats(values) -> pa.Array:
    return pa.array(values, pa.float64())


def _grouped(times=TIMES_S, scale=1.0):
    return _floats(LATS), _floats(LNGS), _floats([time * scale for time in times])


def _shuffled():
    """Shuffled columns with timestamps in milliseconds, then ``sorted_indices`` and ``ends``."""
    return (
        _floats([LATS[row] for row in ORDER]),
        _floats([LNGS[row] for row in ORDER]),
        pa.array([int(TIMES_S[row] * 1000) for row in ORDER], pa.int64()),
        pa.array(INDICES, pa.uint64()),
        pa.array([3, 6], pa.uint64()),
    )


def _in_place():
    """The grouped columns with timestamps in milliseconds, no ``sorted_indices``, then ``ends``."""
    latitudes, longitudes, _ = _grouped()
    times_ms = pa.array([int(time * 1000) for time in TIMES_S], pa.int64())
    return latitudes, longitudes, times_ms, None, pa.array([3, 6], pa.uint64())


def _values(result) -> list:
    return pa.array(result).to_pylist()


def _as_shuffled(mask: list) -> list:
    """A mask over the grouped rows, in the order of the shuffled ones."""
    return [mask[row] for row in ORDER]


def test_speed_filter() -> None:
    kept = [True, False, True, True, True, True]
    config = _core.FilterConfig(max_speed_kmh=500.0)

    assert _core.filter_trajectory(LATS, LNGS, TIMES_S, RANGES, config) == kept
    assert _values(_core.filter_trajectory_presorted(*_grouped(), RANGES, config)) == kept
    assert _values(_core.filter_trajectory_indexed(*_shuffled(), config)) == _as_shuffled(kept)
    assert _values(_core.filter_trajectory_indexed(*_in_place(), config)) == kept


def test_speed_filter_settings_can_be_read_and_changed() -> None:
    config = _core.FilterConfig(500.0, False, 5.0, 6, 0.25)
    assert (config.max_speed_kmh, config.include_loops, config.speed_kmh, config.max_loop, config.ratio_max) == (
        500.0,
        False,
        5.0,
        6,
        0.25,
    )

    config.max_speed_kmh, config.include_loops, config.speed_kmh = 1e9, True, 7.0
    config.max_loop, config.ratio_max = 2, 0.5

    assert (config.max_speed_kmh, config.include_loops, config.speed_kmh, config.max_loop, config.ratio_max) == (
        1e9,
        True,
        7.0,
        2,
        0.5,
    )
    config.include_loops = False
    assert _core.filter_trajectory(LATS, LNGS, TIMES_S, RANGES, config) == [True] * 6


@pytest.mark.parametrize(
    ("method", "kept"),
    [
        # "greedy" compares with the row just before, so the return from the jump is rejected too.
        ("greedy", [True, False, False, True, True, True]),
        ("smart_greedy", [True, False, True, True, True, True]),
    ],
)
def test_outliers(method, kept) -> None:
    config = _core.OutlierConfig(method=method, max_speed_kmh=500.0)

    assert _values(_core.outlier_trajectory_presorted(*_grouped(), RANGES, config)) == kept
    assert _values(_core.outlier_trajectory_indexed(*_shuffled(), config)) == _as_shuffled(kept)
    assert _values(_core.outlier_trajectory_indexed(*_in_place(), config)) == kept

    config.max_speed_kmh = 1e9
    assert _values(_core.outlier_trajectory_presorted(*_grouped(), RANGES, config)) == [True] * 6


def test_outlier_settings_can_be_read_and_changed() -> None:
    config = _core.OutlierConfig()
    assert (config.window_size, config.n_sigma, config.max_speed_kmh, config.min_seg_size) == (5, 3.0, 100.0, 1)

    config.window_size, config.n_sigma, config.max_speed_kmh, config.min_seg_size = 7, 2.0, 50.0, 3

    assert (config.window_size, config.n_sigma, config.max_speed_kmh, config.min_seg_size) == (7, 2.0, 50.0, 3)
    with pytest.raises(ValueError, match="median"):
        _core.OutlierConfig(method="median")


def test_simplification() -> None:
    # A point is kept once it is 100 km from the last kept one; each user's ends are kept.
    kept = [True, True, True, True, False, True]
    config = _core.SimplifyConfig(method="min_distance", min_distance_km=100.0)

    assert _values(_core.simplify_trajectory_presorted(*_grouped(), RANGES, config)) == kept
    assert _values(_core.simplify_trajectory_indexed(*_shuffled(), config)) == _as_shuffled(kept)
    assert _values(_core.simplify_trajectory_indexed(*_in_place(), config)) == kept


def test_simplification_settings_can_be_read_and_changed() -> None:
    config = _core.SimplifyConfig()
    assert (config.epsilon_km, config.min_distance_km, config.min_time_delta_s) == (0.001, 0.01, 60.0)

    config.epsilon_km, config.min_distance_km, config.min_time_delta_s = 1.0, 2.0, 3.0

    assert (config.epsilon_km, config.min_distance_km, config.min_time_delta_s) == (1.0, 2.0, 3.0)
    with pytest.raises(ValueError, match="visvalingam"):
        _core.SimplifyConfig(method="visvalingam")


def test_compression() -> None:
    # One group per run of points within 1 km of its first; the second user never moves.
    assert _core.compress_trajectory_batch(LATS, LNGS, RANGES, 1.0) == [(0, 1), (1, 2), (2, 3), (3, 6)]
    latitudes, longitudes, _ = _grouped()

    grouped = _core.compress_trajectory_representatives_presorted(latitudes, longitudes, RANGES, 1.0)
    latitudes, longitudes, _, indices, ends = _shuffled()
    indexed = _core.compress_trajectory_representatives_indexed(latitudes, longitudes, indices, ends, 1.0)

    assert _values(grouped[0]) == [0, 1, 2, 3]
    assert _values(indexed[0]) == [ORDER.index(row) for row in [0, 1, 2, 3]]
    in_place = _core.compress_trajectory_representatives_indexed(*_grouped()[:2], None, _in_place()[4], 1.0)
    assert _values(in_place[0]) == [0, 1, 2, 3]
    for result in (grouped, indexed, in_place):
        assert _values(result[1]) == [0.0, 10.0, 0.001, 5.0]
        assert _values(result[2]) == [0.0] * 4


def test_stay_locations() -> None:
    settings = (1.0, 15.0, 1e12, float("inf"), True)  # radius km, minimum minutes, gap, speed, include last

    grouped = _core.detect_stay_locations_batch_presorted(*_grouped(), RANGES, *settings)
    indexed = _core.detect_stay_locations_batch_indexed(*_shuffled(), *settings)

    in_place = _core.detect_stay_locations_batch_indexed(*_in_place(), *settings)

    # Only the second user stays: 20 minutes at latitude 5.
    for result, seconds in ((grouped, 1), (indexed, 1000), (in_place, 1000)):
        assert _values(result[0]) == [5.0]
        assert _values(result[1]) == [0.0]
        assert [_stamp(result[2]), _stamp(result[3])] == [0.0, 1200.0 * seconds]
        assert result[4].tolist() == [1]


def _stamp(column) -> float:
    values = pa.array(column)
    values = values.cast(pa.int64()) if pa.types.is_timestamp(values.type) else values
    return float(values[0].as_py())


def test_segmentation_by_gap() -> None:
    config = _core.SegmentConfig(method="observation_gap", gap_s=300.0)
    latitudes, longitudes, _ = _grouped()
    times_ms = pa.array([int(time * 1000) for time in TIMES_S], pa.int64())
    ends = pa.array([3, 6], pa.uint64())
    # The first user's rows are a minute apart, the second's ten.
    segments = [0, 0, 0, 0, 1, 2]

    grouped = _values(_core.segment_trajectory_presorted(latitudes, longitudes, times_ms, ends, config))
    indexed = _values(_core.segment_trajectory_indexed(*_shuffled(), config))

    assert grouped == segments
    assert indexed == _as_shuffled(segments)


def test_segmentation_buckets_start_new_segments() -> None:
    config = _core.SegmentConfig(method="value_change")
    latitudes, longitudes, _ = _grouped()
    times_ms = pa.array([int(time * 1000) for time in TIMES_S], pa.int64())
    ends = pa.array([3, 6], pa.uint64())
    buckets = pa.array([1, 1, 2, 7, 7, 7], pa.int64())

    result = _core.segment_trajectory_presorted(latitudes, longitudes, times_ms, ends, config, buckets)

    assert _values(result) == [0, 0, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="one value per row"):
        _core.segment_trajectory_presorted(latitudes, longitudes, times_ms, ends, config, buckets[:2])
    with pytest.raises(ValueError, match="final group end"):
        _core.segment_trajectory_presorted(latitudes, longitudes, times_ms, ends[:1], config)


def test_segmentation_settings_can_be_read_and_changed() -> None:
    config = _core.SegmentConfig()
    names = [
        "min_angle_deg",
        "angle_min_speed_kmh",
        "gap_s",
        "speed_min_kmh",
        "speed_max_kmh",
        "duration_s",
        "stop_radius_km",
        "stop_minutes_for_a_stop",
        "stop_no_data_for_minutes",
        "stop_min_speed_kmh",
    ]
    defaults = [45.0, 0.0, 3600.0, 0.0, float("inf"), 300.0, 0.2, 20.0, 1e12, float("inf")]
    assert [getattr(config, name) for name in names] == defaults

    for value, name in enumerate(names):
        setattr(config, name, float(value))

    assert [getattr(config, name) for name in names] == [float(value) for value in range(len(names))]
    with pytest.raises(ValueError, match="hourly"):
        _core.SegmentConfig(method="hourly")
