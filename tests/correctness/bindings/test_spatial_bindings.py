"""Road snapping, H3 polygon filling and next-location handles of `fastmob._core`."""

from __future__ import annotations

import pyarrow as pa
import pytest
from fastmob import _core


def _network():
    """Two nodes 1,112 m apart on the equator, joined by one road."""
    return _core.RoadNetworkHandle(
        pa.array([0, 1], pa.int64()),
        pa.array([1, 0], pa.int64()),
        pa.array([600, 600], pa.int64()),
        pa.array([1112.0, 1112.0]),
        pa.array([0.0, 0.0]),
        pa.array([0.0, 0.01]),
    )


def test_points_snap_to_the_nearest_node_within_reach() -> None:
    latitudes, longitudes = pa.array([0.0, 0.001, 1.0]), pa.array([0.009, 0.0, 0.0])

    nodes, distances = _network().batch_nearest_nodes(latitudes, longitudes, 200.0)

    nodes, distances = pa.array(nodes).to_pylist(), pa.array(distances).to_pylist()
    assert nodes[:2] == [1, 0] and nodes[2] not in (0, 1)  # too far from any node
    assert distances[:2] == pytest.approx([111.195, 111.195], rel=1e-3)
    with pytest.raises(ValueError, match="same length"):
        _network().batch_nearest_nodes(latitudes, longitudes[:2], 200.0)


def _square(size: float) -> list[tuple[float, float]]:
    """A closed ring of ``(lng, lat)`` pairs around the origin."""
    return [(-size, -size), (size, -size), (size, size), (-size, size), (-size, -size)]


def test_a_hole_in_a_polygon_is_left_empty() -> None:
    full = set(_core.h3_polygons_to_cells([[_square(0.05)]], 7))
    holed = set(_core.h3_polygons_to_cells([[_square(0.05), _square(0.02)]], 7))
    hole = set(_core.h3_polygons_to_cells([[_square(0.02)]], 7))

    assert holed < full
    assert full - holed <= hole


@pytest.mark.parametrize(
    ("rings", "message"),
    [
        ([], "exterior ring"),
        ([_square(0.05)[:3]], "exterior ring must have at least four"),
        ([_square(0.05), _square(0.02)[:3]], "interior ring must have at least four"),
    ],
)
def test_malformed_polygons_are_refused(rings, message) -> None:
    with pytest.raises(ValueError, match=message):
        _core.h3_polygons_to_cells([rings], 7)


def test_next_location_models_predict_the_most_frequent_follower() -> None:
    # One user alternating between 0 and 1, another always at 2.
    codes = pa.array([0, 1, 0, 1, 2, 2], pa.uint32())
    models = _core.NextLocationModels(codes, pa.array(range(6), pa.uint64()), pa.array([4, 6], pa.uint64()))

    assert len(models) == 2
    predicted, probabilities, starts, ends = models.predict_batch(
        pa.array([0, 2], pa.uint32()), pa.array([0, 1], pa.uint64()), pa.array([1, 2], pa.uint64())
    )
    assert pa.array(predicted).to_pylist() == [1, 2]
    assert pa.array(probabilities).to_pylist() == [1.0, 1.0]
    assert (pa.array(starts).to_pylist(), pa.array(ends).to_pylist()) == ([0, 1], [1, 2])
