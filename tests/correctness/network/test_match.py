from __future__ import annotations

import pyarrow as pa
import pytest
from fastmob.network import RoadNetwork, match_trajectory


def _network() -> RoadNetwork:
    nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
    edges = pa.table(
        {
            "from_node": [0, 1, 1, 2],
            "to_node": [1, 0, 2, 1],
            "weight_ds": [10, 10, 10, 10],
            "length_m": [111.0, 111.0, 111.0, 111.0],
        }
    )
    return RoadNetwork.build(edges, nodes)


def test_match_trajectory_returns_arrow_rows_in_input_order():
    matched = match_trajectory(
        pa.table(
            {
                "uid": ["a", "b", "a"],
                "datetime": [0, 0, 60],
                "lat": [0.0, 0.0, 0.0],
                "lng": [0.0001, 0.001, 0.0019],
            }
        ),
        network=_network(),
    )

    assert isinstance(matched, pa.Table)
    assert matched.num_rows == 3
    assert matched.column("match_status").to_pylist() == ["gap_start", "gap_start", "matched"]
    assert all(value is not None for value in matched.column("matched_edge_from").to_pylist())


def _traj(uid) -> pa.Table:
    return pa.table({"uid": uid, "datetime": [0, 30, 60], "lat": [0.0, 0.0, 0.0], "lng": [0.0001, 0.001, 0.0019]})


def test_match_trajectory_accepts_a_categorical_user_column():
    uid = pa.array(["b", "a", "b"])
    plain = match_trajectory(_traj(uid), network=_network())
    categorical = match_trajectory(_traj(uid.dictionary_encode()), network=_network())

    assert categorical.drop_columns(["uid"]).equals(plain.drop_columns(["uid"]))


def test_match_trajectory_columns_keep_their_types_when_nothing_matches():
    matched = match_trajectory(_traj(["a", "a", "a"]), network=_network(), candidate_radius_m=-1.0)

    assert matched.column("match_status").to_pylist() == ["unmatched"] * 3
    types = {name: str(matched.column(name).type) for name in matched.column_names[4:]}
    assert types == {
        "matched_edge_from": "int64",
        "matched_edge_to": "int64",
        "matched_fraction": "double",
        "matched_lat": "double",
        "matched_lng": "double",
        "distance_to_road_m": "double",
        "match_status": "string",
        "match_score": "double",
    }


@pytest.mark.parametrize(("option", "value"), [("max_candidates", -1), ("gps_sigma_m", 0.0)])
def test_match_trajectory_rejects_impossible_options(option, value):
    with pytest.raises(ValueError, match=option):
        match_trajectory(_traj(["a", "a", "a"]), network=_network(), **{option: value})


@pytest.mark.parametrize("centre", [(0.0, 0.0), (-17.0, 180.0), (89.9995, 10.0)])
def test_match_trajectory_picks_the_same_segments_for_many_fixes_as_for_one(centre):
    # One fix is compared with every segment; many fixes go through the spatial index.
    step = 0.0005
    cells = range(6)
    nodes = pa.table(
        {
            "node_idx": list(range(36)),
            "lat": [centre[0] + (row - 3) * step / 2 for row in cells for _ in cells],
            "lng": [(centre[1] + (column - 3) * step + 180.0) % 360.0 - 180.0 for _ in cells for column in cells],
        }
    )
    pairs = [(row * 6 + column, row * 6 + column + 1) for row in cells for column in range(5)]
    pairs += [(node, node + 6) for node in range(30)]
    pairs += [(to, start) for start, to in pairs]
    edges = pa.table(
        {
            "from_node": [start for start, _ in pairs],
            "to_node": [to for _, to in pairs],
            "weight_ds": [10] * len(pairs),
            "length_m": [50.0] * len(pairs),
        }
    )
    network = RoadNetwork.build(edges, nodes)
    # On nodes, between them and far from all of them; an hour apart, so each fix is matched on its own.
    offsets = [(row / 4, column / 3) for row in range(-6, 7, 2) for column in range(-8, 9, 3)] + [(-400.0, 400.0)]
    traj = pa.table(
        {
            "datetime": [3600 * number for number in range(len(offsets))],
            "lat": [min(centre[0] + north * step, 90.0) for north, _ in offsets],
            "lng": [(centre[1] + east * step + 180.0) % 360.0 - 180.0 for _, east in offsets],
        }
    )

    together = match_trajectory(traj, network=network)
    alone = pa.concat_tables(
        [match_trajectory(traj.slice(number, 1), network=network) for number in range(traj.num_rows)]
    )

    assert together.equals(alone)
    assert {"gap_start", "unmatched"} <= set(together.column("match_status").to_pylist())
