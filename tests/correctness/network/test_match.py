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
