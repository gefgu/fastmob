"""Recorded map-matching results on a small synthetic road graph.

The expected values in ``match_expected.json`` were produced by the pure-Python matcher that the Rust kernel
replaced, so these tests pin the kernel to the same results. Regenerate them only for an intended change, with
``python -m tests.correctness.network.test_match_golden``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from fastmob.network import RoadNetwork, match_trajectory

EXPECTED = Path(__file__).with_name("match_expected.json")
SIDE = 5
STEP = 0.001  # about 111 m
MATCH_COLUMNS = [
    "matched_edge_from",
    "matched_edge_to",
    "matched_fraction",
    "matched_lat",
    "matched_lng",
    "distance_to_road_m",
    "match_status",
    "match_score",
]


def _network() -> RoadNetwork:
    """A 5 x 5 grid with some one-way streets and a parallel edge, plus one segment cut off from it."""
    lat = [STEP * (node // SIDE) for node in range(SIDE * SIDE)]
    lng = [STEP * (node % SIDE) for node in range(SIDE * SIDE)]
    edges = []
    for node in range(SIDE * SIDE):
        row, column = node // SIDE, node % SIDE
        if column < SIDE - 1:  # streets along a row; row 2 only runs eastwards
            edges.append((node, node + 1, 111.0))
            if row != 2:
                edges.append((node + 1, node, 111.0))
        if row < SIDE - 1:
            edges.append((node, node + SIDE, 111.0))
            edges.append((node + SIDE, node, 111.0))
    edges.append((0, 1, 180.0))  # a slower parallel edge
    island = SIDE * SIDE  # two nodes with a street of their own, 1.1 km east of the grid
    lat += [0.0, 0.0]
    lng += [0.014, 0.015]
    edges += [(island, island + 1, 111.0), (island + 1, island, 111.0)]
    return RoadNetwork.build(
        pa.table(
            {
                "from_node": [e[0] for e in edges],
                "to_node": [e[1] for e in edges],
                "weight_ds": [int(e[2]) for e in edges],
                "length_m": [e[2] for e in edges],
            }
        ),
        pa.table({"node_idx": range(len(lat)), "lat": lat, "lng": lng}),
    )


def _hand_made() -> list[tuple[str, float | None, float | None, float | None]]:
    """``(uid, lat, lng, seconds)`` rows covering each way a sequence can continue, restart or stay unmatched."""
    s = STEP
    nan = float("nan")
    users = {
        "walk": [(0.0001 * s, 0.3 * s * i, 30.0 * i) for i in range(12)],
        "holes": [
            (s, 0.1 * s, 0.0),
            (s, 0.6 * s, 20.0),
            (30 * s, 30 * s, 40.0),  # far from every road
            (s, 1.6 * s, 60.0),
            (nan, 2.1 * s, 80.0),
            (s, 2.6 * s, 100.0),
            (s, None, 120.0),
            (s, 3.4 * s, 140.0),
            (s, 3.9 * s, 5000.0),  # after a long gap
            (1.4 * s, 4 * s, 5030.0),
        ],
        "breaks": [
            (2 * s, 0.2 * s, 100.0),
            (2 * s, 0.9 * s, 100.0),  # same time
            (2 * s, 1.5 * s, 50.0),  # time goes backwards
            (2 * s, 2.4 * s, 80.0),
            (2 * s, 0.4 * s, 110.0),  # the street is one-way: the way back goes round the block
            (0.0, 14.5 * s, 140.0),  # the island: no route
            (0.0, 14.8 * s, 170.0),
            (4 * s, 4 * s, 171.0),  # too fast to be real
            (4 * s, 3.2 * s, 230.0),
        ],
        "no_time": [(3 * s, 0.5 * s, 0.0), (3 * s, 1.5 * s, None), (3 * s, 2.5 * s, 60.0), (3 * s, 3.5 * s, 90.0)],
        "one": [(2.5 * s, 2.0 * s, 0.0)],
    }
    rows = []
    for step in range(max(len(points) for points in users.values())):  # interleave the users
        rows.extend((uid, *points[step]) for uid, points in users.items() if step < len(points))
    return rows


def _noisy() -> list[tuple[str, float | None, float | None, float | None]]:
    """Six users wandering over the grid with GPS noise, so that candidates compete."""
    rng = np.random.default_rng(5)
    rows = []
    for user in range(6):
        position = rng.uniform(0, (SIDE - 1) * STEP, size=2)
        time = 0.0
        for _ in range(40):
            position = np.clip(position + rng.normal(0, 0.6 * STEP, size=2), -0.3 * STEP, 4.3 * STEP)
            time += float(rng.choice([1.0, 10.0, 45.0, 400.0]))
            noisy = position + rng.normal(0, 0.15 * STEP, size=2)
            rows.append((f"n{user}", round(float(noisy[0]), 7), round(float(noisy[1]), 7), time))
    order = rng.permutation(len(rows))
    return [rows[i] for i in sorted(order, key=lambda i: rows[i][3])]


def _table(rows, *, timestamps: bool) -> pa.Table:
    uid, lat, lng, seconds = (list(column) for column in zip(*rows))
    if timestamps:
        start = 1_704_067_200  # 2024-01-01 00:00 UTC
        microseconds = pa.array([None if t is None else int((start + t) * 1e6) for t in seconds], pa.int64())
        times = microseconds.cast(pa.timestamp("us"))
    else:
        times = pa.array(seconds, pa.float64())
    return pa.table({"uid": uid, "datetime": times, "lat": lat, "lng": lng})


def _cases() -> dict[str, tuple[pa.Table, dict]]:
    hand, noisy = _hand_made(), _noisy()
    return {
        "hand_timestamps": (_table(hand, timestamps=True), {}),
        "hand_seconds": (_table(hand, timestamps=False), {}),
        "hand_strict": (_table(hand, timestamps=True), {"gap_seconds": 25.0, "max_transition_speed_kmh": 20.0}),
        "hand_single_user": (_table(hand, timestamps=True).drop_columns(["uid"]), {}),
        "noisy_default": (_table(noisy, timestamps=True), {}),
        "noisy_wide": (_table(noisy, timestamps=False), {"candidate_radius_m": 200.0, "max_candidates": 3}),
        "noisy_vague": (_table(noisy, timestamps=True), {"gps_sigma_m": 60.0, "max_transition_speed_kmh": 40.0}),
        "no_candidates": (_table(noisy[:20], timestamps=True), {"max_candidates": 0}),
    }


def _run(table: pa.Table, options: dict) -> dict[str, list]:
    matched = match_trajectory(table, network=_network(), **options)
    assert matched.column_names == table.column_names + MATCH_COLUMNS
    assert matched.select(table.column_names).to_pylist().__repr__() == table.to_pylist().__repr__()
    return {name: matched.column(name).to_pylist() for name in MATCH_COLUMNS}


@pytest.mark.parametrize("name", list(_cases()))
def test_matches_recorded_results(name):
    expected = json.loads(EXPECTED.read_text())[name]
    actual = _run(*_cases()[name])

    for column in MATCH_COLUMNS:
        if column in ("matched_edge_from", "matched_edge_to", "match_status"):
            assert actual[column] == expected[column], column
        else:
            assert [v is None for v in actual[column]] == [v is None for v in expected[column]], column
            assert actual[column] == pytest.approx(expected[column], rel=1e-12, abs=1e-12), column


def test_recorded_results_exercise_every_status():
    expected = json.loads(EXPECTED.read_text())
    statuses = {status for case in expected.values() for status in case["match_status"]}

    assert statuses == {"matched", "gap_start", "unmatched"}


if __name__ == "__main__":
    EXPECTED.write_text(json.dumps({name: _run(*case) for name, case in _cases().items()}) + "\n")
