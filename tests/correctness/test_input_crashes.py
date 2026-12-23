"""Ordinary inputs that used to crash, or to panic inside Rust."""

from __future__ import annotations

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import preprocessing, privacy
from fastmob.core import Locations, Positionfixes, Staypoints, TrajDataFrame
from fastmob.measures import collective, individual
from fastmob.measures.fitting import fit_values_to_truncated_powerlaw
from fastmob.network import RoadNetwork, od_desire_lines

from tests.golden import snapshot

BACKENDS = ["pandas", "polars", "pyarrow"]


def _to_backend(df: pd.DataFrame, backend: str):
    if backend == "polars":
        return pl.from_pandas(df)
    if backend == "pyarrow":
        return pa.Table.from_pandas(df, preserve_index=False)
    return df


def _column(result, name: str) -> list:
    return nw.from_native(result, eager_only=True).get_column(name).to_list()


@pytest.mark.parametrize("backend", BACKENDS)
def test_weekly_modal_split_counts_weeks_from_monday(backend):
    triplegs = pd.DataFrame(
        {
            "uid": ["a"] * 3,
            # A Sunday, the Monday after it and the Sunday after that.
            "started_at": pd.to_datetime(["2020-01-05 23:00", "2020-01-06 00:00", "2020-01-12 23:00"]),
            "finished_at": pd.to_datetime(["2020-01-05 23:10", "2020-01-06 00:10", "2020-01-12 23:10"]),
            "mode": ["walk"] * 3,
        }
    )

    result = preprocessing.calculate_modal_split(_to_backend(triplegs, backend), freq="week")

    frame = nw.from_native(result, eager_only=True).sort("__freq_bucket__")
    weeks = [str(week)[:10] for week in frame.get_column("__freq_bucket__").to_list()]
    assert weeks == ["2019-12-30", "2020-01-06"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_flows_of_a_trajectory_without_a_user_column(backend):
    pytest.importorskip("geopandas")
    import geopandas as gpd
    from fastmob.tessellation.tilers import tiler
    from shapely.geometry import box

    area = gpd.GeoDataFrame(geometry=[box(-3.1, 39.95, -2.95, 40.1)], crs="EPSG:4326")
    tiles = tiler.create("squared", base_shape=area, meters=2000)
    one_user = snapshot._dwell().query("uid == 'u0'")

    without = TrajDataFrame(_to_backend(one_user.drop(columns="uid"), backend)).to_flowdataframe(tiles)
    with_uid = TrajDataFrame(_to_backend(one_user, backend)).to_flowdataframe(tiles)

    assert without.to_pandas().to_dict("records") == with_uid.to_pandas().to_dict("records")


@pytest.mark.parametrize("backend", BACKENDS)
def test_diversity_of_no_visits_without_a_user_column(backend):
    empty = snapshot._visits().drop(columns="uid").iloc[:0]

    assert _column(individual.diversity(_to_backend(empty, backend)), "diversity") == []


def _visits_of_identical_users(patterns: dict[str, str]) -> pd.DataFrame:
    start = pd.Timestamp("2020-01-01")
    return pd.DataFrame(
        [
            {"user_id": user, "location_id": location, "start_timestamp": start + pd.Timedelta(hours=hour)}
            for user, locations in patterns.items()
            for hour, location in enumerate(locations)
        ]
    )


@pytest.mark.parametrize("method", ["kmeans", "gmm"])
@pytest.mark.parametrize(
    ("patterns", "profiles"),
    [
        ({"a": "xyxy", "b": "xyxy", "c": "xyxy"}, ["regulars", "regulars", "regulars"]),
        ({"a": "xyxyzzz", "b": "xyxyzzz", "c": "xyzwvut"}, ["routiners", "routiners", "scouters"]),
    ],
)
def test_profiling_users_with_fewer_than_three_distinct_values(method, patterns, profiles):
    result = individual.exploration_profiling(
        _visits_of_identical_users(patterns), clustering_method=method, cold_start_strategy="none"
    )

    assert result["profile"].tolist() == profiles


@pytest.mark.parametrize("call", [individual.trajectory_entropy, individual.trajectory_predictability])
def test_entropy_without_a_location_column_says_so(call):
    with pytest.raises(ValueError, match="location id column is required"):
        call(snapshot._dwell().drop(columns="location_id"))


def _global_locations(ids: list, coordinates: list[tuple[float, float]]) -> Locations:
    lats, lngs = zip(*coordinates)
    return Locations(
        pd.DataFrame({"location_id": ids, "center_lat": lats, "center_lng": lngs}),
        scope="global",
        scheme="external",
    )


ATTACKS = [
    privacy.location_risk,
    privacy.location_sequence_risk,
    privacy.unique_location_risk,
    privacy.location_frequency_risk,
    privacy.location_probability_risk,
    privacy.location_proportion_risk,
    privacy.home_work_risk,
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("attack", ATTACKS)
def test_privacy_attacks_accept_location_ids_that_are_not_h3_cells(attack, backend):
    df = snapshot._dwell()
    names = sorted(df["location_id"].unique())
    centres = [snapshot._PLACES[int(name[1:])] for name in names]
    args = () if attack is privacy.home_work_risk else (2,)
    # Small integers are not H3 cells either; the result must not depend on what the ids look like.
    numbers = {name: number for number, name in enumerate(names)}

    with_text = attack(_to_backend(df, backend), *args, locations=_global_locations(names, centres))
    with_numbers = attack(
        _to_backend(df.assign(location_id=df["location_id"].map(numbers)), backend),
        *args,
        locations=_global_locations(list(numbers.values()), centres),
    )

    assert _column(with_text, "risk") == _column(with_numbers, "risk")
    assert len(_column(with_text, "risk")) == df["uid"].nunique()


def test_privacy_rejects_a_location_id_missing_from_the_catalogue():
    with pytest.raises(ValueError, match="absent from the global Locations"):
        privacy.location_risk(snapshot._dwell(), 2, locations=_global_locations(["p0"], [(40.0, -3.0)]))


def _network() -> RoadNetwork:
    nodes = pa.table({"node_idx": [0, 1, 2], "lat": [0.0, 0.0, 0.0], "lng": [0.0, 0.001, 0.002]})
    edges = pa.table({"from_node": [0, 1], "to_node": [1, 2], "weight_ds": [100, 100], "length_m": [111.0, 111.0]})
    return RoadNetwork.build(edges, nodes)


@pytest.mark.parametrize(
    "call",
    [
        lambda network: network.batch_distances([0], [3]),
        lambda network: network.batch_routes([7], [0]),
        lambda network: od_desire_lines(network, [0], [3], [1.0]),
    ],
)
def test_unknown_road_node_is_a_value_error(call):
    with pytest.raises(ValueError, match="node id"):
        call(_network())


@pytest.mark.parametrize("backend", BACKENDS)
def test_hierarchy_without_a_user_column(backend):
    one_user = snapshot._dwell().query("uid == 'u0'").reset_index(drop=True)

    def sizes(df):
        fixes = Positionfixes(_to_backend(df, backend))
        staypoints = fixes.generate_staypoints().create_activity_flag()
        triplegs = fixes.generate_triplegs(staypoints)
        trips = triplegs.generate_trips(staypoints)
        _, located = staypoints.generate_user_locations()
        return [len(table.df) for table in (staypoints, triplegs, trips, trips.generate_tours(located))]

    assert sizes(one_user.drop(columns="uid")) == sizes(one_user)


def test_stvd_of_pyarrow_input_matches_pandas():
    def stvd(backend):
        visits = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
        visits = visits[["uid", "lat", "lng", "started_at", "finished_at"]]
        locations, assigned = Staypoints(_to_backend(visits, backend)).generate_global_locations(h3_resolution=8)
        result = nw.from_native(collective.build_stvd(assigned, locations), eager_only=True)
        return result.sort("location_id", "time_bin").rows()

    assert stvd("pyarrow") == stvd("pandas")


def test_truncated_power_law_accepts_every_other_value_of_an_array():
    # A slice with a step is not contiguous in memory.
    values = np.random.default_rng(0).pareto(1.5, 400) + 1

    strided = fit_values_to_truncated_powerlaw(values[::2])

    for got, expected in zip(strided, fit_values_to_truncated_powerlaw(values[::2].copy())):
        np.testing.assert_array_equal(got, expected)
