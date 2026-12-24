"""NaN and null inputs across the public functions that hand columns to Rust.

NaN reaches the kernels as a value on every backend. Each function then has its own rule for it: skip the row like a
missing one, or refuse the input.
"""

from __future__ import annotations

import fastmob
import numpy as np
import pandas as pd
import pytest
from fastmob import models, network, preprocessing
from fastmob.core import Locations, Positionfixes
from fastmob.measures import evaluation, fitting, individual

pl = pytest.importorskip("polars", reason="Polars not installed")

NAN = float("nan")


def _backend(data: dict, kind: str):
    """Build a frame whose missing values are pandas NaN, Polars NaN or Polars null."""
    frame = pd.DataFrame(data)
    if kind == "pandas":
        return frame
    return pl.from_pandas(frame, nan_to_null=kind == "polars_null")


BACKENDS = ["pandas", "polars_nan", "polars_null"]


def _records(result) -> list[dict]:
    frame = result.to_pandas() if hasattr(result, "to_pandas") else result
    return frame.to_dict("records")


def _trajectory(lat: list[float], lng: list[float], kind: str):
    n = len(lat)
    return _backend(
        {
            "uid": [1] * n,
            "datetime": pd.date_range("2020-01-01", periods=n, freq="h"),
            "lat": lat,
            "lng": lng,
        },
        kind,
    )


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("measure", ["radius_of_gyration", "number_of_locations", "maximum_distance", "home_location"])
def test_a_fix_with_a_missing_coordinate_is_skipped(kind, measure):
    holed = _trajectory([40.0, NAN, 40.2, 40.1], [-74.0, -74.0, NAN, -74.2], kind)
    complete = _trajectory([40.0, 40.1], [-74.0, -74.2], kind)

    fn = getattr(individual, measure)

    assert _records(fn(holed)) == [pytest.approx(row) for row in _records(fn(complete))]


def _flows(origin, destination, flow, kind):
    return _backend({"origin": origin, "destination": destination, "flow": flow}, kind)


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("metric", [evaluation.common_part_of_commuters, evaluation.common_part_of_links])
def test_common_part_ignores_a_pair_with_a_missing_end(kind, metric):
    observed = _flows([1.0, 2.0, NAN, 3.0], [2.0, 1.0, 1.0, NAN], [4.0, 2.0, 7.0, 5.0], kind)
    complete = _flows([1.0, 2.0], [2.0, 1.0], [4.0, 2.0], kind)
    predicted = _flows([1.0, 2.0], [2.0, 3.0], [3.0, 2.0], kind)

    assert metric(observed, predicted) == metric(complete, predicted)


@pytest.mark.parametrize("kind", BACKENDS)
def test_common_part_of_commuters_counts_a_missing_flow_as_zero(kind):
    observed = _flows([1, 1], [2, 3], [4.0, NAN], kind)
    predicted = _flows([1, 1], [2, 3], [4.0, 4.0], kind)

    assert evaluation.common_part_of_commuters(observed, predicted) == pytest.approx(2 * 4 / (4 + 8))


@pytest.mark.parametrize("kind", BACKENDS)
def test_compare_flow_models_ignores_missing_ends_and_flows(kind):
    def score(origin, destination, flow):
        observed = fastmob.FlowDataFrame(_flows(origin, destination, flow, kind), tile_id="tile_id")
        predicted = fastmob.FlowDataFrame(_flows([1.0, 2.0], [2.0, 1.0], [3.0, 2.0], kind), tile_id="tile_id")
        return evaluation.compare_flow_models(observed, predicted, pairs="union").to_pylist()

    assert score([1.0, 2.0, NAN, 2.0], [2.0, 1.0, 1.0, 1.0], [4.0, 2.0, 7.0, NAN]) == score(
        [1.0, 2.0], [2.0, 1.0], [4.0, 2.0]
    )


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("column", ["uid", "location_id"])
def test_daily_location_lognormal_skips_rows_with_a_missing_id(kind, column):
    visits = {
        "uid": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
        "location_id": [1.0, 2.0, 3.0, 1.0, 1.0, 2.0, 2.0],
        "datetime": pd.to_datetime(
            ["2020-01-01"] * 2 + ["2020-01-02"] + ["2020-01-01"] + ["2020-01-02"] * 2 + ["2020-01-03"]
        ),
    }
    extra = {"uid": 1.0, "location_id": 9.0, "datetime": pd.Timestamp("2020-01-01"), column: NAN}
    holed = {name: [*values, extra[name]] for name, values in visits.items()}

    def fit(data):
        return fitting.fit_daily_location_lognormal(
            _backend(data, kind), user_id_col="uid", location_id_col="location_id", timestamp_col="datetime"
        )

    assert fit(holed) == fit(visits)


def _catalogue(kind: str, **columns: list[float]):
    data = {
        "location_id": [0, 1, 2, 3],
        "center_lat": [40.0, 40.01, 40.02, 40.03],
        "center_lng": [-74.0, -74.01, -74.02, -74.03],
        "relevance": [3.0, 1.0, 5.0, 2.0],
        "tot_outflow": [10.0, 20.0, 5.0, 8.0],
        **columns,
    }
    return Locations(_backend(data, kind), scope="global")


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("model", [models.Gravity, models.Radiation])
@pytest.mark.parametrize("column", ["relevance", "tot_outflow"])
def test_od_models_refuse_a_missing_weight(kind, model, column):
    locations = _catalogue(kind, **{column: [3.0, NAN, 5.0, 2.0]})

    with pytest.raises(ValueError, match="must not contain (nulls|NaN)"):
        model().generate(locations, relevance_column="relevance", tot_outflows_column="tot_outflow", out_format="flows")


@pytest.mark.parametrize("kind", BACKENDS)
def test_density_epr_treats_a_missing_relevance_as_zero(kind):
    def generate(relevance):
        frame = models.DensityEPR().generate(
            start_date=pd.Timestamp("2020-01-01"),
            end_date=pd.Timestamp("2020-01-05"),
            spatial_tessellation=_catalogue(kind, relevance=relevance),
            relevance_column="relevance",
            n_agents=3,
            random_state=1,
        )
        return _records(frame.df)

    assert generate([3.0, NAN, 5.0, 2.0]) == generate([3.0, 0.0, 5.0, 2.0])


def _road_tables(kind: str, **node_overrides):
    nodes = {"node_idx": [0, 1, 2], "lat": [40.0, 40.01, 40.02], "lng": [-74.0, -74.0, -74.0], **node_overrides}
    edges = {
        "from_node": [0, 1, 1, 2],
        "to_node": [1, 0, 2, 1],
        "weight_ds": [100, 100, 100, 100],
        "length_m": [1111.0, 1111.0, 1111.0, 1111.0],
    }
    return nodes, edges


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("column", ["lat", "length_m"])
def test_road_network_refuses_a_missing_node_coordinate_or_edge_length(kind, column):
    nodes, edges = _road_tables(kind)
    table = nodes if column == "lat" else edges
    table[column] = [NAN, *table[column][1:]]

    with pytest.raises(ValueError, match="must not contain (nulls|NaN)"):
        network.RoadNetwork.build(_backend(edges, kind), _backend(nodes, kind))


@pytest.mark.parametrize("kind", ["pandas", "polars_nan"])
def test_snapping_leaves_a_point_with_a_nan_coordinate_unsnapped(kind):
    nodes, _ = _road_tables(kind)
    points = _backend({"lat": [40.0, NAN], "lng": [-74.0, -74.0]}, kind)

    snapped = network.snap_locations_to_graph(points, _backend(nodes, kind), 500.0, lat_col="lat", lng_col="lng")

    assert snapped.to_pylist() == [0, -1]


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("measure", ["jump_lengths_road", "radius_of_gyration_road"])
def test_road_measures_skip_a_fix_with_a_missing_coordinate(kind, measure):
    nodes, edges = _road_tables(kind)
    roads = network.RoadNetwork.build(_backend(edges, kind), _backend(nodes, kind))
    holed = _trajectory([40.0, NAN, 40.02], [-74.0, -74.0, -74.0], kind)
    complete = _trajectory([40.0, 40.02], [-74.0, -74.0], kind)

    fn = getattr(individual, measure)
    holed_result, complete_result = fn(holed, network=roads), fn(complete, network=roads)

    if measure == "jump_lengths_road":
        np.testing.assert_allclose(holed_result, complete_result)
    else:
        assert _records(holed_result) == _records(complete_result)


@pytest.mark.parametrize("kind", BACKENDS)
def test_triplegs_refuse_positionfixes_with_a_missing_coordinate(kind):
    n = 60
    lat = [40.0] * 20 + [40.0 + 0.01 * i for i in range(20)] + [40.2] * 20
    lat[30] = NAN
    frame = _backend(
        {
            "uid": [1] * n,
            "datetime": pd.date_range("2020-01-01", periods=n, freq="5min"),
            "lat": lat,
            "lng": [-74.0] * n,
        },
        kind,
    )
    positionfixes = Positionfixes(frame, uid_col="uid", datetime_col="datetime", lat_col="lat", lng_col="lng")
    staypoints = positionfixes.generate_staypoints()

    with pytest.raises(ValueError, match="must not contain (nulls|NaN)"):
        positionfixes.generate_triplegs(staypoints)


@pytest.mark.parametrize("kind", BACKENDS)
def test_stvd_emd_refuses_a_missing_coordinate(kind):
    complete = {"time": ["00:00", "01:00"], "lat": [40.0, 40.1], "lng": [-74.0, -74.1], "stvd": [1.0, 2.0]}
    holed = {**complete, "lat": [40.0, NAN]}

    try:
        evaluation.stvd_emd(_backend(complete, kind), _backend(complete, kind), weight_col="stvd")
    except ImportError:
        pytest.skip("fastmob was built without the stvd-emd feature")

    with pytest.raises(ValueError, match="must not contain (nulls|NaN)"):
        evaluation.stvd_emd(_backend(holed, kind), _backend(complete, kind), weight_col="stvd")


@pytest.mark.parametrize("kind", BACKENDS)
def test_stay_locations_skips_fixes_with_a_missing_coordinate(kind):
    lat = [40.0] * 6 + [40.5] * 6
    holed_lat = [*lat]
    holed_lat[2] = NAN

    stays = preprocessing.stay_locations(_trajectory(holed_lat, [-74.0] * 12, kind), minutes_for_a_stop=60.0)

    assert [round(row["lat"], 6) for row in _records(stays)] == [40.0, 40.5]
