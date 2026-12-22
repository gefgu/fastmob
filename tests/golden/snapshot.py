"""Golden-output harness for the cleanup refactor.

1. Builds deterministic fixtures: a random walk, a "dwell" trajectory with real stops, visit, staypoint and network
   tables, each in pandas and polars, with and without NaN/null rows.
2. Calls the public functions of ``measures.individual``, ``measures.collective``, ``preprocessing``, ``trajectory``,
   ``network``, ``integration`` and the other packages that hand dataframe columns to Rust.
3. Serialises each result (or the exception type) to JSON and compares it to ``golden.json``. Large results are stored
   as a SHA-256 digest plus their first characters.

Usage
-----
``python -m tests.golden.snapshot --update``  rewrite ``golden.json`` (run on the clean baseline)
``python -m tests.golden.snapshot --check``   exit 1 when any output differs
``python -m tests.golden.snapshot --show KEY``  print the full current value of one entry
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from functools import cached_property, partial
from pathlib import Path

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from fastmob import data as fastmob_data  # noqa: F401  (imports the package the same way users do)
from fastmob import integration, measures, network, preprocessing, privacy, social, trajectory
from fastmob.core import Locations, Positionfixes, Staypoints, TrajDataFrame
from fastmob.measures import collective, individual

GOLDEN = Path(__file__).with_name("golden.json")

# Entries longer than this many characters are stored as a digest.
_MAX_ENTRY_CHARS = 1500

# The polars group_by/unique/join behind these returns rows in no fixed order, so their rows are sorted first.
_UNORDERED: set[str] = {
    "activity_transition_matrix",
    "calculate_modal_split",
    "calculate_modal_split_month",
    "homes_per_location",
    "identify_locations",
    "radius_of_gyration_road",
    "random_location_entropy",
    "uncorrelated_location_entropy",
    "visit_purpose_distribution",
    "visits_per_location",
}

_KINDS = ["presorted", "shuffled", "nan", "null", "polars", "polars_shuffled", "polars_nan", "polars_null"]


def _disturb(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Shuffle the rows or blank a few values according to the fixture kind."""
    if kind.endswith("shuffled"):
        return df.sample(frac=1.0, random_state=3).reset_index(drop=True)
    if kind.endswith(("nan", "null")):
        df = df.copy()
        rows = [index for index in (3, 17, 40, 90, 8, 60) if index < len(df)]
        lat_col, lng_col = ("lat", "lng")
        df.loc[rows[:4], lat_col] = np.nan
        df.loc[rows[4:], lng_col] = np.nan
    return df


def _to_backend(df: pd.DataFrame, kind: str):
    """Return the pandas frame as it is, or as polars.

    ``polars_nan`` keeps missing coordinates as NaN values; ``polars_null`` turns them into nulls and also blanks a
    user id and a timestamp. ``null`` does the same for pandas.
    """
    if kind.endswith("null"):
        df = df.copy()
        for column, row in (("uid", 12), ("datetime", 25), ("location_id", 33)):
            if column in df.columns and row < len(df):
                df.loc[row, column] = None
    if not kind.startswith("polars"):
        return df
    return pl.from_pandas(df, nan_to_null=not kind.endswith("nan"))


def _random_walk() -> pd.DataFrame:
    """Return 12 users with 5 to 60 points each, every point at a distinct place."""
    rng = np.random.default_rng(7)
    frames = []
    for uid in range(12):
        n = 5 + uid * 5
        times = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(n) * 37, unit="min")
        frames.append(
            pd.DataFrame(
                {
                    "uid": f"u{uid:02d}",
                    "datetime": times,
                    "lat": 40 + np.round(rng.normal(0, 0.05, n).cumsum(), 6),
                    "lng": -3 + np.round(rng.normal(0, 0.05, n).cumsum(), 6),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


_PLACES = [(40.0, -3.05), (40.0, -3.02), (40.02, -3.04), (40.03, -3.0), (40.05, -3.03), (40.04, -3.05)]
_PURPOSES = ["home", "work", "other", "work", "other", "home"]


def _dwell() -> pd.DataFrame:
    """Return 6 users who stay at shared places, travel between them and carry one GPS spike each."""
    rng = np.random.default_rng(11)
    rows = []
    for uid in range(6):
        home, work, other = uid % 6, (uid + 1) % 6, (uid + 3) % 6
        now = pd.Timestamp("2020-01-06 00:00")
        previous = None
        for day in range(3 + uid % 3):
            midnight = pd.Timestamp("2020-01-06") + pd.Timedelta(days=day)
            for hour, place in ((0, home), (9, work), (14, other if day % 2 else work), (22, home)):
                now = max(midnight + pd.Timedelta(hours=hour), now + pd.Timedelta(minutes=20))
                if previous is not None and previous != place:
                    a, b = _PLACES[previous], _PLACES[place]
                    rows.append((f"u{uid}", now, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, f"p{place}", "travel"))
                    now += pd.Timedelta(minutes=10)
                for _ in range(int(rng.integers(3, 6))):
                    lat = round(_PLACES[place][0] + float(rng.normal(0, 0.0002)), 6)
                    lng = round(_PLACES[place][1] + float(rng.normal(0, 0.0002)), 6)
                    rows.append((f"u{uid}", now, lat, lng, f"p{place}", _PURPOSES[place]))
                    now += pd.Timedelta(minutes=12)
                previous = place
        spike = next(i for i, row in enumerate(rows) if row[0] == f"u{uid}") + 7
        rows[spike] = (*rows[spike][:2], rows[spike][2] + 3.0, *rows[spike][3:])
    return pd.DataFrame(rows, columns=["uid", "datetime", "lat", "lng", "location_id", "purpose"])


def _visits() -> pd.DataFrame:
    """Return one row per stay of `_dwell`, with every column a visit-based measure looks for."""
    dwell = _dwell()
    dwell = dwell[dwell["purpose"] != "travel"]
    run = (dwell[["uid", "location_id"]] != dwell[["uid", "location_id"]].shift()).any(axis=1).cumsum()
    visits = dwell.groupby(run, sort=True).agg(
        uid=("uid", "first"),
        location_id=("location_id", "first"),
        purpose=("purpose", "first"),
        datetime=("datetime", "first"),
        end_datetime=("datetime", "last"),
        lat=("lat", "median"),
        lng=("lng", "median"),
    )
    visits = visits.reset_index(drop=True)
    visits["start_timestamp"] = visits["datetime"]
    visits["end_timestamp"] = visits["end_datetime"]
    visits["duration_minutes"] = (visits["end_datetime"] - visits["datetime"]).dt.total_seconds() / 60.0
    visits["day_of_week"] = visits["datetime"].dt.day_name().str.lower()
    return visits


def _road_network() -> network.RoadNetwork:
    """Return an 8 x 8 two-way grid, spaced 0.01 degrees, covering the dwell places."""
    side = 8
    lats = [39.99 + 0.01 * (node // side) for node in range(side * side)]
    lngs = [-3.06 + 0.01 * (node % side) for node in range(side * side)]
    from_node, to_node, weight, length = [], [], [], []
    for node in range(side * side):
        neighbours = []
        if node % side < side - 1:
            neighbours.append((node + 1, 850.0))
        if node // side < side - 1:
            neighbours.append((node + side, 1110.0))
        for other, metres in neighbours:
            for a, b in ((node, other), (other, node)):
                from_node.append(a)
                to_node.append(b)
                length.append(metres + (a % 5))
                weight.append(int(metres + (a % 5)))
    nodes = pa.table({"node_idx": pa.array(range(side * side), type=pa.int64()), "lat": lats, "lng": lngs})
    edges = pa.table(
        {
            "from_node": pa.array(from_node, type=pa.int64()),
            "to_node": pa.array(to_node, type=pa.int64()),
            "weight_ds": pa.array(weight, type=pa.int64()),
            "length_m": pa.array(length, type=pa.float64()),
        }
    )
    return network.RoadNetwork.build(edges, nodes)


class _Context:
    """The inputs of one fixture kind, built on first use."""

    def __init__(self, kind: str):
        self.kind = kind

    def _frame(self, df: pd.DataFrame):
        return _to_backend(_disturb(df, self.kind), self.kind)

    @cached_property
    def walk(self):
        return self._frame(_random_walk())

    @cached_property
    def dwell(self):
        return self._frame(_dwell())

    @cached_property
    def visits(self):
        return self._frame(_visits())

    @cached_property
    def one_a(self):
        return self._frame(_random_walk().query("uid == 'u08'").reset_index(drop=True))

    @cached_property
    def one_b(self):
        return self._frame(_dwell().query("uid == 'u0'").reset_index(drop=True))

    @cached_property
    def staypoints(self):
        visits = _disturb(_visits(), self.kind)
        frame = visits.rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
        frame = frame[["uid", "lat", "lng", "started_at", "finished_at", "location_id"]]
        return Staypoints(_to_backend(frame.drop(columns="location_id"), self.kind))

    @cached_property
    def global_locations(self):
        locations, assigned = self.staypoints.generate_global_locations(h3_resolution=8)
        # The catalogue comes out of a group_by, whose order polars does not fix; outputs that follow the catalogue
        # order need it pinned.
        catalogue = nw.from_native(locations.df, eager_only=True).sort("location_id").to_native()
        return Locations(catalogue, scope="global", scheme=locations.scheme), assigned

    @cached_property
    def pois(self):
        lats, lngs = zip(*_PLACES)
        return _to_backend(
            pd.DataFrame(
                {
                    "id": [f"poi{i}" for i in range(len(_PLACES))],
                    "lat": lats,
                    "lng": lngs,
                    "name_poi": [f"name{i}" for i in range(len(_PLACES))],
                    "type_poi": ["cafe", "shop", "cafe", "shop", "park", "park"],
                }
            ),
            self.kind,
        )

    @cached_property
    def events(self):
        lats, lngs = zip(*_PLACES)
        return _to_backend(
            pd.DataFrame(
                {
                    "event_id": [f"e{i}" for i in range(len(_PLACES))],
                    "event_type": ["a", "b", "a", "b", "a", "b"],
                    "lat": lats,
                    "lng": lngs,
                    "datetime": pd.date_range("2020-01-06 00:05", periods=len(_PLACES), freq="9h"),
                }
            ),
            self.kind,
        )

    @cached_property
    def triplegs(self):
        visits = _disturb(_visits(), self.kind)
        n = len(visits)
        speeds = np.linspace(1.0, 160.0, n)
        speeds[::11] = np.nan
        return _to_backend(
            pd.DataFrame(
                {
                    "uid": visits["uid"],
                    "started_at": visits["datetime"],
                    "mean_speed_kmh": speeds,
                    "length_km": np.linspace(0.1, 20.0, n),
                    "duration_s": np.linspace(60.0, 3600.0, n),
                    "mode": np.array(["walk", "car", "train"])[np.arange(n) % 3],
                }
            ),
            self.kind,
        )

    @cached_property
    def positionfixes(self):
        return Positionfixes(self.dwell)


_ROADS = None


def _roads() -> network.RoadNetwork:
    global _ROADS
    if _ROADS is None:
        _ROADS = _road_network()
    return _ROADS


def _traj_calls() -> dict:
    """Calls on trajectory-shaped input, run for every fixture kind on both trajectory fixtures."""
    calls = {name: getattr(individual, name) for name in individual.__all__}
    calls.update(
        {
            "compress": preprocessing.compress,
            "cluster": preprocessing.cluster,
            "stay_locations": preprocessing.stay_locations,
            "stay_locations_min_speed": lambda t: preprocessing.stay_locations(
                t, leaving_time=False, min_speed_kmh=3.0, include_last=False, no_data_for_minutes=90.0
            ),
            "filter": preprocessing.filter,
            "filter_loops": lambda t: preprocessing.filter(t, max_speed_kmh=100.0, include_loops=True),
            "filter_sorted": lambda t: preprocessing.filter(t, max_speed_kmh=100.0, is_sorted=True),
            "latlng_to_h3": preprocessing.latlng_to_h3,
            "h3_to_latlng": lambda t: preprocessing.h3_to_latlng(preprocessing.latlng_to_h3(t)),
            "trajectory_to_od": preprocessing.trajectory_to_od,
            "trajectory_to_od_presorted": lambda t: preprocessing.trajectory_to_od(t, presorted=True),
            "trajectory_to_trips": preprocessing.trajectory_to_trips,
            "segment_by_angle_change": preprocessing.segment_by_angle_change,
            "segment_by_observation_gap": preprocessing.segment_by_observation_gap,
            "segment_by_speed": preprocessing.segment_by_speed,
            "segment_by_stop": preprocessing.segment_by_stop,
            "segment_by_temporal_day": preprocessing.segment_by_temporal,
            "segment_by_temporal_week": lambda t: preprocessing.segment_by_temporal(t, mode="week"),
            "segment_by_value_change_lat": lambda t: preprocessing.segment(t, col_name="lat"),
            "segment_by_value_change_uid": lambda t: preprocessing.segment_by_value_change(t, "uid"),
            "interpolate": trajectory.interpolate,
            "interpolate_cubic": lambda t: trajectory.interpolate(t, method="cubic_spline", sampling_rate_s=1200.0),
            "interpolate_at": lambda t: trajectory.interpolate_at(t, ["2020-01-01 03:00", "2020-01-07 12:00"]),
            "interpolate_at_nearest": lambda t: trajectory.interpolate_at(t, "2020-01-06 09:05", method="nearest"),
            "smooth": trajectory.smooth,
            "mean_square_displacement": collective.mean_square_displacement,
            "homes_per_location": collective.homes_per_location,
            "random_location_entropy": collective.random_location_entropy,
            "uncorrelated_location_entropy": collective.uncorrelated_location_entropy,
            "visits_per_time_unit": collective.visits_per_time_unit,
            "visits_per_time_unit_week": lambda t: collective.visits_per_time_unit(t, "1W"),
            "cluster_shapes_from_segments": lambda t: trajectory.cluster_trajectory_shapes_from_segments(
                t, segment_col="uid", epsilon=0.3
            ),
            "match_trajectory": lambda t: network.match_trajectory(t, network=_roads(), candidate_radius_m=600.0),
            "jump_lengths_road": lambda t: individual.jump_lengths_road(t, network=_roads()),
            "radius_of_gyration_road": lambda t: individual.radius_of_gyration_road(t, network=_roads()),
            "jump_lengths_merge": lambda t: individual.jump_lengths(t, merge=True),
            "waiting_times_merge": lambda t: individual.waiting_times(t, merge=True),
            "location_risk": lambda t: privacy.location_risk(t, 2, h3_resolution=8),
            "location_sequence_risk": lambda t: privacy.location_sequence_risk(t, 2, h3_resolution=8),
        }
    )
    for method in ("hampel", "greedy", "smart_greedy", "zheng"):
        calls[f"filter_{method}"] = lambda t, m=method: preprocessing.filter(t, method=m)
    for method in preprocessing._simplify.SIMPLIFY_METHODS:
        calls[f"simplify_{method}"] = lambda t, m=method: preprocessing.simplify(t, m)
    calls["simplify_sorted"] = lambda t: preprocessing.simplify(t, is_sorted=True, epsilon_km=0.05)
    for name in (
        "compute_profiles",
        "daily_motifs",
        "motif_distribution",
        "activity_transition_matrix",
        "daily_activity_distribution",
        "visit_purpose_distribution",
    ):
        del calls[name]  # visit-shaped input, see `_context_calls`
    return calls


def _context_calls() -> dict:
    """Calls that need something other than one trajectory frame."""
    visits_calls = {
        "activity_transition_matrix": individual.activity_transition_matrix,
        "compute_profiles": individual.compute_profiles,
        "daily_activity_distribution": individual.daily_activity_distribution,
        "daily_motifs": individual.daily_motifs,
        "motif_distribution": lambda v: individual.motif_distribution(individual.daily_motifs(v)),
        "visit_purpose_distribution": individual.visit_purpose_distribution,
        "diversity": individual.diversity,
        "exploration_profiling": individual.exploration_profiling,
        "intermittance_and_degree_of_return": individual.intermittance_and_degree_of_return,
        "regularity": individual.regularity,
        "trajectory_entropy": individual.trajectory_entropy,
        "trajectory_predictability": individual.trajectory_predictability,
        "real_entropy": individual.real_entropy,
        "visits_per_location": collective.visits_per_location,
        "mean_area_volume": collective.mean_area_volume,
        "od_matrix": lambda v: collective.od_matrix(v, "location_id", "purpose"),
        "od_matrix_weighted": lambda v: collective.od_matrix(
            v, "location_id", "purpose", weight_col="duration_minutes"
        ),
        "od_metrics_per_area": lambda v: collective.od_metrics_per_area(
            collective.od_matrix(v, "location_id", "purpose"), "location_id", "purpose"
        ),
        "cdr_to_visitation_df": lambda v: preprocessing.cdr_to_visitation_df(
            v, user_id_column="uid", timestamp_column="datetime", venue_column="location_id", lon_column="lng"
        ),
        "cdr_to_trips_df": lambda v: preprocessing.cdr_to_trips_df(
            preprocessing.cdr_to_visitation_df(
                v, user_id_column="uid", timestamp_column="datetime", venue_column="location_id", lon_column="lng"
            )
        ),
        "compare_to": lambda v: measures.evaluation.compare_to(v, v, "lat", group_col="purpose"),
        "wasserstein_distance": lambda v: measures.evaluation.wasserstein_distance(
            nw.from_native(v, eager_only=True).get_column("lat"),
            nw.from_native(v, eager_only=True).get_column("lng"),
        ),
    }
    calls = {name: (lambda c, f=fn: f(c.visits)) for name, fn in visits_calls.items()}

    def flows(c, side: str):
        frame = collective.od_matrix(c.visits, "location_id", "purpose")
        frame = nw.from_native(frame, eager_only=True)
        if side == "b":
            frame = frame.filter(nw.col("count") > 1)
        return frame.rename({"location_id": "origin", "purpose": "destination"}).to_native()

    calls.update(
        {
            "identify_locations": lambda c: preprocessing.identify_locations(*c.staypoints.generate_user_locations()),
            "create_activity_flag": lambda c: preprocessing.create_activity_flag(c.staypoints),
            "predict_transport_mode": lambda c: preprocessing.predict_transport_mode(c.triplegs),
            "calculate_modal_split": lambda c: preprocessing.calculate_modal_split(c.triplegs, normalize=True),
            "calculate_modal_split_month": lambda c: preprocessing.calculate_modal_split(
                c.triplegs, freq="month", metric="distance"
            ),
            "build_stvd": lambda c: collective.build_stvd(c.global_locations[1], c.global_locations[0]),
            "interest_network": lambda c: collective.interest_network(c.global_locations[1], c.global_locations[0]),
            "fit_daily_location_lognormal": lambda c: measures.fitting.fit_daily_location_lognormal(
                c.visits, user_id_col="uid", location_id_col="location_id", timestamp_col="datetime"
            ),
            "fit_visitation_law": lambda c: measures.fitting.fit_visitation_law(c.staypoints, h3_resolution=8),
            "recast_from_staypoints": lambda c: social.recast_from_staypoints(
                c.global_locations[1], c.global_locations[0]
            ),
            "positionfixes_staypoints": lambda c: c.positionfixes.generate_staypoints(),
            "positionfixes_hierarchy": _hierarchy,
            "trajectory_distance_dtw": lambda c: trajectory.trajectory_distance(c.one_a, c.one_b),
            "trajectory_distance_lcss": lambda c: trajectory.trajectory_distance(
                c.one_a, c.one_b, method="lcss", epsilon_km=20.0
            ),
            "trajectory_distance_frechet": lambda c: trajectory.trajectory_distance(c.one_a, c.one_b, method="frechet"),
            "trajectory_distance_hausdorff": lambda c: trajectory.trajectory_distance(
                c.one_a, c.one_b, method="hausdorff"
            ),
            "cluster_trajectory_shapes": lambda c: trajectory.cluster_trajectory_shapes(
                [c.one_a, c.one_b, c.one_a], epsilon=0.3
            ),
            "join_with_pois": lambda c: integration.join_with_pois(c.dwell, c.pois),
            "join_with_pois_by_category": lambda c: integration.join_with_pois_by_category(c.dwell, c.pois),
            "join_with_events": lambda c: integration.join_with_events(c.dwell, c.events, time_window_s=3600.0),
            "snap_locations_to_graph": lambda c: network.snap_locations_to_graph(c.dwell, _roads().nodes_df, 700.0),
            "common_part_of_commuters": lambda c: measures.evaluation.common_part_of_commuters(
                flows(c, "a"), flows(c, "b"), observed_columns=_FLOW_COLUMNS, predicted_columns=_FLOW_COLUMNS
            ),
            "common_part_of_links": lambda c: measures.evaluation.common_part_of_links(
                flows(c, "a"), flows(c, "b"), observed_columns=_FLOW_COLUMNS, predicted_columns=_FLOW_COLUMNS
            ),
        }
    )
    return calls


_FLOW_COLUMNS = {"origin": "origin", "destination": "destination", "flow": "count"}


def _hierarchy(context: _Context):
    """Run Positionfixes -> staypoints -> triplegs -> trips -> tours."""
    staypoints = context.positionfixes.generate_staypoints().create_activity_flag()
    triplegs = context.positionfixes.generate_triplegs(staypoints)
    trips = triplegs.generate_trips(staypoints)
    _, staypoints = staypoints.generate_user_locations()
    tours = trips.generate_tours(staypoints)
    return [triplegs, trips, tours]


def _network_calls() -> dict:
    """Calls that only involve the road network."""
    origins = [0, 5, 9, -1, 63, 12]
    destinations = [63, 40, 9, 3, 0, 50]
    flows = [3.0, 1.0, 2.0, 5.0, 4.0, 1.5]
    return {
        "batch_distances": lambda: _roads().batch_distances(origins, destinations),
        "batch_routes": lambda: _roads().batch_routes(origins, destinations, max_waypoints=5),
        "od_desire_lines": lambda: network.od_desire_lines(_roads(), origins, destinations, flows),
        "haversine_m_batch": lambda: network.haversine_m_batch(
            np.array([40.0, np.nan]), np.array([-3.0, -3.0]), np.array([40.1, 40.1]), np.array([-3.1, -3.1])
        ),
        "traj_dataframe_radius": lambda: individual.radius_of_gyration(TrajDataFrame(_dwell())),
    }


def _scalar(value):
    """Convert one cell to a JSON-safe value, keeping null and NaN distinct."""
    if value is None:
        return None
    if value is pd.NaT:
        return "NaT"
    if value is pd.NA:
        return "NA"
    if isinstance(value, (float, np.floating)):
        return "nan" if math.isnan(value) else round(float(value), 6)
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return str(value)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (int, bool, str)):
        return value
    if hasattr(value, "isoformat") or hasattr(value, "total_seconds"):
        return str(value)
    return repr(type(value).__name__)


def _frame(columns: list[str], dtypes: list[str], rows: list, unordered: bool) -> dict:
    """Serialise a table, sorting its rows when their order carries no meaning."""
    rows = [_plain(list(row)) for row in rows]
    if unordered:
        rows.sort(key=json.dumps)
    return {"columns": columns, "dtypes": dtypes, "rows": rows}


def _plain(value, unordered: bool = False):
    """Convert any result to JSON-safe plain Python, rounding floats."""
    if isinstance(value, pl.DataFrame):
        return _frame(value.columns, [str(t) for t in value.dtypes], value.rows(), unordered)
    if isinstance(value, pl.Series):
        return _plain(value.to_list())
    if isinstance(value, pa.Table):
        rows = [list(row.values()) for row in value.to_pylist()]
        return _frame(value.column_names, [str(t) for t in value.schema.types], rows, unordered)
    if isinstance(value, pd.DataFrame):
        rows = value.astype(object).to_numpy().tolist()
        return _frame(list(map(str, value.columns)), [str(t) for t in value.dtypes], rows, unordered)
    if isinstance(value, pd.Series):
        return _plain(value.tolist())
    if isinstance(value, (pa.Array, pa.ChunkedArray)):
        return {"arrow": str(value.type), "values": _plain(value.to_pylist())}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): _plain(v, unordered) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, unordered) for v in value]
    if isinstance(getattr(value, "df", None), (pd.DataFrame, pl.DataFrame)):
        return {"type": type(value).__name__, "df": _plain(value.df, unordered)}
    if hasattr(value, "__dataclass_fields__"):
        return {name: _plain(getattr(value, name), unordered) for name in value.__dataclass_fields__}
    if hasattr(value, "__arrow_c_array__"):
        return _plain(pa.array(value))
    return _scalar(value)


def _record(fn, unordered: bool) -> dict:
    """Run one call and return its full serialised result or error type."""
    try:
        return {"ok": _plain(fn(), unordered)}
    except Exception as exc:  # noqa: BLE001 - recording failures is the point
        return {"error": type(exc).__name__, "_message": str(exc)[:200]}


def build_snapshot() -> dict:
    """Run every call on every fixture and return the full plain results."""
    out: dict[str, dict] = {}
    traj_calls = _traj_calls()
    context_calls = _context_calls()
    for kind in _KINDS:
        context = _Context(kind)
        polars = kind.startswith("polars")
        for name, fn in sorted(traj_calls.items()):
            unordered = polars and name in _UNORDERED
            for prefix, frame in (("", context.walk), ("dwell-", context.dwell)):
                out[f"{prefix}{kind}/{name}"] = _record(partial(fn, frame), unordered)
        for name, fn in sorted(context_calls.items()):
            out[f"{kind}/{name}"] = _record(partial(fn, context), polars and name in _UNORDERED)
    for name, fn in sorted(_network_calls().items()):
        out[f"network/{name}"] = _record(fn, False)
    return out


def _compact(entry: dict) -> dict:
    """Drop the error message and replace a large result by its digest."""
    if "error" in entry:
        return {"error": entry["error"]}
    text = json.dumps(entry["ok"], sort_keys=True)
    if len(text) <= _MAX_ENTRY_CHARS:
        return entry
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "size": len(text), "head": text[:300]}


def main() -> int:
    """Entry point for ``--update``, ``--check`` and ``--show``."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--update", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--show", metavar="KEY")
    args = parser.parse_args()
    full = json.loads(json.dumps(build_snapshot()))
    if args.show:
        print(json.dumps(full[args.show]))
        return 0
    current = {key: _compact(entry) for key, entry in full.items()}
    if args.update:
        lines = [f"{json.dumps(key)}: {json.dumps(current[key], sort_keys=True)}" for key in sorted(current)]
        GOLDEN.write_text("{\n" + ",\n".join(lines) + "\n}\n")
        errors = sum("error" in v for v in current.values())
        print(f"wrote {len(current)} entries ({len(current) - errors} ok, {errors} errors) -> {GOLDEN}")
        return 0
    golden = json.loads(GOLDEN.read_text())
    diffs = [k for k in sorted(set(golden) | set(current)) if golden.get(k) != current.get(k)]
    for key in diffs:
        print("DIFF", key)
    print(f"{len(diffs)} differing entries out of {len(current)}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
