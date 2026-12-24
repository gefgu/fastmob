"""Run fastmob on Arrow view columns and on the matching offset columns, and report where the results differ.

PyArrow 24 segfaults exporting a view array whose values fit inline, so `tests/correctness/test_view_columns.py`
runs this module in a child process:

    python -m tests.shared.view_columns string_view

Each case's name is printed before it runs, so that the output of a crashed child names the call. The last line is a
JSON list of the cases that differ.
"""

from __future__ import annotations

import faulthandler
import json
import sys
import tempfile
import warnings
from functools import cached_property
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
from fastmob import io, measures, models, privacy, social, stvd_emd
from fastmob.core import FlowDataFrame, Locations, Staypoints, TrajDataFrame, Trips
from fastmob.core.base import BaseDataFrame
from fastmob.measures import collective, evaluation, individual

from tests.golden import snapshot

# variant -> (the type under test, the type whose results it must reproduce)
VARIANTS = {
    "string_view": (pa.string_view(), pa.large_string()),
    "binary_view": (pa.binary_view(), pa.large_binary()),
    "dictionary": (
        pa.dictionary(pa.int32(), pa.string_view()),
        pa.dictionary(pa.int32(), pa.large_string()),
    ),
    "pandas": (pa.string_view(), pa.large_string()),
}


def _retype(column: pa.ChunkedArray, target: pa.DataType) -> pa.ChunkedArray:
    """Cast a string column to ``target`` the way that builds the arrays PyArrow cannot export."""
    column = column.cast(pa.large_string())
    if pa.types.is_dictionary(target):
        chunk = column.combine_chunks().dictionary_encode()
        values = chunk.dictionary.cast(target.value_type)
        return pa.chunked_array([pa.DictionaryArray.from_arrays(chunk.indices, values)])
    if target in (pa.binary_view(), pa.large_binary()):
        column = column.cast(pa.large_binary())
    return column.cast(target)


def to_input(df: pd.DataFrame, target: pa.DataType, *, pandas: bool):
    """Return ``df`` with every string column typed as ``target``, as a PyArrow table or a pandas frame."""
    table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata()
    for position, field in enumerate(table.schema):
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            column = _retype(table.column(position), target)
            table = table.set_column(position, field.name, column)
    if not pandas:
        return table
    frame = df.copy()
    for name in table.column_names:
        if table.schema.field(name).type == target:
            frame[name] = pd.arrays.ArrowExtensionArray(table.column(name))
    return frame


class Frames(snapshot._Context):
    """The golden fixtures with their string columns in one Arrow type."""

    def __init__(self, target: pa.DataType, *, pandas: bool):
        super().__init__("presorted")
        self.target, self.pandas = target, pandas

    def _frame(self, df):
        return to_input(df, self.target, pandas=self.pandas)

    @cached_property
    def staypoints(self):
        frame = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
        return Staypoints(self._frame(frame[["uid", "lat", "lng", "started_at", "finished_at"]]))

    @cached_property
    def assigned(self):
        """``(locations, staypoints)`` with a catalogue per user."""
        return self.staypoints.generate_user_locations()

    @cached_property
    def flows(self):
        ids = [f"p{i}" for i in range(6)]
        rows = [(a, b, 1 + (i * 7 + j * 3) % 11) for i, a in enumerate(ids) for j, b in enumerate(ids) if a != b]
        return self._frame(pd.DataFrame(rows, columns=["origin", "destination", "flow"]))

    @cached_property
    def tessellation(self):
        lats, lngs = zip(*snapshot._PLACES)
        frame = pd.DataFrame(
            {
                "tile_id": [f"p{i}" for i in range(6)],
                "lat": lats,
                "lng": lngs,
                "relevance": [5, 4, 3, 6, 2, 1],
                "tot_outflow": [10, 20, 30, 40, 50, 60],
            }
        )
        return self._frame(frame)


def _round_trip(context: Frames):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "points.parquet"
        io.write(context.dwell, path)
        table = io.read(path)
        return individual.radius_of_gyration(table), individual.number_of_locations(table)


def _wrappers(context: Frames):
    traj = TrajDataFrame(context.walk, sort=True)
    flows = FlowDataFrame(context.flows)
    return (
        traj.radius_of_gyration(),
        traj.jump_lengths(),
        traj.to_pandas().astype(str),
        traj.to_polars(),
        TrajDataFrame(context.walk, timestamp=True).radius_of_gyration(),
        flows.get_flow("p0", "p1"),
        flows.common_part_of_commuters(flows),
        flows.common_part_of_links(flows),
    )


def _catalogue(context: Frames) -> Locations:
    return Locations.from_tessellation(context.tessellation)


def _generation(context: Frames):
    catalogue = _catalogue(context)
    start, end = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-03")
    diary = models.MarkovDiaryGenerator()
    walk = context._frame(snapshot._dwell()[["uid", "datetime", "location_id"]])
    diary.fit(walk, n_individuals=3, lid="location_id")
    out = [diary.generate(48, start, random_state=1)]
    for model in (models.DensityEPR(), models.Ditras(diary)):
        out.append(model.generate(start, end, catalogue, n_agents=3, random_state=2, relevance_column="relevance"))
    out.append(models.SpatialEPR().generate(start, end, catalogue, n_agents=3, random_state=2))
    out.append(models.GeoSim().generate(start, end, catalogue, social_graph="random", n_agents=4, random_state=3))
    out.append(models.STS_epr().generate(start, end, catalogue, diary, n_agents=3, rsl=True, random_state=4))
    gravity = models.Gravity()
    out.append(gravity.generate(catalogue, tot_outflows_column="tot_outflow", relevance_column="relevance"))
    gravity.fit(context.flows, "relevance", locations=catalogue)
    out.append(gravity.destination_exp)
    out.append(models.Radiation().generate(catalogue, tot_outflows_column="tot_outflow", relevance_column="relevance"))
    return out


def _next_location(context: Frames):
    model = models.NextLocationPredictor()
    walk = context._frame(snapshot._dwell()[["uid", "datetime", "location_id"]])
    model.fit(walk)
    return model.predict_proba(top_k=2), model.predict()


def _social(context: Frames):
    locations, assigned = context.global_locations
    graph = social.temporal_graph_from_staypoints(assigned, locations)
    return (
        graph,
        social.co_presence_graph_from_staypoints(assigned, locations).edge_persistence,
        social.validate_recast_from_staypoints(assigned, locations, random_replicates=2).classification,
    )


def _flow_comparison(context: Frames):
    locations, _ = context.global_locations
    ids = locations.df.column("location_id").to_pylist() if hasattr(locations.df, "column") else None
    ids = ids if ids is not None else list(locations.df["location_id"])
    text = pd.DataFrame({"origin": ids[:-1], "destination": ids[1:], "flow": range(1, len(ids))})
    observed = FlowDataFrame(to_input(text, pa.large_string(), pandas=context.pandas), tessellation=locations)
    return evaluation.compare_flow_models(observed, observed, pairs="union")


def _trip_distance(context: Frames):
    staypoints = context.positionfixes.generate_staypoints().create_activity_flag()
    triplegs = context.positionfixes.generate_triplegs(staypoints)
    trips = triplegs.generate_trips(staypoints)
    frame = BaseDataFrame(trips.df).to_polars()
    trips = Trips(frame.with_columns(distance_km=1.0 + pl.int_range(pl.len())), validate=False)
    return evaluation.common_part_of_commuters_distance(trips, trips)


def extra_calls() -> dict:
    """Public calls that the golden harness does not make."""
    calls = {
        "read_write": _round_trip,
        "wrappers": _wrappers,
        "generation_models": _generation,
        "next_location": _next_location,
        "recast": _social,
        "compare_flow_models": _flow_comparison,
        "common_part_of_commuters_distance": _trip_distance,
        "stvd_emd": lambda c: stvd_emd(*[collective.build_stvd(c.global_locations[1], c.global_locations[0])] * 2),
        "location_frequency_of_visits": lambda c: individual.location_frequency(c.visits, lat_col="lat"),
        "home_work_risk": lambda c: privacy.home_work_risk(c.dwell),
        "fit_daily_location_lognormal_walk": lambda c: measures.fitting.fit_daily_location_lognormal(
            c.dwell, user_id_col="uid", location_id_col="location_id", timestamp_col="datetime"
        ),
    }
    for name in (
        "location_frequency",
        "location_probability",
        "location_proportion",
        "location_time",
        "unique_location",
    ):
        risk = getattr(privacy, f"{name}_risk")
        calls[f"{name}_risk"] = lambda c, f=risk: f(c.dwell, 2)
    calls["targeted_risk"] = lambda c: privacy.location_risk(
        c.dwell, 2, targets=c._frame(pd.DataFrame({"uid": ["u1", "u3"]})), h3_resolution=8
    )
    return calls


def all_calls() -> dict:
    """Every call, taking the fixtures."""
    calls = {}
    for name, fn in snapshot._traj_calls().items():
        for fixture in ("walk", "dwell"):
            calls[f"{fixture}-{name}"] = lambda c, f=fn, x=fixture: f(getattr(c, x))
    calls.update(snapshot._context_calls())
    calls.update(extra_calls())
    return calls


def _outcome(fn, context: Frames, name: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            unordered = name.split("-")[-1] in snapshot._UNORDERED
            return json.dumps({"ok": snapshot._plain(fn(context), unordered)}, sort_keys=True, default=repr)
        except Exception as exc:  # noqa: BLE001 - the same failure as with offset columns is not about views
            return json.dumps({"error": type(exc).__name__, "message": str(exc)[:300]})


def main(variant: str) -> None:
    """Print each case's name, then the differing cases as JSON."""
    faulthandler.enable()
    view, offsets = VARIANTS[variant]
    pandas = variant == "pandas"
    under_test, reference = Frames(view, pandas=pandas), Frames(offsets, pandas=pandas)
    differing, errors = [], []
    for name, fn in all_calls().items():
        print(name, flush=True)
        expected, got = _outcome(fn, reference, name), _outcome(fn, under_test, name)
        if '"error"' in expected[:10]:
            errors.append([name, expected[:200]])
        if expected != got:
            differing.append([name, expected[:300], got[:300]])
    print(json.dumps(errors))
    print(json.dumps(differing))


if __name__ == "__main__":
    main(sys.argv[1])
