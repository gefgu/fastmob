"""fetch_road_network / fetch_rail_network against a local Parquet file with the Overture segment schema."""

from __future__ import annotations

import os
from stat import S_IMODE
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastmob.constants import DEFAULT_RAIL_CLASSES
from fastmob.network import builder
from fastmob.network.builder import _access, _overture, _rail, _road

duckdb = pytest.importorskip("duckdb")


def _entry(access_type, heading=None, mode=None, using=None):
    """One Overture access restriction as a DuckDB struct literal with fixed field types."""
    heading_sql = f"'{heading}'::VARCHAR" if heading else "NULL::VARCHAR"
    mode_sql = f"{mode}::VARCHAR[]" if mode else "NULL::VARCHAR[]"
    using_sql = f"{using}::VARCHAR[]" if using else "NULL::VARCHAR[]"
    return f"{{'access_type': '{access_type}', 'when': {{'heading': {heading_sql}, 'mode': {mode_sql}, 'using': {using_sql}}}}}"


@pytest.fixture(scope="module")
def segments(tmp_path_factory):
    path = tmp_path_factory.mktemp("overture") / "segments.parquet"
    try:
        duckdb.sql("INSTALL spatial; LOAD spatial;")
    except Exception as error:  # no network to fetch the extension
        if os.environ.get("FASTMOB_REQUIRE_DUCKDB_SPATIAL") == "1":
            raise
        pytest.skip(f"DuckDB spatial extension unavailable: {error}")
    # id, subtype, class, name, speed limit (km/h), denied access, WKT (lon lat), connectors as (id, at)
    rows = [
        (
            "curve",
            "road",
            "residential",
            "Curve Street",
            None,
            None,
            "LINESTRING(0 0, 0.001 0.001, 0.002 0)",
            ["a", "b"],
        ),
        ("limit", "road", "primary", None, 50, None, "LINESTRING(0 0.01, 0.01 0.01)", ["c", "d"]),
        ("oneway", "road", "residential", "One Way", None, "forward", "LINESTRING(0 0.02, 0.01 0.02)", ["e", "f"]),
        ("footway", "road", "footway", "Park Path", None, None, "LINESTRING(0 0.03, 0.01 0.03)", ["g", "h"]),
        ("nofoot", "road", "service", "Private", None, "foot", "LINESTRING(0 0.04, 0.01 0.04)", ["i", "j"]),
        ("motorway", "road", "motorway", "Highway", None, None, "LINESTRING(0 0.05, 0.01 0.05)", ["k", "l"]),
        ("pedonly", "road", "service", "Plaza", None, "pedestrian_only", "LINESTRING(0 0.07, 0.01 0.07)", ["o", "p"]),
        ("customers", "road", "service", "Shop Lane", None, "customers", "LINESTRING(0 0.08, 0.01 0.08)", ["q", "r"]),
        ("footoneway", "road", "footway", "Stair", None, "foot_forward", "LINESTRING(0 0.09, 0.01 0.09)", ["s", "t"]),
        ("north", "road", "residential", "Northern", None, None, "LINESTRING(0 60, 0.01 60)", ["u", "v"]),
        ("outside", "road", "residential", "Elsewhere", None, None, "LINESTRING(5 5, 5.01 5)", ["w", "x"]),
        ("tram", "rail", "tram", "Line 1", None, None, "LINESTRING(0 0.06, 0.01 0.06)", ["m", "n"]),
        ("zero_extent", "road", "residential", None, None, "foot", "LINESTRING(0 0.1, 0.01 0.1)", ["y", "z"]),
    ]
    values = []
    for sid, subtype, cls, name, limit, denied, wkt, conns in rows:
        limits = f"[{{'max_speed': {{'value': {limit}, 'unit': 'km/h'}}, 'between': NULL}}]" if limit else "NULL"
        access = {
            None: "NULL",
            "forward": f"[{_entry('denied', heading='forward')}]",
            "foot": f"[{_entry('denied', mode=['foot'])}]",
            "pedestrian_only": f"[{_entry('denied')}, {_entry('allowed', mode=['foot'])}]",
            "customers": f"[{_entry('denied', using=['as_customer'])}]",
            "foot_forward": f"[{_entry('denied', heading='forward', mode=['foot'])}]",
        }[denied]
        name_sql = f"'{name}'" if name else "NULL"
        start, end = (0.5, 0.5) if sid == "zero_extent" else (0.0, 1.0)
        connectors = f"[{{'connector_id': '{conns[0]}', 'at': {start}::DOUBLE}}, {{'connector_id': '{conns[1]}', 'at': {end}::DOUBLE}}]"
        values.append(
            f"('{sid}', '{subtype}', '{cls}', {{'primary': {name_sql}}}, {limits}, {access}, "
            f"ST_GeomFromText('{wkt}'), {connectors}, {{'xmin': ST_XMin(ST_GeomFromText('{wkt}')), 'ymin': ST_YMin(ST_GeomFromText('{wkt}')), 'xmax': ST_XMax(ST_GeomFromText('{wkt}')), 'ymax': ST_YMax(ST_GeomFromText('{wkt}'))}})"
        )
    duckdb.sql(
        "CREATE OR REPLACE TABLE seg AS SELECT * FROM (VALUES "
        + ", ".join(values)
        + ") t(id, subtype, class, names, speed_limits, access_restrictions, geometry, connectors, bbox)"
    )
    duckdb.sql(f"COPY seg TO '{path}' (FORMAT parquet)")
    return str(path)


@pytest.fixture
def local_source(segments, monkeypatch):
    monkeypatch.setattr(_overture, "_segment_source", lambda release: segments)


BOX = (-1.0, -1.0, 1.0, 1.0)
NORTH = (-1.0, 59.0, 1.0, 61.0)


def test_drive_network_keeps_street_identity_and_directions(local_source):
    nodes, edges = builder.fetch_road_network(*BOX, "test")
    rows = edges.to_pylist()
    assert {"segment_id", "name"} <= set(edges.column_names)
    by_segment = {}
    for row in rows:
        by_segment.setdefault(row["segment_id"], []).append(row)
    assert set(by_segment) == {
        "curve",
        "limit",
        "oneway",
        "motorway",
        "nofoot",
    }  # footways and pedestrian-only streets are not drivable
    assert len(by_segment["curve"]) == 2 and len(by_segment["oneway"]) == 1
    assert {r["name"] for r in by_segment["curve"]} == {"Curve Street"}
    assert by_segment["limit"][0]["name"] is None
    assert by_segment["limit"][0]["speed_kmh"] == 50.0
    assert nodes.num_rows == 10


def test_length_follows_the_segment_not_the_chord(local_source):
    _, edges = builder.fetch_road_network(*BOX, "test")
    curve = next(r for r in edges.to_pylist() if r["segment_id"] == "curve")
    chord = 0.002 * 111_195  # the straight line between the two connectors, about 222 m
    assert curve["length_m"] > 1.3 * chord  # the path goes up and down, about 314 m


def test_walk_network_is_undirected_with_walking_speed_and_footways(local_source):
    _, edges = builder.fetch_road_network(*BOX, "test", mode="walk")
    by_segment = {}
    for row in edges.to_pylist():
        by_segment.setdefault(row["segment_id"], []).append(row)
    # nofoot is denied; the motorway is not walkable; a pedestrian-only street is allowed to foot; a restriction
    # that only applies to customers does not close the lane
    assert set(by_segment) == {"curve", "limit", "oneway", "footway", "pedonly", "customers", "footoneway"}
    assert all(len(rows) == 2 for rows in by_segment.values())  # every piece both ways, even the one-way street
    assert {r["speed_kmh"] for rows in by_segment.values() for r in rows} == {5.04}
    footway = by_segment["footway"][0]
    assert footway["weight_ds"] == round(footway["length_m"] / 1.4 * 10)


def test_walk_options_override_classes_speed_and_direction(local_source):
    _, edges = builder.fetch_road_network(
        *BOX, "test", mode="walk", classes=["footway", "residential"], speed_kmh_by_class={"footway": 4.0}
    )
    speeds = {r["segment_id"]: r["speed_kmh"] for r in edges.to_pylist()}
    assert speeds == {"footway": 4.0, "footoneway": 4.0, "curve": 5.04, "oneway": 5.04}
    _, undirected = builder.fetch_road_network(*BOX, "test", directed=False)
    assert sum(r["segment_id"] == "oneway" for r in undirected.to_pylist()) == 2


def test_walk_directed_honours_foot_headings_only(local_source):
    _, edges = builder.fetch_road_network(*BOX, "test", mode="walk", directed=True)
    count = {}
    for row in edges.to_pylist():
        count[row["segment_id"]] = count.get(row["segment_id"], 0) + 1
    assert count["footoneway"] == 1  # a foot restriction in one heading
    assert count["oneway"] == 2  # a heading restriction that names no mode is a car one-way, not a foot one


def test_length_is_measured_in_the_right_axis_order_away_from_the_equator(local_source):
    _, edges = builder.fetch_road_network(*NORTH, "test")
    north = next(r for r in edges.to_pylist() if r["segment_id"] == "north")
    # 0.01 degrees of longitude at 60 N is 0.01 * 111_195 * cos(60 deg) = 556 m; with swapped axes it would be 1,112 m
    assert north["length_m"] == pytest.approx(556, rel=0.01)


def test_segments_outside_the_box_and_empty_class_lists(local_source):
    _, edges = builder.fetch_road_network(*BOX, "test")
    assert "outside" not in {r["segment_id"] for r in edges.to_pylist()}
    with pytest.raises(ValueError, match="at least one road class"):
        builder.fetch_road_network(*BOX, "test", classes=[])
    _, edges = builder.fetch_road_network(*BOX, "test", classes=["residential'; --"])
    assert edges.num_rows == 0


def test_rail_network_keeps_segment_id_and_name(local_source):
    _, edges = builder.fetch_rail_network(*BOX, "test")
    assert {(r["segment_id"], r["name"]) for r in edges.to_pylist()} == {("tram", "Line 1")}


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="mode must be"):
        builder.fetch_road_network(*BOX, "test", mode="bike")


def test_walk_access_respects_heading_and_extent():
    deny = {"access_type": "denied", "between": [0.2, 0.4]}
    allow = {"access_type": "allowed", "when": {"mode": ["foot"], "heading": "forward"}}
    assert _access._walk_direction([deny, allow], 0.0, 0.5) == "forward"
    assert _access._walk_direction([deny, allow], 0.5, 1.0) == "both"
    assert _access._walk_direction([deny, {**allow, "between": [0.2, 0.3]}], 0.0, 0.5) is None


def test_bbox_includes_crossing_road_and_rail(local_source):
    bbox = (0.0005, -0.1, 0.0015, 0.1)
    _, roads = builder.fetch_road_network(*bbox, "test")
    _, rails = builder.fetch_rail_network(*bbox, "test")
    assert "curve" in roads["segment_id"].to_pylist()
    assert rails.num_rows > 0


@pytest.mark.parametrize("mode", ["drive", "walk"])
def test_equal_connector_positions_create_no_road_edge(local_source, mode):
    nodes, edges = builder.fetch_road_network(*BOX, "test", mode=mode)

    assert "zero_extent" not in edges["segment_id"].to_pylist()
    assert {"y", "z"}.isdisjoint(nodes["connector_id"].to_pylist())


@pytest.fixture
def road_cache(local_source, tmp_path, monkeypatch):
    nodes = tmp_path / "nodes.parquet"
    edges = tmp_path / "edges.parquet"
    fetch = Mock(wraps=_road.fetch_road_network)
    monkeypatch.setattr(_road, "fetch_road_network", fetch)
    request = {
        **dict(zip(("min_lon", "min_lat", "max_lon", "max_lat"), BOX)),
        "overture_release": "test",
        "nodes_output": nodes,
        "edges_output": edges,
        "classes": ["residential"],
        "directed": True,
    }
    return request, fetch


def test_road_cache_reuses_equivalent_request(road_cache):
    request, fetch = road_cache
    graph = builder.build_road_graph(**request)
    assert builder.build_road_graph(**{**request, "directed": None}) == graph
    assert fetch.call_count == 1


def test_road_cache_preserves_normal_parquet_permissions(road_cache, tmp_path):
    request, _ = road_cache
    nodes, _ = builder.build_road_graph(**request)
    direct_output = tmp_path / "direct.parquet"
    pq.write_table(nodes, direct_output)

    expected_mode = S_IMODE(direct_output.stat().st_mode)
    assert S_IMODE(request["nodes_output"].stat().st_mode) == expected_mode
    assert S_IMODE(request["edges_output"].stat().st_mode) == expected_mode


@pytest.mark.parametrize(
    ("setting", "changed_value"),
    [
        ("mode", "walk"),
        ("classes", ["primary"]),
        ("speed_kmh_by_class", {"residential": 45}),
        ("directed", False),
        ("min_lon", -0.2),
        ("overture_release", "other"),
    ],
)
def test_road_cache_invalidates_when_one_setting_changes(road_cache, setting, changed_value):
    request, fetch = road_cache
    builder.build_road_graph(**request)
    builder.build_road_graph(**{**request, setting: changed_value})
    assert fetch.call_count == 2


@pytest.mark.parametrize("invalid_cache", ["legacy", "missing_column", "wrong_type", "mixed_generations"])
def test_road_cache_rebuilds_invalid_files(road_cache, invalid_cache):
    request, fetch = road_cache
    nodes_path = request["nodes_output"]
    edges_path = request["edges_output"]
    builder.build_road_graph(**request)
    edges = pq.read_table(edges_path)
    if invalid_cache == "legacy":
        pq.write_table(edges.replace_schema_metadata(None), edges_path)
    elif invalid_cache == "missing_column":
        pq.write_table(edges.drop(["name"]), edges_path)
    elif invalid_cache == "wrong_type":
        index = edges.schema.get_field_index("weight_ds")
        invalid = edges.set_column(index, "weight_ds", edges["weight_ds"].cast(pa.string()))
        pq.write_table(invalid, edges_path)
    else:
        old_nodes = nodes_path.read_bytes()
        edges_path.unlink()
        builder.build_road_graph(**request)
        nodes_path.write_bytes(old_nodes)

    rebuilds_before = fetch.call_count
    builder.build_road_graph(**request)
    assert fetch.call_count == rebuilds_before + 1


@pytest.fixture
def rail_cache(local_source, tmp_path, monkeypatch):
    fetch = Mock(wraps=_rail.fetch_rail_network)
    monkeypatch.setattr(_rail, "fetch_rail_network", fetch)
    request = {
        **dict(zip(("min_lon", "min_lat", "max_lon", "max_lat"), BOX)),
        "overture_release": "test",
        "nodes_output": tmp_path / "nodes.parquet",
        "edges_output": tmp_path / "edges.parquet",
    }
    return request, fetch


def test_rail_cache_reuses_equivalent_request(rail_cache):
    request, fetch = rail_cache
    graph = builder.build_rail_graph(**request)
    assert builder.build_rail_graph(**request, classes=list(reversed(DEFAULT_RAIL_CLASSES))) == graph
    assert fetch.call_count == 1


@pytest.mark.parametrize(
    ("setting", "changed_value"),
    [
        ("classes", ["tram"]),
        ("speed_kmh_by_class", {"tram": 45}),
        ("default_speed_kmh", 10.0),
        ("min_lon", -0.2),
        ("overture_release", "other"),
    ],
)
def test_rail_cache_invalidates_when_one_setting_changes(rail_cache, setting, changed_value):
    request, fetch = rail_cache
    builder.build_rail_graph(**request)
    builder.build_rail_graph(**{**request, setting: changed_value})
    assert fetch.call_count == 2


def test_rail_cache_rejects_one_path_for_both_files(rail_cache):
    request, _ = rail_cache
    with pytest.raises(ValueError, match="different paths"):
        builder.build_rail_graph(**{**request, "edges_output": request["nodes_output"]})
