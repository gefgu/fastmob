"""Constants shared by more than one fastmob module.

A constant used by a single module stays in that module. This one imports nothing, so any module can use it.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Candidate names for column auto-detection, in order of preference.
# Modules import these rather than defining their own lists.
# ---------------------------------------------------------------------------

DATETIME_CANDIDATES: list[str] = ["datetime", "check-in_time", "timestamp", "time"]
TIMESTAMP_CANDIDATES: list[str] = ["start_timestamp", "timestamp", "datetime"]
END_TIMESTAMP_CANDIDATES: list[str] = ["end_timestamp", "end_time"]
LAT_CANDIDATES: list[str] = ["lat", "latitude"]
LNG_CANDIDATES: list[str] = ["lng", "lon", "longitude", "long"]
UID_CANDIDATES: list[str] = ["uid", "user", "user_id"]
USER_ID_CANDIDATES: list[str] = ["user_id", "uid", "agent_id", "user"]
LOCATION_CANDIDATES: list[str] = ["location_id", "area", "venueId", "location"]
LOCATION_TYPE_CANDIDATES: list[str] = ["location_type", "purpose", "activity"]
PURPOSE_CANDIDATES: list[str] = ["purpose", "activity", "location_type"]
ACTIVITY_CANDIDATES: list[str] = ["purpose", "activity", "act", "location_type"]
DAY_CANDIDATES: list[str] = ["day_of_week", "day", "weekday"]
DURATION_CANDIDATES: list[str] = ["duration_steps", "duration_minutes", "duration"]
ORIGIN_CANDIDATES: list[str] = ["origin_area", "Origin_Area", "area_o", "ORIGIN_AREA"]
DEST_CANDIDATES: list[str] = ["destination_area", "Dest_Area", "area_d", "DESTINATION_AREA"]
FLOW_CANDIDATES: list[str] = ["count", "flows", "weight", "trips"]

# ---------------------------------------------------------------------------
# Column names fastmob itself reads and writes.
# ---------------------------------------------------------------------------

UID = "uid"
DATETIME = "datetime"
TILE_ID = "tile_id"
ORIGIN = "origin"
DESTINATION = "destination"
FLOW = "flow"
RELEVANCE = "relevance"
TOT_OUTFLOW = "tot_outflow"

# Temporary column that lets a sorted frame be put back in the caller's row order.
ROW_ORDER_COL = "__fastmob_row_order__"

# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

# i64::MIN stands for "null" in int64 data, which a NumPy-backed column cannot express. No real Unix-millisecond
# timestamp or row id takes this value, and the Rust kernels read it back as missing.
NULL_I64 = -(2**63)

# The H3 index of a row without a cell, as the kernels mark it.
NO_CELL = 2**64 - 1

SECONDS_PER_DAY = 86_400
MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000

# Longitude/latitude in degrees (WGS 84), the CRS of every coordinate column.
DEFAULT_CRS = "EPSG:4326"

# Bucket length for `dt.truncate`, keyed by the calendar unit callers name ("hour", "day", ...).
TEMPORAL_TRUNCATE_UNITS: dict[str, str] = {"hour": "1h", "day": "1d", "week": "1w", "month": "1mo", "year": "1y"}

# ---------------------------------------------------------------------------
# Road, rail and walking speeds for Overture Maps transportation segments, applied where a segment has no
# `speed_limits`. Typical free-flow speeds in km/h, keyed by Overture `class`.
# ---------------------------------------------------------------------------

DEFAULT_SPEED_KMH_BY_CLASS: dict[str, float] = {
    "motorway": 110.0,
    "trunk": 90.0,
    "primary": 70.0,
    "secondary": 55.0,
    "tertiary": 40.0,
    "unclassified": 35.0,
    "residential": 30.0,
    "living_street": 15.0,
    "service": 20.0,
}

DRIVABLE_CLASSES: tuple[str, ...] = tuple(DEFAULT_SPEED_KMH_BY_CLASS)

# "80% of the speed limit" per the car-only, no-traffic routing model.
CAR_SPEED_FACTOR = 0.8

DEFAULT_RAIL_CLASSES: list[str] = ["subway", "tram", "light_rail", "monorail", "standard_gauge"]
DEFAULT_RAIL_SPEED_KMH_BY_CLASS: dict[str, float] = {
    "subway": 35.0,
    "tram": 22.0,
    "light_rail": 30.0,
    "monorail": 28.0,
    "standard_gauge": 45.0,
}

# Pedestrian networks: every class a person can walk on (not motorways or trunk roads) at a fixed walking pace.
WALKABLE_CLASSES: tuple[str, ...] = (
    "pedestrian",
    "footway",
    "steps",
    "path",
    "cycleway",
    "track",
    "living_street",
    "residential",
    "service",
    "unclassified",
    "tertiary",
    "secondary",
    "primary",
)
DEFAULT_WALK_SPEED_KMH = 5.04  # 1.4 m/s

# ---------------------------------------------------------------------------
# Foursquare check-in datasets (`fastmob.data`)
# ---------------------------------------------------------------------------

FOURSQUARE_COLUMN_NAMES: list[str] = [
    "user_id",
    "venue_id",
    "venue_category_id",
    "venue_category_name",
    "latitude",
    "longitude",
    "tz_offset",
    "datetime",
]
FOURSQUARE_TIMESTAMP_FORMAT = "%a %b %d %H:%M:%S %z %Y"
