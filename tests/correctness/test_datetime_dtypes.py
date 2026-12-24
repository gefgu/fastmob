"""Datetimes may be time-zone aware, strings or pyarrow-backed pandas columns.

Every public call must work with them and give the same values as with plain naive datetimes.
"""

from __future__ import annotations

import datetime as dt
import re
import warnings
from functools import cached_property, partial

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob import preprocessing, privacy
from fastmob.core import Positionfixes, Staypoints
from fastmob.measures import collective, individual

from tests.golden import snapshot

VARIANTS = ["tz-pandas", "tz-polars", "tz-pyarrow", "string-pandas", "string-polars", "string-pyarrow", "arrowdtype"]
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _to_variant(df: pd.DataFrame, variant: str):
    """Return ``df`` with its datetimes as the variant says; the clock times stay the same."""
    kind, _, backend = variant.partition("-")
    if kind == "arrowdtype":
        return df.convert_dtypes(dtype_backend="pyarrow")
    df = df.copy()
    for column in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[column]):
            continue
        if kind == "tz":
            df[column] = df[column].dt.tz_localize("Asia/Tokyo")
        elif kind == "string":
            df[column] = df[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    if backend == "polars":
        return pl.from_pandas(df)
    if backend == "pyarrow":
        return pa.Table.from_pandas(df, preserve_index=False)
    return df


class _Frames(snapshot._Context):
    """The golden fixtures with their datetimes turned into the given variant."""

    def __init__(self, variant: str):
        super().__init__("presorted")
        self.variant = variant

    def _frame(self, df):
        return _to_variant(df, self.variant)

    @cached_property
    def events(self):
        # The golden fixture skips `_frame`; aware fixes need aware events.
        return self._frame(snapshot._Context("presorted").events)

    @cached_property
    def staypoints(self):
        frame = snapshot._visits().rename(columns={"datetime": "started_at", "end_datetime": "finished_at"})
        return Staypoints(self._frame(frame[["uid", "lat", "lng", "started_at", "finished_at"]]))


def _baseline(variant: str) -> str:
    """The plain-datetime variant on the same backend."""
    backend = variant.partition("-")[2] or "pandas"
    return f"naive-{backend}"


def _values(result):
    """Sorted rows of a result with every datetime masked: zone and type are expected to differ."""

    def normalise(value):
        if isinstance(value, dict) and "rows" in value:
            rows = [normalise(row) for row in value["rows"]]
            return {"columns": value["columns"], "rows": sorted(rows, key=repr)}
        if isinstance(value, dict):
            return {key: normalise(item) for key, item in value.items() if key != "arrow"}
        if isinstance(value, list):
            return [normalise(item) for item in value]
        if isinstance(value, (dt.date, pd.Timestamp)) or (isinstance(value, str) and _DATE.match(value)):
            return "<time>"
        return value

    return normalise(snapshot._plain(result))


def _call(fn, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _values(fn(data))


def _skip_known_difference(name: str, variant: str) -> None:
    """Skip what is expected to differ."""
    if name.startswith("interpolate_at") and variant.startswith("tz"):
        pytest.skip("the query times of this call are naive, which is a different instant in an aware frame")
    if name == "match_trajectory" and variant.startswith("string"):
        pytest.skip("match_trajectory reads its datetime column as documented: date strings count as no time")


CONTEXT_CALLS = {
    name: call
    for name, call in snapshot._context_calls().items()
    if not name.startswith(("common_part", "compare", "wasser"))
}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", snapshot._traj_calls())
def test_trajectory_call_accepts_datetime_type(name, variant):
    fn = snapshot._traj_calls()[name]
    _skip_known_difference(name, variant)
    try:
        expected = _call(fn, _Frames(_baseline(variant)).dwell)
    except Exception:  # noqa: BLE001 - what plain datetimes cannot do either is not about datetime types
        pytest.skip("fails with plain datetimes too")

    assert _call(fn, _Frames(variant).dwell) == expected


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", CONTEXT_CALLS)
def test_other_call_accepts_datetime_type(name, variant):
    fn = CONTEXT_CALLS[name]
    _skip_known_difference(name, variant)
    try:
        expected = _call(fn, _Frames(_baseline(variant)))
    except Exception:  # noqa: BLE001 - as above
        pytest.skip("fails with plain datetimes too")

    assert _call(fn, _Frames(variant)) == expected


@pytest.mark.parametrize("variant", ["tz-pandas", "tz-polars", "tz-pyarrow"])
@pytest.mark.parametrize(
    "call",
    [
        individual.home_location,
        individual.work_location,
        individual.max_distance_from_home,
        collective.homes_per_location,
    ],
)
def test_time_of_day_is_the_local_clock_time(call, variant):
    """A home is where the user is at night in their own time zone, not in UTC."""
    df = snapshot._dwell()

    assert _call(call, _to_variant(df, variant)) == _call(call, _to_variant(df, _baseline(variant)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_hierarchy_from_positionfixes_to_tours(variant):
    def chain(data):
        fixes = Positionfixes(data)
        staypoints = fixes.generate_staypoints().create_activity_flag()
        trips = fixes.generate_triplegs(staypoints).generate_trips(staypoints)
        _, with_locations = staypoints.generate_user_locations()
        return [len(staypoints.df), len(trips.df), len(trips.generate_tours(with_locations).df)]

    assert _call(chain, _to_variant(snapshot._dwell(), variant)) == _call(
        chain, _to_variant(snapshot._dwell(), _baseline(variant))
    )


def test_weekly_visits_of_a_pyarrow_backed_frame():
    df = snapshot._dwell().convert_dtypes(dtype_backend="pyarrow")
    result = collective.visits_per_time_unit(df, freq="1W")

    assert result.columns.tolist() == ["datetime", "n_visits"]
    assert result["n_visits"].sum() == len(df)


def test_string_datetimes_are_simplified_like_datetimes():
    df = snapshot._dwell()
    kept = preprocessing.simplify(_to_variant(df, "string-pandas"), is_sorted=True)

    assert kept.index.tolist() == preprocessing.simplify(df, is_sorted=True).index.tolist()


@pytest.mark.parametrize("force_instances", [False, True])
@pytest.mark.parametrize("variant", VARIANTS)
def test_time_risk_accepts_datetime_type(variant, force_instances):
    # Not among the golden calls, and the one attack that reads the time of each visit.
    call = partial(privacy.location_time_risk, knowledge_length=2, h3_resolution=8, force_instances=force_instances)
    df = snapshot._dwell()

    assert _call(call, _to_variant(df, variant)) == _call(call, _to_variant(df, _baseline(variant)))
