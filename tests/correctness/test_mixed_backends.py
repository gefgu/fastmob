"""Staypoints and their location catalogue may come from different dataframe libraries."""

from __future__ import annotations

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from fastmob.core import Locations, Staypoints
from fastmob.measures.collective import build_stvd
from fastmob.measures.fitting import fit_visitation_law

BACKENDS = {
    "pandas": lambda frame: frame,
    "polars": pl.from_pandas,
    "pyarrow": lambda frame: pa.Table.from_pandas(frame, preserve_index=False),
}
MIXED = [(stays, places) for stays in BACKENDS for places in BACKENDS if stays != places]


def _columns(frame) -> dict:
    return nw.from_native(frame, eager_only=True).to_dict(as_series=False)


def _stays() -> pd.DataFrame:
    # "a" is at place 1 every night and at place 2 on a weekday morning; "b" at places 1 and 3.
    started = pd.to_datetime(
        ["2020-01-06 23:00", "2020-01-07 09:00", "2020-01-07 23:00", "2020-01-06 23:00", "2020-01-07 09:00"]
    )
    return pd.DataFrame(
        {
            "uid": ["a", "a", "a", "b", "b"],
            "location_id": [1, 2, 1, 1, 3],
            "lat": 0.0,
            "lng": [0.0, 0.01, 0.0, 0.0, 0.02],
            "started_at": started,
            "finished_at": started + pd.Timedelta(hours=1),
        }
    )


def _places() -> pd.DataFrame:
    return pd.DataFrame({"location_id": [1, 2, 3], "center_lat": [0.0] * 3, "center_lng": [0.0, 0.01, 0.02]})


@pytest.mark.parametrize(("stays_backend", "places_backend"), MIXED)
def test_stvd_and_visitation_data_join_a_catalogue_of_another_library(stays_backend, places_backend) -> None:
    stays = Staypoints(BACKENDS[stays_backend](_stays()))
    places = Locations(BACKENDS[places_backend](_places()), scope="global")

    volume = _columns(build_stvd(stays, places))
    law = _columns(fit_visitation_law(stays, locations=places, n_bins=2).data)

    assert set(zip(volume["location_id"], volume["center_lng"])) == {(1, 0.0), (2, 0.01), (3, 0.02)}
    assert sorted(zip(law["uid"], law["h3_cell"], law["n_staypoints"])) == [
        ("a", 1, 2),
        ("a", 2, 1),
        ("b", 1, 1),
        ("b", 3, 1),
    ]


@pytest.mark.parametrize(("stays_backend", "places_backend"), MIXED)
def test_validation_and_identification_across_libraries(stays_backend, places_backend) -> None:
    frame = BACKENDS[stays_backend](_stays())
    own = _stays()[["uid", "location_id", "lat", "lng"]].drop_duplicates(["uid", "location_id"])
    own = own.rename(columns={"lat": "center_lat", "lng": "center_lng"}).reset_index(drop=True)
    places = Locations(BACKENDS[places_backend](own), uid_col="uid")

    places.validate_staypoint_assignments(frame, user_id_col="uid", location_id_col="location_id")
    labelled = _columns(places.identify(Staypoints(frame)).df)

    assert sorted(zip(labelled["uid"], labelled["location_id"], labelled["purpose"])) == [
        ("a", 1, "home"),
        ("a", 2, "work"),
        ("b", 1, "home"),
        ("b", 3, "work"),
    ]
    short = Locations(BACKENDS[places_backend](own.iloc[1:]), uid_col="uid")
    with pytest.raises(ValueError, match="absent from the user-scoped"):
        short.validate_staypoint_assignments(frame, user_id_col="uid", location_id_col="location_id")


@pytest.mark.parametrize("stays_backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("name", [None, "row"], ids=["unnamed index", "named index"])
def test_a_catalogue_index_is_not_joined_as_a_column(stays_backend, name) -> None:
    stays = Staypoints(BACKENDS[stays_backend](_stays()))
    places = Locations(_places().set_axis(pd.Index([10, 20, 30], name=name)), scope="global")

    volume = _columns(build_stvd(stays, places))

    assert list(volume) == ["location_id", "time_bin", "mean_volume", "center_lat", "center_lng"]
