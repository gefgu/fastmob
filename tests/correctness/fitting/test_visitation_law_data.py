"""The data, bins and fit behind `fit_visitation_law`, checked against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastmob.core import Locations, Staypoints
from fastmob.measures.fitting import fit_visitation_law
from fastmob.measures.fitting.visitation_law import (
    _bin_visitation_law,
    _fit_visitation_law_spectrum,
    _prepare_visitation_law_data,
    _visitation_law_curve,
)

# One degree along the equator on a sphere of the mean Earth radius.
DEGREE_KM = 6371.0088 * math.pi / 180


def _places(**kwargs) -> Locations:
    frame = pd.DataFrame({"location_id": [1, 2, 3], "center_lat": [0.0, 0.0, 0.0], "center_lng": [0.0, 0.01, 0.02]})
    return Locations(frame, **kwargs)


def _stays() -> pd.DataFrame:
    # "a" sleeps at place 1 and goes to place 2 on two days (twice on the first); "b" the same with place 3.
    return pd.DataFrame(
        {
            "uid": ["a"] * 4 + ["b"] * 3,
            "started_at": pd.to_datetime(
                [
                    "2020-01-01 23:00",
                    "2020-01-02 09:00",
                    "2020-01-02 15:00",
                    "2020-01-03 09:00",
                    "2020-01-01 23:00",
                    "2020-01-02 09:00",
                    "2020-01-03 09:00",
                ]
            ),
            "location_id": [1, 2, 2, 2, 1, 3, 3],
            # The catalogue's centres replace these.
            "lat": 50.0,
            "lng": 50.0,
        }
    )


@pytest.mark.parametrize("backend", [lambda f: f, pl.from_pandas], ids=["pandas", "polars"])
def test_data_at_global_locations(backend) -> None:
    data = _prepare_visitation_law_data(backend(_stays()), locations=_places())
    data = data if isinstance(data, pd.DataFrame) else data.to_pandas()
    rows = {(row.uid, row.h3_cell): (row.r_km, row.f, row.n_staypoints) for row in data.itertuples()}

    assert rows[("a", 1)] == (0.0, 1.0, 1)
    assert rows[("a", 2)] == pytest.approx((0.01 * DEGREE_KM, 2.0, 3), rel=1e-6)
    assert rows[("b", 3)] == pytest.approx((0.02 * DEGREE_KM, 2.0, 2), rel=1e-6)
    np.testing.assert_allclose(data["rf"], data["r_km"] * data["f"])


def test_a_stay_at_an_unknown_location_is_left_out_of_a_plain_frame() -> None:
    stays = _stays().assign(location_id=[1, 2, 2, 9, 1, 3, 3])

    data = _prepare_visitation_law_data(stays, locations=_places())

    assert data.set_index(["uid", "h3_cell"])["n_staypoints"].to_dict()[("a", 2)] == 2
    assert 9 not in data["h3_cell"].tolist()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"h3_resolution": 16}, "h3_resolution"),
        ({"h3_resolution": True}, "h3_resolution"),
        ({"start_night": 3, "end_night": 3}, "must differ"),
        ({"locations": _places(scope="user", uid_col=None)}, "requires global Locations"),
    ],
)
def test_data_arguments_are_checked(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        _prepare_visitation_law_data(_stays(), **kwargs)


def test_global_locations_need_the_location_column() -> None:
    with pytest.raises(ValueError, match="missing global location-ID column"):
        _prepare_visitation_law_data(_stays().drop(columns="location_id"), locations=_places())


@pytest.mark.parametrize(
    "stays",
    [_stays().assign(lat=np.nan, lng=np.nan), _stays().iloc[:0]],
    ids=["no coordinates", "no rows"],
)
def test_data_without_a_usable_stay_is_empty(stays) -> None:
    data = _prepare_visitation_law_data(stays)

    assert len(data) == 0
    assert list(data.columns) == ["uid", "h3_cell", "r_km", "f", "rf", "n_staypoints"]
    with pytest.raises(ValueError, match="At least two"):
        fit_visitation_law(stays)


def test_bins_hold_the_density_of_visitors() -> None:
    rows = pd.DataFrame(
        {
            "uid": [1, 2, 3],
            "h3_cell": [7, 7, 8],
            "r_km": [0.5, 0.5, 1.5],
            "f": [2.0, 2.0, 4.0],
            "rf": [1.0, 1.0, 6.0],
        }
    )

    rf, rho, _ = _bin_visitation_law(rows, n_bins=2)

    # Two visitors in the disc of 1 km (area pi), one in the ring from 1 to 2 km (area 3 pi).
    assert rho.tolist() == pytest.approx([2 / math.pi, 1 / (3 * math.pi)])
    assert rf[0] < rf[1]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"distance_bin_width_km": 0}, "distance_bin_width_km"), ({"n_bins": 0}, "n_bins")],
)
def test_bin_arguments_are_checked(kwargs, message) -> None:
    rows = pd.DataFrame({"uid": [1], "h3_cell": [7], "r_km": [0.5], "f": [1.0], "rf": [0.5]})

    with pytest.raises(ValueError, match=message):
        _bin_visitation_law(rows, **kwargs)


def test_bins_name_the_missing_columns() -> None:
    with pytest.raises(ValueError, match=r"\['r_km', 'rf'\]"):
        _bin_visitation_law(pd.DataFrame({"uid": [1], "h3_cell": [7], "f": [1.0]}))


def test_fit_recovers_an_exact_power_law_within_the_bounds() -> None:
    rf = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    rho = 5.0 * rf**-1.5
    rho[0], rho[-1] = 100.0, 100.0  # outliers the bounds leave out

    eta, mu, r2, curve_rf, curve_rho = _fit_visitation_law_spectrum(
        rf, rho, min_rf=1.0, max_rf=4.0, return_curve=True, n_curve_points=3
    )

    assert (eta, mu, r2) == pytest.approx((1.5, 5.0, 1.0))
    assert curve_rf.tolist() == pytest.approx([1.0, 2.0, 4.0])
    assert curve_rho.tolist() == pytest.approx((5.0 * np.array([1.0, 2.0, 4.0]) ** -1.5).tolist())


def test_fit_of_a_constant_density_is_exact() -> None:
    assert _fit_visitation_law_spectrum(np.array([1.0, 2.0]), np.array([3.0, 3.0])) == pytest.approx((0.0, 3.0, 1.0))


def test_fit_needs_two_different_rf_values() -> None:
    # A line through points at one rf has no slope; this used to return an arbitrary one.
    with pytest.raises(ValueError, match="identical"):
        _fit_visitation_law_spectrum(np.array([3.0, 3.0, 3.0]), np.array([1.0, 2.0, 3.0]))


@pytest.mark.parametrize(
    ("rho", "kwargs", "message"),
    [
        ([1.0], {}, "same shape"),
        ([1.0, 2.0], {"min_rf": 0.0}, "min_rf"),
        ([1.0, 2.0], {"max_rf": -1.0}, "max_rf"),
        ([1.0, np.nan], {}, "At least two"),
    ],
)
def test_fit_arguments_are_checked(rho, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        _fit_visitation_law_spectrum(np.array([1.0, 2.0]), np.array(rho), **kwargs)


def test_curve_needs_a_positive_value_and_two_points() -> None:
    with pytest.raises(ValueError, match="positive finite"):
        _visitation_law_curve(np.array([0.0, np.nan]), eta=1.0, mu=1.0)
    with pytest.raises(ValueError, match="n_points"):
        _visitation_law_curve(np.array([1.0, 2.0]), eta=1.0, mu=1.0, n_points=1)

    rf, rho = _visitation_law_curve(np.array([4.0, 4.0]), eta=0.5, mu=2.0)

    assert (rf.tolist(), rho.tolist()) == ([4.0], [1.0])


def test_staypoints_take_their_locations_from_the_catalogue() -> None:
    frame = _stays().assign(finished_at=lambda f: f["started_at"] + pd.Timedelta(minutes=10))

    data = _prepare_visitation_law_data(Staypoints(frame), locations=_places())

    assert data.set_index(["uid", "h3_cell"])["n_staypoints"].to_dict() == {
        ("a", 1): 1,
        ("a", 2): 3,
        ("b", 1): 1,
        ("b", 3): 2,
    }
