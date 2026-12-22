use fastmob_core::hierarchy::trips::{
    ToursResult, TriplegLengthsResult, TripsResult, tours_from_trips_impl,
    tripleg_lengths_attributed_impl, trips_from_timeline_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_bool_values, arrow_values, as_bool_array, as_complete_f64_array, as_i64_array,
    as_u8_array, as_u32_array, f64_results_into_arrow, i64_results_into_arrow,
    u32_results_into_arrow, u64_from_usize,
};

/// `(uid_codes, segment_ids, lengths_km)`, one row per tripleg.
type TriplegLengthsPyResult = (ArrowPyArray, ArrowPyArray, ArrowPyArray);

/// `(uid_codes, started_at_us, finished_at_us, origin_staypoint_ids,
/// destination_staypoint_ids, tripleg_offsets, tripleg_ids)`.
type TripsPyResult<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
);

/// `(uid_codes, started_at_us, finished_at_us, location_ids, journey_offsets,
/// journey_trip_ids)`.
type ToursPyResult<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
);

/// Length of every tripleg, from its positionfixes.
#[pyfunction]
pub fn tripleg_lengths_attributed(
    py: Python<'_>,
    uid_codes: ArrowPyArray,
    segment_ids: ArrowPyArray,
    is_stop: ArrowPyArray,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
) -> PyResult<TriplegLengthsPyResult> {
    let uid_codes = as_u32_array(uid_codes, "uid_codes")?;
    let segment_ids = as_i64_array(segment_ids, "segment_ids")?;
    let is_stop = as_bool_array(is_stop, "is_stop")?;
    let latitudes = as_complete_f64_array(latitudes, "latitudes")?;
    let longitudes = as_complete_f64_array(longitudes, "longitudes")?;
    let is_stop_values = arrow_bool_values(&is_stop);
    let result: TriplegLengthsResult = py
        .detach(|| {
            tripleg_lengths_attributed_impl(
                arrow_values(&uid_codes),
                arrow_values(&segment_ids),
                &is_stop_values,
                arrow_values(&latitudes),
                arrow_values(&longitudes),
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        u32_results_into_arrow(result.uid_codes),
        i64_results_into_arrow(result.segment_ids),
        f64_results_into_arrow(result.lengths_km),
    ))
}

fn trips_into_py(py: Python<'_>, result: TripsResult) -> TripsPyResult<'_> {
    (
        u32_results_into_arrow(result.uid_codes),
        i64_results_into_arrow(result.started_at_us),
        i64_results_into_arrow(result.finished_at_us),
        i64_results_into_arrow(result.origin_staypoint_ids),
        i64_results_into_arrow(result.destination_staypoint_ids),
        u64_from_usize(result.tripleg_offsets).into_pyarray(py),
        i64_results_into_arrow(result.tripleg_ids),
    )
}

/// Group each user's timeline of staypoints and triplegs into trips between activities.
#[pyfunction]
pub fn trips_from_timeline<'py>(
    py: Python<'py>,
    uid_codes: ArrowPyArray,
    kind_codes: ArrowPyArray,
    activity: ArrowPyArray,
    staypoint_ids: ArrowPyArray,
    tripleg_ids: ArrowPyArray,
    started_at_us: ArrowPyArray,
    finished_at_us: ArrowPyArray,
) -> PyResult<TripsPyResult<'py>> {
    let uid_codes = as_u32_array(uid_codes, "uid_codes")?;
    let kind_codes = as_u8_array(kind_codes, "kind_codes")?;
    let activity = as_bool_array(activity, "activity")?;
    let staypoint_ids = as_i64_array(staypoint_ids, "staypoint_ids")?;
    let tripleg_ids = as_i64_array(tripleg_ids, "tripleg_ids")?;
    let started_at_us = as_i64_array(started_at_us, "started_at_us")?;
    let finished_at_us = as_i64_array(finished_at_us, "finished_at_us")?;
    let activity_values = arrow_bool_values(&activity);
    let result = py
        .detach(|| {
            trips_from_timeline_impl(
                arrow_values(&uid_codes),
                arrow_values(&kind_codes),
                &activity_values,
                arrow_values(&staypoint_ids),
                arrow_values(&tripleg_ids),
                arrow_values(&started_at_us),
                arrow_values(&finished_at_us),
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(trips_into_py(py, result))
}

fn tours_into_py(py: Python<'_>, result: ToursResult) -> ToursPyResult<'_> {
    (
        u32_results_into_arrow(result.uid_codes),
        i64_results_into_arrow(result.started_at_us),
        i64_results_into_arrow(result.finished_at_us),
        i64_results_into_arrow(result.location_ids),
        u64_from_usize(result.journey_offsets).into_pyarray(py),
        i64_results_into_arrow(result.journey_trip_ids),
    )
}

/// Chain trips that return to their starting location into tours.
#[pyfunction]
pub fn tours_from_trips<'py>(
    py: Python<'py>,
    uid_codes: ArrowPyArray,
    trip_ids: ArrowPyArray,
    started_at_us: ArrowPyArray,
    finished_at_us: ArrowPyArray,
    origin_location_ids: ArrowPyArray,
    destination_location_ids: ArrowPyArray,
) -> PyResult<ToursPyResult<'py>> {
    let uid_codes = as_u32_array(uid_codes, "uid_codes")?;
    let trip_ids = as_i64_array(trip_ids, "trip_ids")?;
    let started_at_us = as_i64_array(started_at_us, "started_at_us")?;
    let finished_at_us = as_i64_array(finished_at_us, "finished_at_us")?;
    let origin_location_ids = as_i64_array(origin_location_ids, "origin_location_ids")?;
    let destination_location_ids =
        as_i64_array(destination_location_ids, "destination_location_ids")?;
    let result = py
        .detach(|| {
            tours_from_trips_impl(
                arrow_values(&uid_codes),
                arrow_values(&trip_ids),
                arrow_values(&started_at_us),
                arrow_values(&finished_at_us),
                arrow_values(&origin_location_ids),
                arrow_values(&destination_location_ids),
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(tours_into_py(py, result))
}
