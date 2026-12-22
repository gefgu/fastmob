use fastmob_core::measures::individual::home_location::{
    home_location_from_ends_impl, home_location_indexed_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_timed_coordinate_arrow, run_presorted_timed_coordinate_arrow,
};
use crate::utils::f64_results_into_arrow;

/// Most visited night-time location of each user, as `(lats, lngs)`.
///
/// `hours` is the hour of day of each row; night is `hour >= start_night` or
/// `hour < end_night`. A user with no night-time row falls back to all their rows.
#[pyfunction]
pub fn home_location_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    hours: ArrowPyArray,
    ends: ArrowPyArray,
    start_night: f64,
    end_night: f64,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let (lats, lngs) = run_presorted_timed_coordinate_arrow(
        py,
        latitudes,
        longitudes,
        hours,
        ends,
        |coords, ends| {
            home_location_from_ends_impl(
                coords.latitudes,
                coords.longitudes,
                coords.times,
                ends,
                start_night,
                end_night,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok((f64_results_into_arrow(lats), f64_results_into_arrow(lngs)))
}

/// [`home_location_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn home_location_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    hours: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    start_night: f64,
    end_night: f64,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let (lats, lngs) = run_indexed_timed_coordinate_arrow(
        py,
        latitudes,
        longitudes,
        hours,
        indices,
        ends,
        |view| {
            home_location_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                start_night,
                end_night,
                view.valid_rows,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok((f64_results_into_arrow(lats), f64_results_into_arrow(lngs)))
}
