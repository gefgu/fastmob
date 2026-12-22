use fastmob_core::measures::individual::k_radius_of_gyration::{
    k_radius_of_gyration_from_ends_impl, k_radius_of_gyration_indexed_impl,
    k_radius_of_gyration_km as core_k_rog_km,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_timed_coordinate_arrow_ms, run_presorted_timed_coordinate_arrow_ms,
};
use crate::utils::f64_results_into_arrow;

/// Radius of gyration (km) over one user's `k` most visited places, from `(lat, lng)` pairs
/// and their visit counts.
#[pyfunction]
pub fn k_radius_of_gyration_km(
    coords: Vec<(f64, f64)>,
    visit_counts: Vec<u64>,
    k: usize,
) -> PyResult<f64> {
    core_k_rog_km(coords, visit_counts, k).map_err(PyValueError::new_err)
}

/// k-radius of gyration of every user. Each user's rows are contiguous.
#[pyfunction]
pub fn k_radius_of_gyration_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    k: usize,
) -> PyResult<ArrowPyArray> {
    let values = run_presorted_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        ends,
        |coords, ends| {
            k_radius_of_gyration_from_ends_impl(
                coords.latitudes,
                coords.longitudes,
                coords.times,
                ends,
                k,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}

/// [`k_radius_of_gyration_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn k_radius_of_gyration_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    k: usize,
) -> PyResult<ArrowPyArray> {
    let values = run_indexed_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        indices,
        ends,
        |view| {
            k_radius_of_gyration_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                k,
                view.valid_rows,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}
