use fastmob_core::measures::individual::max_distance_from_point::{
    max_distance_from_point_from_ends_impl, max_distance_from_point_indexed_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_group_coordinate_arrow, run_presorted_group_coordinate_arrow,
};
use crate::utils::f64_results_into_arrow;

/// Farthest distance of each user's points from that user's reference point (usually home).
///
/// `home_lats`/`home_lngs` hold one point per user; each user's rows are contiguous.
#[pyfunction]
pub fn max_distance_from_point_presorted(
    py: Python<'_>,
    home_lats: ArrowPyArray,
    home_lngs: ArrowPyArray,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values = run_presorted_group_coordinate_arrow(
        py,
        home_lats,
        home_lngs,
        latitudes,
        longitudes,
        ends,
        |coords, ends| {
            max_distance_from_point_from_ends_impl(
                coords.group_latitudes,
                coords.group_longitudes,
                coords.row_latitudes,
                coords.row_longitudes,
                ends,
                coords.valid_rows,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}

/// [`max_distance_from_point_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn max_distance_from_point_indexed(
    py: Python<'_>,
    home_lats: ArrowPyArray,
    home_lngs: ArrowPyArray,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values = run_indexed_group_coordinate_arrow(
        py,
        home_lats,
        home_lngs,
        latitudes,
        longitudes,
        indices,
        ends,
        |view| {
            max_distance_from_point_indexed_impl(
                view.coordinates.group_latitudes,
                view.coordinates.group_longitudes,
                view.coordinates.row_latitudes,
                view.coordinates.row_longitudes,
                view.indices,
                view.ends,
                view.coordinates.valid_rows,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}
