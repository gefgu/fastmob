use fastmob_core::measures::individual::maximum_distance::{
    maximum_distance_impl, maximum_distance_indexed_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{run_indexed_coordinate_arrow, run_presorted_coordinate_arrow};
use crate::utils::f64_results_into_arrow;

/// Longest single jump of each user (km). Rows are grouped and time-ordered.
#[pyfunction]
pub fn maximum_distance_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values =
        run_presorted_coordinate_arrow(py, latitudes, longitudes, ends, |coords, ends| {
            maximum_distance_impl(coords.latitudes, coords.longitudes, ends)
        })?
        .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}

/// [`maximum_distance_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn maximum_distance_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values = run_indexed_coordinate_arrow(py, latitudes, longitudes, indices, ends, |view| {
        maximum_distance_indexed_impl(
            view.coordinates.latitudes,
            view.coordinates.longitudes,
            view.indices,
            view.ends,
            view.valid_rows,
        )
    })?
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}
