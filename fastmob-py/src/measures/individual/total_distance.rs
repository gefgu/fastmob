use fastmob_core::measures::individual::total_distance::total_distance_indexed_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::run_indexed_coordinate_arrow;
use crate::utils::f64_results_into_arrow;

/// Total distance travelled by each user (km). Each user's rows are read through `indices`, in
/// time order.
#[pyfunction]
pub fn total_distance_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values = run_indexed_coordinate_arrow(py, latitudes, longitudes, indices, ends, |view| {
        total_distance_indexed_impl(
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
