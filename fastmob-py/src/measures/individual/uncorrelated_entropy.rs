use fastmob_core::measures::individual::uncorrelated_entropy::uncorrelated_entropy_indexed_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::run_indexed_coordinate_arrow;
use crate::utils::f64_results_into_arrow;

/// Entropy of each user's location visit frequencies, ignoring visit order.
#[pyfunction]
pub fn uncorrelated_entropy_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    normalize: bool,
) -> PyResult<ArrowPyArray> {
    let values = run_indexed_coordinate_arrow(py, latitudes, longitudes, indices, ends, |view| {
        uncorrelated_entropy_indexed_impl(
            view.coordinates.latitudes,
            view.coordinates.longitudes,
            view.indices,
            view.ends,
            normalize,
            view.valid_rows,
        )
    })?
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}
