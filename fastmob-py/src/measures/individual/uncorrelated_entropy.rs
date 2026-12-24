use fastmob_core::measures::individual::uncorrelated_entropy::{
    uncorrelated_entropy_indexed_impl, uncorrelated_entropy_presorted_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{run_indexed_coordinate_arrow, validate_coordinate_lengths};
use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array,
    f64_results_into_arrow,
};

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

/// [`uncorrelated_entropy_indexed`] for rows grouped by user, skipping the same invalid points.
#[pyfunction]
pub fn uncorrelated_entropy_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    normalize: bool,
) -> PyResult<ArrowPyArray> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let ends = ends.as_usize_slice()?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let values = py
        .detach(|| {
            uncorrelated_entropy_presorted_impl(lats, lngs, ends, normalize, valid_rows.as_deref())
        })
        .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}
