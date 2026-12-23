use fastmob_core::preprocessing::h3_cluster::h3_connected_components;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::validate_coordinate_lengths;
use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array, h3_resolution,
    i32_results_into_arrow,
};

/// Cluster label of every row: connected components of neighbouring H3 cells, within each
/// user's range.
#[pyfunction]
pub fn h3_cluster_labels_arrow(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    group_ends: ArrowPyArray,
    resolution: u8,
    min_samples: usize,
) -> PyResult<ArrowPyArray> {
    let resolution = h3_resolution(resolution, "H3 resolution")?;
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    // Checked first: reading the null masks of columns of different lengths panics.
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes]);
    let ends = group_ends.as_usize_slice()?;
    let labels = py
        .detach(|| {
            h3_connected_components(
                arrow_values(&latitudes),
                arrow_values(&longitudes),
                ends,
                resolution,
                min_samples,
                valid_rows.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(i32_results_into_arrow(labels))
}
