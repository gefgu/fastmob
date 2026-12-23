use fastmob_core::measures::individual::jump_lengths::{
    jump_lengths_indexed_impl, jump_lengths_km as core_jump_lengths_km, jump_lengths_presorted_impl,
};
use fastmob_core::utils::validate_indexed_ends_u64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{run_presorted_coordinate_arrow, validate_coordinate_lengths};
use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array,
    f64_results_into_arrow, u64_from_usize,
};

/// `(starts, ends, lengths_km)`: user `i` owns `lengths_km[starts[i]..ends[i]]`.
type PyJumpLengths<'py> = (
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
);

fn jump_lengths_into_py(
    py: Python<'_>,
    (starts, ends, values): (Vec<usize>, Vec<usize>, Vec<f64>),
) -> PyJumpLengths<'_> {
    (
        u64_from_usize(starts).into_pyarray(py),
        u64_from_usize(ends).into_pyarray(py),
        f64_results_into_arrow(values),
    )
}

/// Distances (km) between consecutive points of one trajectory given as plain lists.
#[pyfunction]
pub fn jump_lengths_km(latitudes: Vec<f64>, longitudes: Vec<f64>) -> PyResult<Vec<f64>> {
    core_jump_lengths_km(latitudes, longitudes).map_err(PyValueError::new_err)
}

/// Jump lengths of every user. Rows are grouped and time-ordered.
#[pyfunction]
pub fn jump_lengths_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PyJumpLengths<'py>> {
    let jumps = run_presorted_coordinate_arrow(py, latitudes, longitudes, ends, |coords, ends| {
        jump_lengths_presorted_impl(coords.latitudes, coords.longitudes, ends)
    })?
    .map_err(PyValueError::new_err)?;
    Ok(jump_lengths_into_py(py, jumps))
}

/// [`jump_lengths_presorted`] for rows reached through `indices`.
///
/// Reads `indices` and `ends` as `u64` without copying them, so it does not use the shared
/// indexed adapter.
#[pyfunction]
pub fn jump_lengths_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PyJumpLengths<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let indices = indices.as_u64_slice()?;
    let ends = ends.as_u64_slice()?;
    validate_indexed_ends_u64(latitudes.len(), indices, ends).map_err(PyValueError::new_err)?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let jumps = py
        .detach(|| jump_lengths_indexed_impl(lats, lngs, indices, ends, valid_rows.as_deref()))
        .map_err(PyValueError::new_err)?;
    Ok(jump_lengths_into_py(py, jumps))
}
