use fastmob_core::measures::individual::radius_of_gyration::radius_of_gyration_grouped_impl;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::validate_coordinate_lengths;
use crate::utils::{
    arrow_valid_rows, arrow_values, as_nullable_f64_array, as_u32_array, f64_results_into_arrow,
};

/// `(radius_km, is_valid)`, one value per user.
type PyRogResult<'py> = (ArrowPyArray, Bound<'py, PyArray1<bool>>);

/// Radius of gyration of each user, from user codes instead of row indices: `codes` is the user
/// of each row, below `num_groups`, or None when all rows are one user's.
#[pyfunction]
#[pyo3(signature = (latitudes, longitudes, codes, num_groups))]
pub fn radius_of_gyration_grouped<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    codes: Option<ArrowPyArray>,
    num_groups: usize,
) -> PyResult<PyRogResult<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let codes = codes
        .map(|codes| as_u32_array(codes, "codes"))
        .transpose()?;
    let codes = codes.as_ref().map(arrow_values);
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let (values, validity) = py
        .detach(|| {
            radius_of_gyration_grouped_impl(lats, lngs, codes, num_groups, valid_rows.as_deref())
        })
        .map_err(PyValueError::new_err)?;
    Ok((f64_results_into_arrow(values), validity.into_pyarray(py)))
}
