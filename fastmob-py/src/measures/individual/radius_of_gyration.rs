use fastmob_core::measures::individual::radius_of_gyration::{
    radius_of_gyration_indexed_impl, radius_of_gyration_presorted_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{run_indexed_coordinate_arrow, run_presorted_coordinate_arrow};
use crate::utils::f64_results_into_arrow;

/// `(radius_km, is_valid)`, one value per user.
type PyRogResult<'py> = (ArrowPyArray, Bound<'py, PyArray1<bool>>);

/// Radius of gyration of each user's points (km). Each user's rows are contiguous.
#[pyfunction]
pub fn radius_of_gyration_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PyRogResult<'py>> {
    let (values, validity) =
        run_presorted_coordinate_arrow(py, latitudes, longitudes, ends, |coords, ends| {
            radius_of_gyration_presorted_impl(coords.latitudes, coords.longitudes, ends)
        })?;
    Ok((f64_results_into_arrow(values), validity.into_pyarray(py)))
}

/// [`radius_of_gyration_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn radius_of_gyration_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PyRogResult<'py>> {
    let (values, validity) =
        run_indexed_coordinate_arrow(py, latitudes, longitudes, indices, ends, |view| {
            radius_of_gyration_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.indices,
                view.ends,
                view.valid_rows,
            )
        })?;
    Ok((f64_results_into_arrow(values), validity.into_pyarray(py)))
}
