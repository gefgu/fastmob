use std::str::FromStr;

use fastmob_core::trajectory::interpolate_at::{
    PositionQueryMethod, interpolate_at_indexed_impl, interpolate_at_presorted_impl,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_timed_coordinate_arrow_ms, run_presorted_timed_coordinate_arrow_ms,
};
use crate::utils::f64_results_into_arrow;

/// `(latitudes, longitudes, is_valid)`.
type InterpolateAtOutput<'py> = (ArrowPyArray, ArrowPyArray, Bound<'py, PyArray1<bool>>);

fn interpolate_at_into_py(
    py: Python<'_>,
    (lats, lngs, valid): (Vec<f64>, Vec<f64>, Vec<bool>),
) -> InterpolateAtOutput<'_> {
    (
        f64_results_into_arrow(lats),
        f64_results_into_arrow(lngs),
        valid.into_pyarray(py),
    )
}

/// Position of every user at each of the query times (seconds).
#[pyfunction]
pub fn interpolate_at_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: ArrowPyArray,
    ends: ArrowPyArray,
    query_times_s: PyReadonlyArray1<'py, f64>,
    method: &str,
) -> PyResult<InterpolateAtOutput<'py>> {
    let query_times_s = query_times_s.as_slice()?;
    let method = PositionQueryMethod::from_str(method).map_err(PyValueError::new_err)?;
    let positions = run_indexed_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |view| {
            interpolate_at_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                view.valid_rows,
                query_times_s,
                method,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(interpolate_at_into_py(py, positions))
}

/// [`interpolate_at_indexed`] when rows are grouped by user and time-ordered.
#[pyfunction]
pub fn interpolate_at_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    query_times_s: PyReadonlyArray1<'py, f64>,
    method: &str,
) -> PyResult<InterpolateAtOutput<'py>> {
    let query_times_s = query_times_s.as_slice()?;
    let method = PositionQueryMethod::from_str(method).map_err(PyValueError::new_err)?;
    let positions = run_presorted_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        ends,
        |view, ends| {
            interpolate_at_presorted_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                ends,
                query_times_s,
                method,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(interpolate_at_into_py(py, positions))
}
