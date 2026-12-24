use std::str::FromStr;

use fastmob_core::trajectory::interpolate::{
    InterpolationConfig as CoreInterpolationConfig, InterpolationMethod,
    interpolate_trajectory_indexed_impl, interpolate_trajectory_presorted_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_timed_coordinate_arrow_ms, run_presorted_timed_coordinate_arrow_ms,
};
use crate::utils::{f64_results_into_arrow, seconds_into_ms_arrow, u64_from_usize};

/// Settings of trajectory interpolation.
#[pyclass(name = "InterpolationConfig", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyInterpolationConfig(pub CoreInterpolationConfig);

#[pymethods]
impl PyInterpolationConfig {
    #[new]
    #[pyo3(signature = (method="linear", sampling_rate_s=3600.0, max_speed_kmh=300.0, step_std_km=0.01, seed=0))]
    fn new(
        method: &str,
        sampling_rate_s: f64,
        max_speed_kmh: f64,
        step_std_km: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let method = InterpolationMethod::from_str(method).map_err(PyValueError::new_err)?;
        Ok(PyInterpolationConfig(CoreInterpolationConfig::new(
            method,
            sampling_rate_s,
            max_speed_kmh,
            step_std_km,
            seed,
        )))
    }
}

/// `(latitudes, longitudes, timestamps_ms, user_indices)`.
type InterpolateOutput<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
);

fn interpolated_into_py(
    py: Python<'_>,
    (lats, lngs, times_s, user_indices): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>),
) -> InterpolateOutput<'_> {
    (
        f64_results_into_arrow(lats),
        f64_results_into_arrow(lngs),
        seconds_into_ms_arrow(times_s),
        u64_from_usize(user_indices).into_pyarray(py),
    )
}

/// Resample every user's trajectory.
#[pyfunction]
pub fn interpolate_trajectory_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: ArrowPyArray,
    ends: ArrowPyArray,
    config: PyInterpolationConfig,
) -> PyResult<InterpolateOutput<'py>> {
    let points = run_indexed_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |view| {
            interpolate_trajectory_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                view.valid_rows,
                &config.0,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(interpolated_into_py(py, points))
}

/// [`interpolate_trajectory_indexed`] when rows are grouped by user and time-ordered.
#[pyfunction]
pub fn interpolate_trajectory_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    config: PyInterpolationConfig,
) -> PyResult<InterpolateOutput<'py>> {
    let points = run_presorted_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        ends,
        |view, ends| {
            interpolate_trajectory_presorted_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                ends,
                &config.0,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(interpolated_into_py(py, points))
}
