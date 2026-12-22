use std::str::FromStr;

use fastmob_core::trajectory::smooth::{
    SmoothConfig as CoreSmoothConfig, SmoothMethod, smooth_trajectory_indexed_impl,
    smooth_trajectory_presorted_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_timed_coordinate_arrow_ms, run_presorted_timed_coordinate_arrow_ms,
};
use crate::utils::f64_results_into_arrow;

/// Settings of trajectory smoothing.
#[pyclass(name = "SmoothConfig", from_py_object)]
#[derive(Clone, Copy)]
pub struct PySmoothConfig(pub CoreSmoothConfig);

#[pymethods]
impl PySmoothConfig {
    #[new]
    #[pyo3(signature = (method="kalman_cv", process_noise_std_km=0.05, measurement_noise_std_km=0.1))]
    fn new(
        method: &str,
        process_noise_std_km: f64,
        measurement_noise_std_km: f64,
    ) -> PyResult<Self> {
        let method = SmoothMethod::from_str(method).map_err(PyValueError::new_err)?;
        Ok(PySmoothConfig(CoreSmoothConfig::new(
            method,
            process_noise_std_km,
            measurement_noise_std_km,
        )))
    }
}

/// `(latitudes, longitudes)`.
type SmoothOutput = (ArrowPyArray, ArrowPyArray);

/// Smooth every user's trajectory.
#[pyfunction]
pub fn smooth_trajectory_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: ArrowPyArray,
    ends: ArrowPyArray,
    config: PySmoothConfig,
) -> PyResult<SmoothOutput> {
    let (lats, lngs) = run_indexed_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |view| {
            smooth_trajectory_indexed_impl(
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
    Ok((f64_results_into_arrow(lats), f64_results_into_arrow(lngs)))
}

/// [`smooth_trajectory_indexed`] when rows are grouped by user and time-ordered.
#[pyfunction]
pub fn smooth_trajectory_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    config: PySmoothConfig,
) -> PyResult<SmoothOutput> {
    let (lats, lngs) = run_presorted_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        ends,
        |view, ends| {
            smooth_trajectory_presorted_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                ends,
                &config.0,
            )
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok((f64_results_into_arrow(lats), f64_results_into_arrow(lngs)))
}
