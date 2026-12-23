use std::str::FromStr;

use fastmob_core::preprocessing::simplify::{
    SimplifyConfig as CoreSimplifyConfig, SimplifyMethod, simplify_trajectory_impl,
    simplify_trajectory_indexed_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    TimedRows, run_ranges_timed_coordinate_arrow, run_timed_coordinate_rows_arrow_ms,
};
use crate::utils::bool_results_into_arrow;

/// Settings of trajectory simplification.
#[pyclass(name = "SimplifyConfig", from_py_object)]
#[derive(Clone, Copy)]
pub struct PySimplifyConfig(pub CoreSimplifyConfig);

#[pymethods]
impl PySimplifyConfig {
    #[new]
    #[pyo3(signature = (method="douglas_peucker", epsilon_km=0.001, min_distance_km=0.01, min_time_delta_s=60.0))]
    fn new(
        method: &str,
        epsilon_km: f64,
        min_distance_km: f64,
        min_time_delta_s: f64,
    ) -> PyResult<Self> {
        let method = SimplifyMethod::from_str(method).map_err(PyValueError::new_err)?;
        Ok(PySimplifyConfig(CoreSimplifyConfig::new(
            method,
            epsilon_km,
            min_distance_km,
            min_time_delta_s,
        )))
    }

    #[getter]
    fn epsilon_km(&self) -> f64 {
        self.0.epsilon_km
    }
    #[setter]
    fn set_epsilon_km(&mut self, v: f64) {
        self.0.epsilon_km = v;
    }
    #[getter]
    fn min_distance_km(&self) -> f64 {
        self.0.min_distance_km
    }
    #[setter]
    fn set_min_distance_km(&mut self, v: f64) {
        self.0.min_distance_km = v;
    }
    #[getter]
    fn min_time_delta_s(&self) -> f64 {
        self.0.min_time_delta_s
    }
    #[setter]
    fn set_min_time_delta_s(&mut self, v: f64) {
        self.0.min_time_delta_s = v;
    }
}

/// Keep mask of simplification for rows grouped by user; `ranges` are each user's `(start, end)`.
///
/// # Warning
///
/// `ranges` and column lengths are not validated here. `fastmob-core` 0.3.1 panics (Python gets
/// a `PanicException`) on overlapping, reversed or out-of-bounds ranges before writing anything,
/// and on a column shorter than `latitudes`; a longer one is not reported. The `fastmob` package
/// does not call this function: validate the input before it does.
#[pyfunction]
pub fn simplify_trajectory_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_s: ArrowPyArray,
    ranges: Vec<(usize, usize)>,
    config: PySimplifyConfig,
) -> PyResult<ArrowPyArray> {
    let keep_mask =
        run_ranges_timed_coordinate_arrow(py, latitudes, longitudes, timestamps_s, |view| {
            simplify_trajectory_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                &ranges,
                &config.0,
            )
        })?;
    Ok(bool_results_into_arrow(keep_mask))
}

/// [`simplify_trajectory_presorted`] for rows reached through `sorted_indices`, with timestamps in
/// milliseconds.
///
/// Without `sorted_indices`, rows are grouped by user with no null and no non-finite value (and,
/// for the timed kernels, in time order unless stored order is wanted): they are read in place.
#[pyfunction]
pub fn simplify_trajectory_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    config: PySimplifyConfig,
) -> PyResult<ArrowPyArray> {
    let keep_mask = run_timed_coordinate_rows_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |rows| match rows {
            TimedRows::Indexed(view) => simplify_trajectory_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                view.valid_rows,
                &config.0,
            ),
            TimedRows::InPlace(view, ranges) => simplify_trajectory_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                ranges,
                &config.0,
            ),
        },
    )?;
    Ok(bool_results_into_arrow(keep_mask))
}
