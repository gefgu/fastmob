use std::str::FromStr;

use fastmob_core::preprocessing::outliers::{
    OutlierConfig as CoreOutlierConfig, OutlierMethod, outlier_trajectory_impl,
    outlier_trajectory_indexed_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    TimedRows, run_ranges_timed_coordinate_arrow, run_timed_coordinate_rows_arrow_ms,
};
use crate::utils::bool_results_into_arrow;

/// Settings of outlier detection.
#[pyclass(name = "OutlierConfig", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyOutlierConfig(pub CoreOutlierConfig);

#[pymethods]
impl PyOutlierConfig {
    #[new]
    #[pyo3(signature = (method="hampel", window_size=5, n_sigma=3.0, max_speed_kmh=100.0, min_seg_size=1))]
    fn new(
        method: &str,
        window_size: usize,
        n_sigma: f64,
        max_speed_kmh: f64,
        min_seg_size: usize,
    ) -> PyResult<Self> {
        let method = OutlierMethod::from_str(method).map_err(PyValueError::new_err)?;
        Ok(PyOutlierConfig(CoreOutlierConfig::new(
            method,
            window_size,
            n_sigma,
            max_speed_kmh,
            min_seg_size,
        )))
    }

    #[getter]
    fn window_size(&self) -> usize {
        self.0.window_size
    }
    #[setter]
    fn set_window_size(&mut self, v: usize) {
        self.0.window_size = v;
    }
    #[getter]
    fn n_sigma(&self) -> f64 {
        self.0.n_sigma
    }
    #[setter]
    fn set_n_sigma(&mut self, v: f64) {
        self.0.n_sigma = v;
    }
    #[getter]
    fn max_speed_kmh(&self) -> f64 {
        self.0.max_speed_kmh
    }
    #[setter]
    fn set_max_speed_kmh(&mut self, v: f64) {
        self.0.max_speed_kmh = v;
    }
    #[getter]
    fn min_seg_size(&self) -> usize {
        self.0.min_seg_size
    }
    #[setter]
    fn set_min_seg_size(&mut self, v: usize) {
        self.0.min_seg_size = v;
    }
}

/// Keep mask of outlier detection for rows grouped by user; `ranges` are each user's `(start, end)`.
///
/// # Warning
///
/// `ranges` and column lengths are not validated here. `fastmob-core` 0.3.1 panics (Python gets
/// a `PanicException`) on overlapping, reversed or out-of-bounds ranges before writing anything,
/// and on a column shorter than `latitudes`; a longer one is not reported. The `fastmob` package
/// does not call this function: validate the input before it does.
#[pyfunction]
pub fn outlier_trajectory_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_s: ArrowPyArray,
    ranges: Vec<(usize, usize)>,
    config: PyOutlierConfig,
) -> PyResult<ArrowPyArray> {
    let keep_mask =
        run_ranges_timed_coordinate_arrow(py, latitudes, longitudes, timestamps_s, |view| {
            outlier_trajectory_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                &ranges,
                &config.0,
            )
        })?;
    Ok(bool_results_into_arrow(keep_mask))
}

/// [`outlier_trajectory_presorted`] for rows reached through `sorted_indices`, with timestamps in
/// milliseconds.
///
/// Without `sorted_indices`, rows are grouped by user with no null and no non-finite value (and,
/// for the timed kernels, in time order unless stored order is wanted): they are read in place.
#[pyfunction]
pub fn outlier_trajectory_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    config: PyOutlierConfig,
) -> PyResult<ArrowPyArray> {
    let keep_mask = run_timed_coordinate_rows_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |rows| match rows {
            TimedRows::Indexed(view) => outlier_trajectory_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                view.valid_rows,
                &config.0,
            ),
            TimedRows::InPlace(view, ranges) => outlier_trajectory_impl(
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
