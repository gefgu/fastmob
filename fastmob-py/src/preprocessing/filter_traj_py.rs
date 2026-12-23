use fastmob_core::preprocessing::filter_traj::{
    FilterConfig as CoreFilterConfig, filter_trajectory_impl, filter_trajectory_indexed_impl,
};
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    TimedRows, run_ranges_timed_coordinate_arrow, run_timed_coordinate_rows_arrow_ms,
};
use crate::utils::bool_results_into_arrow;

/// Settings of the speed filter.
#[pyclass(name = "FilterConfig", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyFilterConfig(pub CoreFilterConfig);

#[pymethods]
impl PyFilterConfig {
    #[new]
    #[pyo3(signature = (max_speed_kmh=500.0, include_loops=false, speed_kmh=5.0, max_loop=6, ratio_max=0.25))]
    fn new(
        max_speed_kmh: f64,
        include_loops: bool,
        speed_kmh: f64,
        max_loop: usize,
        ratio_max: f64,
    ) -> Self {
        PyFilterConfig(CoreFilterConfig::new(
            max_speed_kmh,
            include_loops,
            speed_kmh,
            max_loop,
            ratio_max,
        ))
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
    fn include_loops(&self) -> bool {
        self.0.include_loops
    }
    #[setter]
    fn set_include_loops(&mut self, v: bool) {
        self.0.include_loops = v;
    }
    #[getter]
    fn speed_kmh(&self) -> f64 {
        self.0.speed_kmh
    }
    #[setter]
    fn set_speed_kmh(&mut self, v: f64) {
        self.0.speed_kmh = v;
    }
    #[getter]
    fn max_loop(&self) -> usize {
        self.0.max_loop
    }
    #[setter]
    fn set_max_loop(&mut self, v: usize) {
        self.0.max_loop = v;
    }
    #[getter]
    fn ratio_max(&self) -> f64 {
        self.0.ratio_max
    }
    #[setter]
    fn set_ratio_max(&mut self, v: f64) {
        self.0.ratio_max = v;
    }
}

/// [`filter_trajectory_presorted`] over plain lists.
///
/// # Warning
///
/// `ranges` and column lengths are not validated here. `fastmob-core` 0.3.1 panics (Python gets
/// a `PanicException`) on overlapping, reversed or out-of-bounds ranges before writing anything,
/// and on a column shorter than `latitudes`; a longer one is not reported. The `fastmob` package
/// does not call this function: validate the input before it does.
#[pyfunction]
pub fn filter_trajectory(
    latitudes: Vec<f64>,
    longitudes: Vec<f64>,
    timestamps_s: Vec<f64>,
    ranges: Vec<(usize, usize)>,
    config: PyFilterConfig,
) -> PyResult<Vec<bool>> {
    Ok(filter_trajectory_impl(
        &latitudes,
        &longitudes,
        &timestamps_s,
        &ranges,
        &config.0,
    ))
}

/// Keep mask of the speed filter for rows grouped by user; `ranges` are each user's `(start, end)`.
///
/// # Warning
///
/// `ranges` and column lengths are not validated here. `fastmob-core` 0.3.1 panics (Python gets
/// a `PanicException`) on overlapping, reversed or out-of-bounds ranges before writing anything,
/// and on a column shorter than `latitudes`; a longer one is not reported. The `fastmob` package
/// does not call this function: validate the input before it does.
#[pyfunction]
pub fn filter_trajectory_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_s: ArrowPyArray,
    ranges: Vec<(usize, usize)>,
    config: PyFilterConfig,
) -> PyResult<ArrowPyArray> {
    let keep_mask =
        run_ranges_timed_coordinate_arrow(py, latitudes, longitudes, timestamps_s, |view| {
            filter_trajectory_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                &ranges,
                &config.0,
            )
        })?;
    Ok(bool_results_into_arrow(keep_mask))
}

/// [`filter_trajectory_presorted`] for rows reached through `sorted_indices`, with timestamps in
/// milliseconds.
///
/// Without `sorted_indices`, rows are grouped by user with no null and no non-finite value (and,
/// for the timed kernels, in time order unless stored order is wanted): they are read in place.
#[pyfunction]
pub fn filter_trajectory_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    config: PyFilterConfig,
) -> PyResult<ArrowPyArray> {
    let keep_mask = run_timed_coordinate_rows_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |rows| match rows {
            TimedRows::Indexed(view) => filter_trajectory_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                view.valid_rows,
                &config.0,
            ),
            TimedRows::InPlace(view, ranges) => filter_trajectory_impl(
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
