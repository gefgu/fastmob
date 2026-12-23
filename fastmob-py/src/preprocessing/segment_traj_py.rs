use arrow_array::Array;
use std::str::FromStr;

use fastmob_core::preprocessing::segment::{
    SegmentConfig as CoreSegmentConfig, SegmentMethod, segment_trajectory_impl,
    segment_trajectory_indexed_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    run_indexed_timed_coordinate_arrow_ms, run_presorted_timed_coordinate_arrow_ms,
};
use crate::utils::{
    arrow_values, as_i64_array, ranges_from_cumulative_ends, u32_results_into_arrow,
};

/// Settings of trajectory segmentation; each `method` reads only some of them.
#[pyclass(name = "SegmentConfig", from_py_object)]
#[derive(Clone, Copy)]
pub struct PySegmentConfig(pub CoreSegmentConfig);

#[pymethods]
impl PySegmentConfig {
    #[new]
    #[pyo3(signature = (
        method="value_change",
        min_angle_deg=45.0,
        angle_min_speed_kmh=0.0,
        gap_s=3600.0,
        speed_min_kmh=0.0,
        speed_max_kmh=f64::INFINITY,
        duration_s=300.0,
        stop_radius_km=0.2,
        stop_minutes_for_a_stop=20.0,
        stop_no_data_for_minutes=1e12,
        stop_min_speed_kmh=f64::INFINITY,
    ))]
    fn new(
        method: &str,
        min_angle_deg: f64,
        angle_min_speed_kmh: f64,
        gap_s: f64,
        speed_min_kmh: f64,
        speed_max_kmh: f64,
        duration_s: f64,
        stop_radius_km: f64,
        stop_minutes_for_a_stop: f64,
        stop_no_data_for_minutes: f64,
        stop_min_speed_kmh: f64,
    ) -> PyResult<Self> {
        let method = SegmentMethod::from_str(method).map_err(PyValueError::new_err)?;
        Ok(PySegmentConfig(CoreSegmentConfig::new(
            method,
            min_angle_deg,
            angle_min_speed_kmh,
            gap_s,
            speed_min_kmh,
            speed_max_kmh,
            duration_s,
            stop_radius_km,
            stop_minutes_for_a_stop,
            stop_no_data_for_minutes,
            stop_min_speed_kmh,
        )))
    }

    #[getter]
    fn min_angle_deg(&self) -> f64 {
        self.0.min_angle_deg
    }
    #[setter]
    fn set_min_angle_deg(&mut self, v: f64) {
        self.0.min_angle_deg = v;
    }
    #[getter]
    fn angle_min_speed_kmh(&self) -> f64 {
        self.0.angle_min_speed_kmh
    }
    #[setter]
    fn set_angle_min_speed_kmh(&mut self, v: f64) {
        self.0.angle_min_speed_kmh = v;
    }
    #[getter]
    fn gap_s(&self) -> f64 {
        self.0.gap_s
    }
    #[setter]
    fn set_gap_s(&mut self, v: f64) {
        self.0.gap_s = v;
    }
    #[getter]
    fn speed_min_kmh(&self) -> f64 {
        self.0.speed_min_kmh
    }
    #[setter]
    fn set_speed_min_kmh(&mut self, v: f64) {
        self.0.speed_min_kmh = v;
    }
    #[getter]
    fn speed_max_kmh(&self) -> f64 {
        self.0.speed_max_kmh
    }
    #[setter]
    fn set_speed_max_kmh(&mut self, v: f64) {
        self.0.speed_max_kmh = v;
    }
    #[getter]
    fn duration_s(&self) -> f64 {
        self.0.duration_s
    }
    #[setter]
    fn set_duration_s(&mut self, v: f64) {
        self.0.duration_s = v;
    }
    #[getter]
    fn stop_radius_km(&self) -> f64 {
        self.0.stop_radius_km
    }
    #[setter]
    fn set_stop_radius_km(&mut self, v: f64) {
        self.0.stop_radius_km = v;
    }
    #[getter]
    fn stop_minutes_for_a_stop(&self) -> f64 {
        self.0.stop_minutes_for_a_stop
    }
    #[setter]
    fn set_stop_minutes_for_a_stop(&mut self, v: f64) {
        self.0.stop_minutes_for_a_stop = v;
    }
    #[getter]
    fn stop_no_data_for_minutes(&self) -> f64 {
        self.0.stop_no_data_for_minutes
    }
    #[setter]
    fn set_stop_no_data_for_minutes(&mut self, v: f64) {
        self.0.stop_no_data_for_minutes = v;
    }
    #[getter]
    fn stop_min_speed_kmh(&self) -> f64 {
        self.0.stop_min_speed_kmh
    }
    #[setter]
    fn set_stop_min_speed_kmh(&mut self, v: f64) {
        self.0.stop_min_speed_kmh = v;
    }
}

/// Segment id of every row, when rows are grouped by user; `ends` are each user's cumulative
/// end.
///
/// Rows are read as they are, with no per-row validity test, so the caller must only use this
/// on data the indexed path would not have filtered: no nulls, non-finite coordinates or
/// null timestamps (see `coordinates_all_finite` and `timestamps_ms_all_valid`). Arrow nulls
/// are rejected here, but NaN coordinates and the null-timestamp sentinel are not seen.
#[pyfunction]
#[pyo3(signature = (latitudes, longitudes, timestamps_ms, ends, config, bucket_ids=None))]
pub fn segment_trajectory_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    config: PySegmentConfig,
    bucket_ids: Option<ArrowPyArray>,
) -> PyResult<ArrowPyArray> {
    let bucket_ids = bucket_ids
        .map(|ids| as_i64_array(ids, "bucket_ids"))
        .transpose()?;
    let bucket_slice = bucket_ids.as_ref().map(arrow_values);
    let segment_ids = run_presorted_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        ends,
        |view, ends| -> Result<Vec<u32>, String> {
            let n = view.latitudes.len();
            if ends.last().copied().unwrap_or(0) != n {
                return Err("final group end must equal input length".to_string());
            }
            if bucket_slice.is_some_and(|ids| ids.len() != n) {
                return Err("bucket_ids must have one value per row".to_string());
            }
            let ranges = ranges_from_cumulative_ends(ends);
            Ok(segment_trajectory_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                &ranges,
                bucket_slice,
                &config.0,
            ))
        },
    )?
    .map_err(PyValueError::new_err)?;
    Ok(u32_results_into_arrow(segment_ids))
}

/// [`segment_trajectory_presorted`] for rows reached through `sorted_indices`.
#[pyfunction]
#[pyo3(signature = (latitudes, longitudes, timestamps_ms, sorted_indices, ends, config, bucket_ids=None))]
pub fn segment_trajectory_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: ArrowPyArray,
    ends: ArrowPyArray,
    config: PySegmentConfig,
    bucket_ids: Option<ArrowPyArray>,
) -> PyResult<ArrowPyArray> {
    let bucket_ids = bucket_ids
        .map(|ids| as_i64_array(ids, "bucket_ids"))
        .transpose()?;
    let bucket_slice = bucket_ids.as_ref().map(arrow_values);
    if bucket_slice.is_some_and(|ids| ids.len() != latitudes.as_ref().len()) {
        return Err(PyValueError::new_err(
            "bucket_ids must have one value per row",
        ));
    }
    let segment_ids = run_indexed_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        sorted_indices,
        ends,
        |view| {
            segment_trajectory_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                view.valid_rows,
                bucket_slice,
                &config.0,
            )
        },
    )?;
    Ok(u32_results_into_arrow(segment_ids))
}
