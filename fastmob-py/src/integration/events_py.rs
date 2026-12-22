use fastmob_core::integration::events::{SortedReferenceEvents, nearest_event_within_window};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray;

use crate::utils::{
    arrow_i64_values, arrow_usize_values, arrow_values, as_f64_array, as_i64_array, as_u64_array,
    f64_results_into_arrow, i64_results_into_arrow,
};

/// Batch binding for `nearest_event_within_window`: for each trajectory
/// point, finds the nearest (Haversine) reference event whose timestamp
/// lies within `[time - window_ms, time + window_ms]`. The Python wrapper
/// sorts `ref_*` by time ascending and passes `ref_original_index` (the
/// pre-sort row position) so it can gather id/category columns afterwards.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn nearest_event_within_window_arrow(
    py: Python<'_>,
    query_lat: PyArray,
    query_lng: PyArray,
    query_time_ms: PyArray,
    ref_lat: PyArray,
    ref_lng: PyArray,
    ref_time_sorted_ms: PyArray,
    ref_original_index: PyArray,
    window_ms: i64,
) -> PyResult<(PyArray, PyArray)> {
    let query_lat = as_f64_array(query_lat, "query_lat")?;
    let query_lng = as_f64_array(query_lng, "query_lng")?;
    let query_time_ms = as_i64_array(query_time_ms, "query_time_ms")?;
    let ref_lat = as_f64_array(ref_lat, "ref_lat")?;
    let ref_lng = as_f64_array(ref_lng, "ref_lng")?;
    let ref_time_sorted_ms = as_i64_array(ref_time_sorted_ms, "ref_time_sorted_ms")?;
    let ref_original_index = as_u64_array(ref_original_index, "ref_original_index")?;
    if query_lng.len() != query_lat.len() || query_time_ms.len() != query_lat.len() {
        return Err(PyValueError::new_err(
            "query arrays must have the same length",
        ));
    }
    if ref_lng.len() != ref_lat.len()
        || ref_time_sorted_ms.len() != ref_lat.len()
        || ref_original_index.len() != ref_lat.len()
    {
        return Err(PyValueError::new_err(
            "reference arrays must have the same length",
        ));
    }

    let (indices, distances_m) = py.detach(|| {
        let reference = SortedReferenceEvents {
            lat: arrow_values(&ref_lat),
            lng: arrow_values(&ref_lng),
            time_sorted: arrow_i64_values(&ref_time_sorted_ms),
            original_index: arrow_usize_values(&ref_original_index),
        };
        nearest_event_within_window(
            arrow_values(&query_lat),
            arrow_values(&query_lng),
            arrow_i64_values(&query_time_ms),
            &reference,
            window_ms,
        )
    });
    Ok((
        i64_results_into_arrow(indices),
        f64_results_into_arrow(distances_m),
    ))
}
