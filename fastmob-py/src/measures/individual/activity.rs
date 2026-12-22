use fastmob_core::measures::individual::activity::{
    activity_counts as activity_counts_impl,
    activity_transition_counts as activity_transition_counts_impl,
    daily_activity_percentages as daily_activity_percentages_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_bool_values, arrow_values, as_bool_array, as_i64_array, as_u32_array,
    f64_results_into_arrow, u64_results_into_arrow,
};

/// Number of records of each activity code `0..n_activities`.
#[pyfunction]
pub fn activity_counts(
    py: Python<'_>,
    codes: ArrowPyArray,
    n_activities: usize,
) -> PyResult<ArrowPyArray> {
    let codes = as_u32_array(codes, "codes")?;
    let codes = arrow_values(&codes).to_vec();
    let values = py
        .detach(move || activity_counts_impl(&codes, n_activities))
        .map_err(PyValueError::new_err)?;
    Ok(u64_results_into_arrow(values))
}

/// Flat `n_activities * n_activities` matrix counting consecutive `(from, to)` activities
/// within each user.
#[pyfunction]
pub fn activity_transition_counts(
    py: Python<'_>,
    codes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    n_activities: usize,
) -> PyResult<ArrowPyArray> {
    let indices = indices.as_slice()?;
    let ends = ends.as_slice()?;
    let codes = as_u32_array(codes, "codes")?;
    let codes = arrow_values(&codes).to_vec();
    let values = py
        .detach(move || activity_transition_counts_impl(&codes, &indices, &ends, n_activities))
        .map_err(PyValueError::new_err)?;
    Ok(u64_results_into_arrow(values))
}

/// Share of each activity in every `bin_size_minutes` bin of the day.
#[pyfunction]
pub fn daily_activity_percentages(
    py: Python<'_>,
    codes: ArrowPyArray,
    start_minutes: ArrowPyArray,
    end_minutes: ArrowPyArray,
    valid_rows: ArrowPyArray,
    n_activities: usize,
    bin_size_minutes: usize,
) -> PyResult<ArrowPyArray> {
    let codes = as_u32_array(codes, "codes")?;
    let start_minutes = as_i64_array(start_minutes, "start_minutes")?;
    let end_minutes = as_i64_array(end_minutes, "end_minutes")?;
    let valid_rows = as_bool_array(valid_rows, "valid_rows")?;
    let codes = arrow_values(&codes).to_vec();
    let start_minutes = arrow_values(&start_minutes).to_vec();
    let end_minutes = arrow_values(&end_minutes).to_vec();
    let valid_rows = arrow_bool_values(&valid_rows);
    let values = py
        .detach(move || {
            daily_activity_percentages_impl(
                &codes,
                &start_minutes,
                &end_minutes,
                &valid_rows,
                n_activities,
                bin_size_minutes,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(values))
}
