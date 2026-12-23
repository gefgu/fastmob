//! Expand stay intervals `[start_ms, end_ms]` into 5-minute slices, per user.

use arrow_array::Int64Array;
use fastmob_core::preprocessing::expand_trajectory::{
    expand_5min_trajectory_batch_indexed_impl,
    expand_5min_trajectory_with_imputation_batch_indexed_impl,
};
use fastmob_core::utils::validate_indexed_ends;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_values, as_i64_array, as_u32_array, i64_results_into_arrow,
    u32_results_into_arrow, u64_from_usize,
};

/// `(user_range_idx, timestamps_ms, source_row_idx)`, one row per slice.
type ExpandTrajectoryBatchResult<'py> = (
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
);

/// `(user_range_idx, run_start_ms, location_codes, run_lengths)`, one row per run.
type ExpandTrajectoryWithImputationBatchResult<'py> = (
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
);

/// The interval columns, which must have the same length.
fn intervals(
    start_timestamps_ms: ArrowPyArray,
    end_timestamps_ms: ArrowPyArray,
) -> PyResult<(Int64Array, Int64Array)> {
    let start = as_i64_array(start_timestamps_ms, "start_timestamps_ms")?;
    let end = as_i64_array(end_timestamps_ms, "end_timestamps_ms")?;
    if start.len() != end.len() {
        return Err(PyValueError::new_err(
            "start_timestamps_ms and end_timestamps_ms must have the same length",
        ));
    }
    Ok((start, end))
}

/// The user grouping of `n_rows` rows, checked.
fn grouping<'a>(
    n_rows: usize,
    sorted_indices: &'a ArrowPyArray,
    ends: &'a ArrowPyArray,
) -> PyResult<(&'a [usize], &'a [usize])> {
    let indices = sorted_indices.as_usize_slice()?;
    let ends = ends.as_usize_slice()?;
    validate_indexed_ends(n_rows, indices, ends).map_err(PyValueError::new_err)?;
    Ok((indices, ends))
}

/// Every 5-minute slice of every interval, both ends included.
///
/// `source_row_idx` points each slice back to its input row, so Python can take any other
/// column of that row.
#[pyfunction]
pub fn expand_5min_trajectory_batch_indexed<'py>(
    py: Python<'py>,
    start_timestamps_ms: ArrowPyArray,
    end_timestamps_ms: ArrowPyArray,
    sorted_indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ExpandTrajectoryBatchResult<'py>> {
    let (start, end) = intervals(start_timestamps_ms, end_timestamps_ms)?;
    let (indices, ends) = grouping(start.len(), &sorted_indices, &ends)?;

    let (user_range_idx, timestamps_ms, source_row_idx) = py.detach(|| {
        expand_5min_trajectory_batch_indexed_impl(
            arrow_values(&start),
            arrow_values(&end),
            indices,
            ends,
        )
    });

    Ok((
        u64_from_usize(user_range_idx).into_pyarray(py),
        i64_results_into_arrow(timestamps_ms),
        u64_from_usize(source_row_idx).into_pyarray(py),
    ))
}

/// [`expand_5min_trajectory_batch_indexed`] that also fills the gaps between a user's first
/// and last slice from their usual location at that hour (`impute_gaps=True`).
///
/// `location_codes` holds a dense `uint32` code per input row. The output is run-length
/// encoded -- one record per run of consecutive slices at one location -- so that a sparse,
/// years-long history does not materialise a row per slice.
#[pyfunction]
pub fn expand_5min_trajectory_with_imputation_batch_indexed<'py>(
    py: Python<'py>,
    start_timestamps_ms: ArrowPyArray,
    end_timestamps_ms: ArrowPyArray,
    location_codes: ArrowPyArray,
    sorted_indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ExpandTrajectoryWithImputationBatchResult<'py>> {
    let (start, end) = intervals(start_timestamps_ms, end_timestamps_ms)?;
    let location_codes = as_u32_array(location_codes, "location_codes")?;
    if start.len() != location_codes.len() {
        return Err(PyValueError::new_err(
            "location_codes must have the same length as start_timestamps_ms",
        ));
    }
    let (indices, ends) = grouping(start.len(), &sorted_indices, &ends)?;

    let (user_range_idx, timestamps_ms, location_out, run_length_out) = py.detach(|| {
        expand_5min_trajectory_with_imputation_batch_indexed_impl(
            arrow_values(&start),
            arrow_values(&end),
            arrow_values(&location_codes),
            indices,
            ends,
        )
    });

    Ok((
        u64_from_usize(user_range_idx).into_pyarray(py),
        i64_results_into_arrow(timestamps_ms),
        u32_results_into_arrow(location_out),
        u32_results_into_arrow(run_length_out),
    ))
}
