use arrow_array::{Array, TimestampMicrosecondArray};
use fastmob_core::measures::fitting::daily_location_lognormal::daily_unique_location_histogram_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::measures::individual::factorization::factorize_array;
use crate::utils::{MICROSECONDS_PER_DAY, as_nullable_timestamp_us_array, u64_results_into_arrow};

fn days_since_epoch(timestamps: &TimestampMicrosecondArray) -> Vec<i64> {
    (0..timestamps.len())
        .map(|index| timestamps.value(index).div_euclid(MICROSECONDS_PER_DAY))
        .collect()
}

/// Histogram of the number of distinct locations a user visits in a day.
///
/// Returns `(daily_location_counts, frequencies)`; rows with a null are skipped.
#[pyfunction]
pub fn daily_unique_location_histogram_arrow(
    py: Python<'_>,
    user_ids: ArrowPyArray,
    location_ids: ArrowPyArray,
    timestamps: ArrowPyArray,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let (user_ids, _) = user_ids.into_inner();
    let (location_ids, _) = location_ids.into_inner();
    let timestamps = as_nullable_timestamp_us_array(timestamps, "timestamps")?;
    if user_ids.len() != timestamps.len() || location_ids.len() != timestamps.len() {
        return Err(PyValueError::new_err(
            "user_ids, location_ids and timestamps must have the same length",
        ));
    }
    let days = days_since_epoch(&timestamps);
    let (counts, frequencies) = py
        .detach(|| {
            let (user_codes, _) = factorize_array(user_ids.as_ref(), false)?;
            let (location_codes, _) = factorize_array(location_ids.as_ref(), false)?;
            let valid = (0..days.len())
                .map(|index| {
                    user_ids.is_valid(index)
                        && location_ids.is_valid(index)
                        && timestamps.is_valid(index)
                })
                .collect::<Vec<_>>();
            daily_unique_location_histogram_impl(&user_codes, &location_codes, &days, &valid)
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        u64_results_into_arrow(counts),
        u64_results_into_arrow(frequencies),
    ))
}
