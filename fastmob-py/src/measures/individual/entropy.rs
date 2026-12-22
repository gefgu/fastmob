use fastmob_core::measures::individual::entropy::{
    real_entropy_users as core_real_entropy_users,
    trajectory_predictability_batch as core_trajectory_predictability_batch,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{arrow_values, as_u32_array, ranges_from_ends};

/// `(real_entropy, predictability, n_unique_locations, n_steps)`, one value per user.
type PredictabilityBatchResult = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>);

/// Copy out each user's location ids and `(start, end)` ranges, as the kernels take them.
fn locations_and_ranges(
    location_ids: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<(Vec<u32>, Vec<(u64, u64)>)> {
    let location_ids = as_u32_array(location_ids, "location_ids")?;
    let ranges = ranges_from_ends(ends, location_ids.len())?
        .into_iter()
        .map(|(start, end)| (start as u64, end as u64))
        .collect();
    Ok((arrow_values(&location_ids).to_vec(), ranges))
}

/// Real (sequence-aware) entropy of each user's visit sequence.
#[pyfunction]
pub fn real_entropy_users(
    py: Python<'_>,
    location_ids: ArrowPyArray,
    ends: ArrowPyArray,
    normalized: bool,
) -> PyResult<Vec<f64>> {
    let (location_ids, ranges) = locations_and_ranges(location_ids, ends)?;
    py.detach(move || core_real_entropy_users(location_ids, ranges, normalized))
        .map_err(PyValueError::new_err)
}

/// Real entropy and maximum predictability of each user's visit sequence.
#[pyfunction]
pub fn trajectory_predictability_batch(
    py: Python<'_>,
    location_ids: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PredictabilityBatchResult> {
    let (location_ids, ranges) = locations_and_ranges(location_ids, ends)?;
    py.detach(move || core_trajectory_predictability_batch(location_ids, ranges))
        .map_err(PyValueError::new_err)
}
