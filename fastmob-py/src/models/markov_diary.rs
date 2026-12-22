use fastmob_core::models::markov_diary::{
    markov_diary_batch_generate_impl, markov_diary_build_cdf_impl,
    markov_diary_fit_from_arrays_impl, markov_diary_generate_impl, markov_diary_normalize_impl,
    markov_diary_update_chain_impl,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    SECONDS_PER_DAY, arrow_values, as_f64_array, as_i64_array, f64_results_into_arrow,
    i32_results_into_arrow, i64_results_into_arrow, u64_from_usize,
};

// In every function, the chain has `slots_per_day * 2` states (slot of day, at home or not),
// and the matrices are square in that number, flattened row by row.

/// Length of one slot; an error if the day cannot be cut into `slots_per_day` slots, on which the
/// kernel would panic.
fn slot_seconds_for(slots_per_day: usize) -> PyResult<i64> {
    if slots_per_day == 0 || slots_per_day > SECONDS_PER_DAY as usize {
        return Err(PyValueError::new_err(
            "slots_per_day must be between 1 and 86400",
        ));
    }
    Ok(SECONDS_PER_DAY / slots_per_day as i64)
}

/// `counts` plus the transitions of one user's per-slot location ranks, starting at slot
/// of day `shift`.
#[pyfunction]
#[pyo3(signature = (values, shift, counts, slots_per_day=24))]
pub fn markov_diary_update_chain<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, u64>,
    shift: usize,
    counts: PyReadonlyArray1<'py, f64>,
    slots_per_day: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    slot_seconds_for(slots_per_day)?;
    let vals: Vec<usize> = values.as_slice()?.iter().map(|&v| v as usize).collect();
    let mut out = counts.as_slice()?.to_vec();
    markov_diary_update_chain_impl(&vals, shift, &mut out, slots_per_day)
        .map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
}

/// Scale each row of `counts` to sum to 1 (all-zero rows stay zero).
#[pyfunction]
#[pyo3(signature = (counts, slots_per_day=24))]
pub fn markov_diary_normalize<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray1<'py, f64>,
    slots_per_day: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    slot_seconds_for(slots_per_day)?;
    let mut out = counts.as_slice().unwrap_or(&[]).to_vec();
    markov_diary_normalize_impl(&mut out, slots_per_day * 2);
    Ok(out.into_pyarray(py))
}

/// Turn each row of probabilities into cumulative probabilities.
#[pyfunction]
#[pyo3(signature = (probs, slots_per_day=24))]
pub fn markov_diary_build_cdf<'py>(
    py: Python<'py>,
    probs: PyReadonlyArray1<'py, f64>,
    slots_per_day: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    slot_seconds_for(slots_per_day)?;
    let cdf = markov_diary_build_cdf_impl(probs.as_slice().unwrap_or(&[]), slots_per_day * 2);
    Ok(cdf.into_pyarray(py))
}

/// Fit the diary chain on `(user, timestamp, location)` rows; returns its cumulative matrix.
#[pyfunction]
#[pyo3(signature = (uids, timestamps_ns, loc_codes, n_individuals, slots_per_day=24))]
pub fn markov_diary_fit_from_arrays<'py>(
    py: Python<'py>,
    uids: PyReadonlyArray1<'py, i64>,
    timestamps_ns: PyReadonlyArray1<'py, i64>,
    loc_codes: PyReadonlyArray1<'py, i64>,
    n_individuals: usize,
    slots_per_day: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    slot_seconds_for(slots_per_day)?;
    let cdf = markov_diary_fit_from_arrays_impl(
        uids.as_slice()?,
        timestamps_ns.as_slice()?,
        loc_codes.as_slice()?,
        n_individuals,
        slots_per_day,
    )
    .map_err(PyValueError::new_err)?;
    Ok(cdf.into_pyarray(py))
}

/// [`markov_diary_fit_from_arrays`] for Arrow columns.
#[pyfunction]
#[pyo3(signature = (uids, timestamps_ns, loc_codes, n_individuals, slots_per_day=24))]
pub fn markov_diary_fit_from_arrow(
    uids: ArrowPyArray,
    timestamps_ns: ArrowPyArray,
    loc_codes: ArrowPyArray,
    n_individuals: usize,
    slots_per_day: usize,
) -> PyResult<ArrowPyArray> {
    slot_seconds_for(slots_per_day)?;
    let uids = as_i64_array(uids, "uids")?;
    let timestamps = as_i64_array(timestamps_ns, "timestamps_ns")?;
    let locations = as_i64_array(loc_codes, "loc_codes")?;
    let cdf = markov_diary_fit_from_arrays_impl(
        arrow_values(&uids),
        arrow_values(&timestamps),
        arrow_values(&locations),
        n_individuals,
        slots_per_day,
    )
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(cdf))
}

/// One diary per agent, as `(timestamps, abstract_locations, starts, ends)`; agent `i` owns
/// `starts[i]..ends[i]`. Location 0 is home, and without a matrix every agent stays there.
#[pyfunction]
#[pyo3(signature = (cdf_matrix, diary_length, start_ts, n_agents, master_seed, slots_per_day=24))]
pub fn markov_diary_batch_generate_arrow(
    cdf_matrix: Option<ArrowPyArray>,
    diary_length: usize,
    start_ts: i64,
    n_agents: usize,
    master_seed: u64,
    slots_per_day: usize,
) -> PyResult<(ArrowPyArray, ArrowPyArray, Vec<u64>, Vec<u64>)> {
    let cdf = cdf_matrix
        .map(|values| as_f64_array(values, "cdf_matrix"))
        .transpose()?;
    let (timestamps, locations, starts, ends) = markov_diary_batch_generate_impl(
        cdf.as_ref().map(arrow_values),
        diary_length,
        start_ts,
        n_agents,
        master_seed,
        slots_per_day,
        slot_seconds_for(slots_per_day)?,
    );
    Ok((
        i64_results_into_arrow(timestamps),
        i32_results_into_arrow(locations),
        u64_from_usize(starts),
        u64_from_usize(ends),
    ))
}

/// [`markov_diary_batch_generate_arrow`] with NumPy arrays.
#[pyfunction]
#[pyo3(signature = (cdf_matrix, diary_length, start_ts, n_agents, master_seed, slots_per_day=24))]
pub fn markov_diary_batch_generate<'py>(
    py: Python<'py>,
    cdf_matrix: Option<PyReadonlyArray1<'py, f64>>,
    diary_length: usize,
    start_ts: i64,
    n_agents: usize,
    master_seed: u64,
    slots_per_day: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Vec<u64>,
    Vec<u64>,
)> {
    let cdf_slice: Option<&[f64]> = match &cdf_matrix {
        Some(m) => Some(m.as_slice()?),
        None => None,
    };
    let (flat_ts, flat_locs, starts, ends) = markov_diary_batch_generate_impl(
        cdf_slice,
        diary_length,
        start_ts,
        n_agents,
        master_seed,
        slots_per_day,
        slot_seconds_for(slots_per_day)?,
    );
    Ok((
        flat_ts.into_pyarray(py),
        flat_locs.into_pyarray(py),
        u64_from_usize(starts),
        u64_from_usize(ends),
    ))
}

/// One diary, as `(timestamps, abstract_locations)`.
#[pyfunction]
#[pyo3(signature = (cdf_matrix, diary_length, start_ts, seed, slots_per_day=24))]
pub fn markov_diary_generate<'py>(
    py: Python<'py>,
    cdf_matrix: PyReadonlyArray1<'py, f64>,
    diary_length: usize,
    start_ts: i64,
    seed: u64,
    slots_per_day: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>)> {
    let matrix = cdf_matrix.as_slice()?;
    let (ts, locs) = markov_diary_generate_impl(
        matrix,
        diary_length,
        start_ts,
        seed,
        slots_per_day,
        slot_seconds_for(slots_per_day)?,
    );
    Ok((ts.into_pyarray(py), locs.into_pyarray(py)))
}
