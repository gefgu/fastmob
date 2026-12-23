use arrow_array::Int64Array;
use fastmob_core::measures::individual::waiting_times::{
    waiting_times_flat_impl, waiting_times_impl, waiting_times_indexed_flat_impl,
    waiting_times_indexed_impl,
};
use fastmob_core::utils::validate_indexed_ends;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_i64_array, as_nullable_i64_array,
    f64_results_into_arrow, u64_from_usize,
};

/// `(starts, ends, waits_s)`: user `i` owns `waits_s[starts[i]..ends[i]]`.
type PyGroupedF64<'py> = (
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
);

fn grouped_into_py(
    py: Python<'_>,
    (starts, ends, waits): (Vec<usize>, Vec<usize>, Vec<f64>),
) -> PyGroupedF64<'_> {
    (
        u64_from_usize(starts).into_pyarray(py),
        u64_from_usize(ends).into_pyarray(py),
        f64_results_into_arrow(waits),
    )
}

/// The inputs of the indexed kernels, checked against each other.
struct IndexedInputs<'a> {
    timestamps_ms: Int64Array,
    valid_rows: Option<Vec<bool>>,
    indices: &'a [usize],
    ends: &'a [usize],
}

fn indexed_inputs<'a>(
    timestamps_ms: ArrowPyArray,
    indices: &'a ArrowPyArray,
    ends: &'a ArrowPyArray,
) -> PyResult<IndexedInputs<'a>> {
    let indices = indices.as_usize_slice()?;
    let ends = ends.as_usize_slice()?;
    let timestamps_ms = as_nullable_i64_array(timestamps_ms, "timestamps_ms")?;
    let valid_rows = arrow_valid_rows(&[&timestamps_ms])?;
    validate_indexed_ends(timestamps_ms.len(), indices, ends).map_err(PyValueError::new_err)?;
    Ok(IndexedInputs {
        timestamps_ms,
        valid_rows,
        indices,
        ends,
    })
}

/// Seconds between consecutive records of every user, with per-user offsets.
#[pyfunction]
pub fn waiting_times_presorted<'py>(
    py: Python<'py>,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PyGroupedF64<'py>> {
    let timestamps_ms = as_i64_array(timestamps_ms, "timestamps_ms")?;
    let grouped = waiting_times_impl(arrow_values(&timestamps_ms), ends.as_usize_slice()?)
        .map_err(PyValueError::new_err)?;
    Ok(grouped_into_py(py, grouped))
}

/// [`waiting_times_presorted`] pooled into one array, without offsets.
#[pyfunction]
pub fn waiting_times_presorted_flat(
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let timestamps_ms = as_i64_array(timestamps_ms, "timestamps_ms")?;
    let waits = waiting_times_flat_impl(arrow_values(&timestamps_ms), ends.as_usize_slice()?)
        .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(waits))
}

/// [`waiting_times_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn waiting_times_indexed<'py>(
    py: Python<'py>,
    timestamps_ms: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<PyGroupedF64<'py>> {
    let inputs = indexed_inputs(timestamps_ms, &indices, &ends)?;
    let grouped = waiting_times_indexed_impl(
        arrow_values(&inputs.timestamps_ms),
        inputs.indices,
        inputs.ends,
        inputs.valid_rows.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(grouped_into_py(py, grouped))
}

/// [`waiting_times_indexed`] pooled into one array, without offsets.
#[pyfunction]
pub fn waiting_times_indexed_flat(
    timestamps_ms: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let inputs = indexed_inputs(timestamps_ms, &indices, &ends)?;
    let waits = waiting_times_indexed_flat_impl(
        arrow_values(&inputs.timestamps_ms),
        inputs.indices,
        inputs.ends,
        inputs.valid_rows.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(f64_results_into_arrow(waits))
}
