//! Shared conversions between Python, Arrow and the Rust kernels.
//!
//! - `as_*_array`: check an incoming Arrow array's type (and nulls).
//! - `arrow_*`: read an Arrow array as a Rust slice or vector.
//! - `*_into_arrow`: hand a kernel's output back to Python.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, Float64Array, Int32Array, Int64Array,
    PrimitiveArray, TimestampMicrosecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    types::UInt64Type,
};
use h3o::Resolution;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Time units
// ---------------------------------------------------------------------------

pub const SECONDS_PER_DAY: i64 = 86_400;
pub const MILLISECONDS_PER_DAY: i64 = SECONDS_PER_DAY * 1_000;
pub const MICROSECONDS_PER_DAY: i64 = SECONDS_PER_DAY * 1_000_000;
const MILLISECONDS_PER_SECOND: f64 = 1000.0;

/// Stands for a null datetime in an `i64` timestamp column.
///
/// Same value as `fastmob.utils._common._timestamp_arrow(..., as_ms=True)` writes: NumPy
/// `int64` has no null, and `i64::MIN` is never a real Unix timestamp.
pub const NULL_TIMESTAMP_SENTINEL_MS: i64 = i64::MIN;

// ---------------------------------------------------------------------------
// Input: type-checked Arrow arrays
// ---------------------------------------------------------------------------

/// Take an Arrow array from any object that exports the Arrow C data interface.
pub fn extract_arrow_array(values: &Bound<'_, PyAny>, name: &str) -> PyResult<ArrowPyArray> {
    if !values.hasattr("__arrow_c_array__")? {
        return Err(PyValueError::new_err(format!(
            "expected Arrow array for {name}"
        )));
    }
    values.extract()
}

/// Downcast to the array type `A`, keeping nulls. `dtype` only names it in the error.
fn downcast_array<A: Array + Clone + 'static>(
    arr: ArrowPyArray,
    name: &str,
    dtype: &str,
) -> PyResult<A> {
    let (array_ref, _field) = arr.into_inner();
    array_ref
        .as_any()
        .downcast_ref::<A>()
        .cloned()
        .ok_or_else(|| PyValueError::new_err(format!("expected {dtype} Arrow array for {name}")))
}

/// [`downcast_array`] that also rejects nulls.
fn downcast_non_null<A: Array + Clone + 'static>(
    arr: ArrowPyArray,
    name: &str,
    dtype: &str,
) -> PyResult<A> {
    let array: A = downcast_array(arr, name, dtype)?;
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "Arrow array for {name} must not contain nulls"
        )));
    }
    Ok(array)
}

// `as_*` rejects nulls; `as_nullable_*` keeps them for the caller to handle.

pub fn as_f64_array(arr: ArrowPyArray, name: &str) -> PyResult<Float64Array> {
    downcast_non_null(arr, name, "float64")
}

pub fn as_nullable_f64_array(arr: ArrowPyArray, name: &str) -> PyResult<Float64Array> {
    downcast_array(arr, name, "float64")
}

/// [`as_f64_array`] for kernels with no rule for a missing value: NaN is refused like null.
pub fn as_complete_f64_array(arr: ArrowPyArray, name: &str) -> PyResult<Float64Array> {
    let array = as_f64_array(arr, name)?;
    if arrow_values(&array).iter().any(|value| value.is_nan()) {
        return Err(PyValueError::new_err(format!(
            "Arrow array for {name} must not contain NaN"
        )));
    }
    Ok(array)
}

pub fn as_u8_array(arr: ArrowPyArray, name: &str) -> PyResult<UInt8Array> {
    downcast_non_null(arr, name, "uint8")
}

pub fn as_u16_array(arr: ArrowPyArray, name: &str) -> PyResult<UInt16Array> {
    downcast_non_null(arr, name, "uint16")
}

pub fn as_u32_array(arr: ArrowPyArray, name: &str) -> PyResult<UInt32Array> {
    downcast_non_null(arr, name, "uint32")
}

pub fn as_nullable_u32_array(arr: ArrowPyArray, name: &str) -> PyResult<UInt32Array> {
    downcast_array(arr, name, "uint32")
}

pub fn as_u64_array(arr: ArrowPyArray, name: &str) -> PyResult<UInt64Array> {
    downcast_non_null(arr, name, "uint64")
}

pub fn as_nullable_u64_array(arr: ArrowPyArray, name: &str) -> PyResult<UInt64Array> {
    downcast_array(arr, name, "uint64")
}

pub fn as_i32_array(arr: ArrowPyArray, name: &str) -> PyResult<Int32Array> {
    downcast_non_null(arr, name, "int32")
}

pub fn as_i64_array(arr: ArrowPyArray, name: &str) -> PyResult<Int64Array> {
    downcast_non_null(arr, name, "int64")
}

pub fn as_nullable_i64_array(arr: ArrowPyArray, name: &str) -> PyResult<Int64Array> {
    downcast_array(arr, name, "int64")
}

pub fn as_bool_array(arr: ArrowPyArray, name: &str) -> PyResult<BooleanArray> {
    downcast_non_null(arr, name, "bool")
}

pub fn as_timestamp_us_array(arr: ArrowPyArray, name: &str) -> PyResult<TimestampMicrosecondArray> {
    downcast_non_null(arr, name, "timestamp[us]")
}

pub fn as_nullable_timestamp_us_array(
    arr: ArrowPyArray,
    name: &str,
) -> PyResult<TimestampMicrosecondArray> {
    downcast_array(arr, name, "timestamp[us]")
}

// ---------------------------------------------------------------------------
// Input: reading values
// ---------------------------------------------------------------------------

/// The value buffer of a primitive array, without copying. Null slots hold arbitrary values.
pub fn arrow_values<T: ArrowPrimitiveType>(array: &PrimitiveArray<T>) -> &[T::Native] {
    array.values()
}

/// A `uint64` array read as `usize`, without copying.
#[cfg(target_pointer_width = "64")]
pub fn arrow_usize_values(array: &PrimitiveArray<UInt64Type>) -> &[usize] {
    let values = arrow_values(array);
    // SAFETY: `u64` and `usize` have the same layout on 64-bit targets.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<usize>(), values.len()) }
}

pub fn arrow_bool_values(array: &BooleanArray) -> Vec<bool> {
    (0..array.len()).map(|i| array.value(i)).collect()
}

/// Signed ids or offsets as `usize`; negative values become 0.
pub fn clamped_usize_values(values: &[i64]) -> Vec<usize> {
    values.iter().map(|&v| v.max(0) as usize).collect()
}

/// One flag per row, true where no column is null. `None` when there are no nulls at all.
///
/// All arrays must have the same length. This is not checked here: the length of the first
/// is used, and a shorter array that holds nulls panics.
pub fn arrow_valid_rows(arrays: &[&dyn Array]) -> Option<Vec<bool>> {
    if arrays.iter().all(|a| a.null_count() == 0) {
        return None;
    }
    let nulls: Vec<_> = arrays.iter().filter_map(|a| a.nulls()).collect();
    Some(
        (0..arrays[0].len())
            .map(|idx| nulls.iter().all(|n| n.is_valid(idx)))
            .collect(),
    )
}

/// Columns this long are converted on the rayon pool; a serial pass over 25M rows costs ~60 ms.
const PARALLEL_MIN_LEN: usize = 1 << 16;

/// Millisecond timestamps as `f64` seconds, the unit the timed kernels take.
///
/// [`NULL_TIMESTAMP_SENTINEL_MS`] becomes NaN, which the kernels skip as a missing row.
pub fn ms_to_seconds(values: &[i64]) -> Vec<f64> {
    let convert = |&t: &i64| {
        if t == NULL_TIMESTAMP_SENTINEL_MS {
            f64::NAN
        } else {
            t as f64 / MILLISECONDS_PER_SECOND
        }
    };
    if values.len() < PARALLEL_MIN_LEN {
        values.iter().map(convert).collect()
    } else {
        values.par_iter().map(convert).collect()
    }
}

/// H3 resolution from a Python integer. `name` is the argument named in the error.
pub fn h3_resolution(resolution: u8, name: &str) -> PyResult<Resolution> {
    Resolution::try_from(resolution).map_err(|_| {
        PyValueError::new_err(format!("{name} must be between 0 and 15, got {resolution}"))
    })
}

// ---------------------------------------------------------------------------
// Input: per-user group offsets
// ---------------------------------------------------------------------------

/// Read a `uint64` Arrow array of row indices or cumulative group ends.
pub trait ArrowIndexArrayExt {
    /// Borrow the values.
    fn as_u64_slice(&self) -> PyResult<&[u64]>;
    /// Copy the values into a `Vec<usize>`, the type most kernels take.
    fn as_slice(&self) -> PyResult<Vec<usize>>;
}

fn index_array(array: &ArrowPyArray) -> PyResult<&UInt64Array> {
    let array = array
        .array()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| PyValueError::new_err("expected uint64 Arrow index array"))?;
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(
            "Arrow index arrays must not contain nulls",
        ));
    }
    Ok(array)
}

#[cfg(target_pointer_width = "64")]
impl ArrowIndexArrayExt for ArrowPyArray {
    fn as_u64_slice(&self) -> PyResult<&[u64]> {
        Ok(arrow_values(index_array(self)?))
    }

    fn as_slice(&self) -> PyResult<Vec<usize>> {
        Ok(arrow_usize_values(index_array(self)?).to_vec())
    }
}

/// Turn cumulative group ends into `(start, end)` pairs, unchecked.
pub fn ranges_from_cumulative_ends(ends: &[usize]) -> Vec<(usize, usize)> {
    let mut start = 0usize;
    ends.iter()
        .map(|&end| {
            let range = (start, end);
            start = end;
            range
        })
        .collect()
}

/// Turn cumulative group ends into `(start, end)` pairs that cover `0..value_len`.
pub fn ranges_from_ends(ends: ArrowPyArray, value_len: usize) -> PyResult<Vec<(usize, usize)>> {
    let ends = ends.as_u64_slice()?;
    let mut start = 0usize;
    let mut ranges = Vec::with_capacity(ends.len());
    for &end in ends {
        let end = usize::try_from(end)
            .map_err(|_| PyValueError::new_err("group end exceeds platform index range"))?;
        if end < start || end > value_len {
            return Err(PyValueError::new_err(
                "group ends must be monotonic and within input bounds",
            ));
        }
        ranges.push((start, end));
        start = end;
    }
    if start != value_len {
        return Err(PyValueError::new_err(
            "final group end must equal input length",
        ));
    }
    Ok(ranges)
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// Wrap any Arrow array for return to Python.
pub fn into_arrow(array: impl Array + 'static) -> ArrowPyArray {
    ArrowPyArray::from_array_ref(Arc::new(array) as ArrayRef)
}

pub fn f64_results_into_arrow(results: Vec<f64>) -> ArrowPyArray {
    into_arrow(Float64Array::from(results))
}

/// [`f64_results_into_arrow`] with NaN and infinities stored as nulls.
pub fn f64_results_into_arrow_nullable(results: Vec<f64>) -> ArrowPyArray {
    into_arrow(Float64Array::from_iter(
        results
            .into_iter()
            .map(|value| value.is_finite().then_some(value)),
    ))
}

pub fn u32_results_into_arrow(results: Vec<u32>) -> ArrowPyArray {
    into_arrow(UInt32Array::from(results))
}

pub fn u64_results_into_arrow(results: Vec<u64>) -> ArrowPyArray {
    into_arrow(UInt64Array::from(results))
}

/// [`u64_results_into_arrow`] with `sentinel` stored as null, for kernels (such as H3
/// cell conversion) that use a reserved value to mean "invalid".
pub fn u64_results_into_arrow_nullable(results: Vec<u64>, sentinel: u64) -> ArrowPyArray {
    into_arrow(UInt64Array::from_iter(
        results.into_iter().map(|v| (v != sentinel).then_some(v)),
    ))
}

pub fn i32_results_into_arrow(results: Vec<i32>) -> ArrowPyArray {
    into_arrow(Int32Array::from(results))
}

pub fn i64_results_into_arrow(results: Vec<i64>) -> ArrowPyArray {
    into_arrow(Int64Array::from(results))
}

pub fn bool_results_into_arrow(results: Vec<bool>) -> ArrowPyArray {
    into_arrow(BooleanArray::from(results))
}

/// Widen kernel indices or offsets to the `u64` that Python receives.
pub fn u64_from_usize(values: Vec<usize>) -> Vec<u64> {
    if values.len() < PARALLEL_MIN_LEN {
        values.into_iter().map(|value| value as u64).collect()
    } else {
        values.par_iter().map(|&value| value as u64).collect()
    }
}

/// Kernel seconds as an `int64` Arrow array of milliseconds, the unit Python passes in.
pub fn seconds_into_ms_arrow(seconds: Vec<f64>) -> ArrowPyArray {
    let convert = |&s: &f64| (s * MILLISECONDS_PER_SECOND).round() as i64;
    i64_results_into_arrow(if seconds.len() < PARALLEL_MIN_LEN {
        seconds.iter().map(convert).collect()
    } else {
        seconds.par_iter().map(convert).collect()
    })
}
