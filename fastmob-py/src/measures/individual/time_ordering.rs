use arrow_array::types::{
    Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BooleanArray, LargeStringArray, PrimitiveArray, StringArray, StringViewArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray,
};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, TimeUnit};
use fastmob_core::measures::individual::time_ordering::{
    presorted_ranges_for_u32_codes, run_boundaries, run_boundaries_i64, split_ordered_index_ranges,
    time_ordered_indices_for_u32_codes, time_ordered_indices_single_user,
    validate_non_decreasing_timestamps, validate_non_decreasing_within_ends,
};
use fastmob_core::utils::all_finite;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray;
use rayon::prelude::*;

use crate::utils::{
    NULL_TIMESTAMP_SENTINEL_MS, arrow_u32_values, arrow_u64_values, as_nullable_f64_array,
    as_nullable_i64_array, as_u32_array, as_u64_array, extract_arrow_array, u64_results_into_arrow,
};

use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

enum TimestampValues {
    Second(TimestampSecondArray),
    Millisecond(TimestampMillisecondArray),
    Microsecond(TimestampMicrosecondArray),
    Nanosecond(TimestampNanosecondArray),
    Normalized(Vec<i64>),
}

impl TimestampValues {
    fn values(&self) -> &[i64] {
        match self {
            Self::Second(array) => array.values(),
            Self::Millisecond(array) => array.values(),
            Self::Microsecond(array) => array.values(),
            Self::Nanosecond(array) => array.values(),
            Self::Normalized(values) => values,
        }
    }
}

fn timestamp_values(array: PyArray, name: &str) -> PyResult<TimestampValues> {
    let (array_ref, _field) = array.into_inner();
    macro_rules! timestamp_array {
        ($ty:ty, $variant:ident) => {{
            let array = array_ref
                .as_any()
                .downcast_ref::<$ty>()
                .expect("timestamp datatype and array type must match")
                .clone();
            if array.null_count() == 0 {
                Ok(TimestampValues::$variant(array))
            } else {
                let mut values = array.values().to_vec();
                for (idx, value) in values.iter_mut().enumerate() {
                    if array.is_null(idx) {
                        *value = i64::MIN;
                    }
                }
                Ok(TimestampValues::Normalized(values))
            }
        }};
    }

    match array_ref.data_type() {
        DataType::Timestamp(TimeUnit::Second, _) => timestamp_array!(TimestampSecondArray, Second),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            timestamp_array!(TimestampMillisecondArray, Millisecond)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            timestamp_array!(TimestampMicrosecondArray, Microsecond)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            timestamp_array!(TimestampNanosecondArray, Nanosecond)
        }
        _ => Err(PyValueError::new_err(format!(
            "expected timestamp Arrow array for {name}"
        ))),
    }
}

fn index_results(values: Vec<u64>) -> PyArray {
    u64_results_into_arrow(values)
}

#[pyfunction]
pub fn presorted_user_starts_ends(
    py: Python<'_>,
    uids: &Bound<'_, PyAny>,
) -> PyResult<(PyArray, PyArray)> {
    let uids = as_u32_array(extract_arrow_array(uids, "uids")?, "uids")?;
    let (starts, ends) = py.detach(|| presorted_ranges_for_u32_codes(arrow_u32_values(&uids)));
    Ok((index_results(starts), index_results(ends)))
}

/// Are timestamps non-decreasing across the whole column?
///
/// The no-uid-column case of the presorted precondition: one individual, so
/// there is no grouping to establish and only time order is left.
#[pyfunction]
pub fn validate_timestamps_sorted(py: Python<'_>, timestamps: &Bound<'_, PyAny>) -> PyResult<bool> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    Ok(py.detach(|| validate_non_decreasing_timestamps(timestamps.values())))
}

fn legacy_run_boundaries(array: &dyn Array) -> Option<(Vec<u64>, Vec<u64>)> {
    macro_rules! scan_as {
        ($arrow_type:ty, $scan:path) => {
            if let Some(typed) = array.as_any().downcast_ref::<PrimitiveArray<$arrow_type>>() {
                return Some($scan(typed.values()));
            }
        };
    }

    scan_as!(Int64Type, run_boundaries_i64);
    scan_as!(Int8Type, run_boundaries);
    scan_as!(Int16Type, run_boundaries);
    scan_as!(Int32Type, run_boundaries);
    scan_as!(UInt8Type, run_boundaries);
    scan_as!(UInt16Type, run_boundaries);
    scan_as!(UInt32Type, run_boundaries);
    scan_as!(UInt64Type, run_boundaries);
    scan_as!(Date32Type, run_boundaries);
    scan_as!(Date64Type, run_boundaries);
    scan_as!(TimestampSecondType, run_boundaries);
    scan_as!(TimestampMillisecondType, run_boundaries);
    scan_as!(TimestampMicrosecondType, run_boundaries);
    scan_as!(TimestampNanosecondType, run_boundaries);
    None
}

fn bitmap_word(bits: &BooleanBuffer, start: usize, len: usize) -> u64 {
    bits.inner()
        .bit_chunks(bits.offset() + start, len)
        .iter_padded()
        .next()
        .unwrap_or(0)
}

#[simd]
fn scan_user_changes<S: Simd>(
    simd: S,
    offset: usize,
    len: usize,
    width: usize,
    validity: Option<&BooleanBuffer>,
    timestamps: Option<&[i64]>,
    changed_block: impl Fn(usize) -> u64,
    changed_pair: impl Fn(usize) -> bool,
) -> (Vec<u64>, bool) {
    let mut positions = Vec::new();
    let mut ordered = true;
    let mut i = 1;

    while i + width <= len {
        let mut changed = changed_block(i);
        if let Some(validity) = validity {
            let prev = bitmap_word(validity, offset + i - 1, width);
            let curr = bitmap_word(validity, offset + i, width);
            changed = (changed & curr & prev) | (curr ^ prev);
        }

        if let Some(times) = timestamps {
            let lanes = S::i64s::LEN;
            for lane in (0..width).step_by(lanes) {
                let row = i + lane;
                let prev = S::i64s::from_slice(simd, &times[row - 1..row + lanes - 1]);
                let curr = S::i64s::from_slice(simd, &times[row..row + lanes]);
                ordered &= (curr.simd_lt(prev).to_bitmask() & !(changed >> lane)) == 0;
            }
        }

        while changed != 0 {
            positions.push((offset + i + changed.trailing_zeros() as usize) as u64);
            changed &= changed - 1;
        }

        i += width;
    }

    while i < len {
        let changed = match validity {
            None => changed_pair(i),
            Some(validity) => match (validity.value(offset + i - 1), validity.value(offset + i)) {
                (true, true) => changed_pair(i),
                (prev, curr) => prev != curr,
            },
        };
        if changed {
            positions.push((offset + i) as u64);
        } else if let Some(times) = timestamps {
            ordered &= times[i - 1] <= times[i];
        }
        i += 1;
    }

    (positions, ordered)
}
const USER_SCAN_CHUNK_ROWS: usize = 1 << 16;
const PARALLEL_USER_SCAN_MIN_ROWS: usize = 4 * USER_SCAN_CHUNK_ROWS;

fn collect_user_ends(
    len: usize,
    scan: impl Fn(usize, usize) -> (Vec<u64>, bool) + Sync,
) -> (Vec<u64>, bool) {
    if len == 0 {
        return (Vec::new(), true);
    }

    let (mut ends, ordered) =
        if len < PARALLEL_USER_SCAN_MIN_ROWS || rayon::current_num_threads() == 1 {
            scan(0, len)
        } else {
            let chunks: Vec<_> = (0..len.div_ceil(USER_SCAN_CHUNK_ROWS))
                .into_par_iter()
                .map(|chunk| {
                    let start = chunk * USER_SCAN_CHUNK_ROWS;
                    let end = start.saturating_add(USER_SCAN_CHUNK_ROWS).min(len);
                    // Include the predecessor so this chunk can compare its first row.
                    scan(start.saturating_sub(1), end)
                })
                .collect();
            let ordered = chunks.iter().all(|(_, ordered)| *ordered);
            (
                chunks.into_iter().flat_map(|(ends, _)| ends).collect(),
                ordered,
            )
        };
    ends.push(len as u64);
    (ends, ordered)
}

fn scan_user_ends(array: &dyn Array, timestamps: Option<&[i64]>) -> Option<(Vec<u64>, bool)> {
    let len = array.len();
    let scan_equal = |equal: &(dyn Fn(usize, usize) -> bool + Sync)| {
        collect_user_ends(len, |offset, end| {
            let mut ends = Vec::new();
            let mut ordered = true;
            for row in offset + 1..end {
                if !equal(row - 1, row) {
                    ends.push(row as u64);
                } else if let Some(times) = timestamps {
                    ordered &= times[row - 1] <= times[row];
                }
            }
            (ends, ordered)
        })
    };

    macro_rules! scan_scalar {
        ($typed:expr, $equal:expr) => {{
            let typed = $typed;
            scan_equal(
                &|left, right| match (typed.is_valid(left), typed.is_valid(right)) {
                    (true, true) => ($equal)(typed.value(left), typed.value(right)),
                    (false, false) => true,
                    _ => false,
                },
            )
        }};
    }

    macro_rules! scan_primitive {
        ($arrow_type:ty, $vector:ident, $mask:expr, $equal:expr) => {
            if let Some(typed) = array.as_any().downcast_ref::<PrimitiveArray<$arrow_type>>() {
                let validity = typed.nulls().map(|nulls| nulls.inner());
                fn scan<S: Simd>(
                    simd: S,
                    values: &[<$arrow_type as arrow_array::ArrowPrimitiveType>::Native],
                    offset: usize,
                    validity: Option<&BooleanBuffer>,
                    timestamps: Option<&[i64]>,
                ) -> (Vec<u64>, bool) {
                    let width = S::$vector::LEN;
                    scan_user_changes(
                        simd,
                        offset,
                        values.len(),
                        width,
                        validity,
                        timestamps,
                        |i| {
                            let prev = S::$vector::from_slice(simd, &values[i - 1..i + width - 1]);
                            let curr = S::$vector::from_slice(simd, &values[i..i + width]);
                            ($mask)(prev, curr)
                        },
                        |i| !($equal)(values[i - 1], values[i]),
                    )
                }
                let level = Level::new();
                return Some(collect_user_ends(len, |offset, end| {
                    let values = &typed.values()[offset..end];
                    let times = timestamps.map(|times| &times[offset..end]);
                    dispatch!(level, simd => scan(simd, values, offset, validity, times))
                }));
            }
        };
    }

    macro_rules! scan_integer {
        ($arrow_type:ty, $vector:ident) => {
            scan_primitive!(
                $arrow_type,
                $vector,
                |a: S::$vector, b| (!a.simd_eq(b)).to_bitmask(),
                |a, b| a == b
            );
        };
    }

    macro_rules! scan_float {
        ($arrow_type:ty, $vector:ident, $native:ty) => {
            scan_primitive!(
                $arrow_type,
                $vector,
                |a: S::$vector, b: S::$vector| {
                    (!(a.simd_eq(b) | (!a.simd_eq(a) & !b.simd_eq(b)))).to_bitmask()
                },
                |a: $native, b: $native| a == b || (a.is_nan() && b.is_nan())
            );
        };
    }

    scan_integer!(Int8Type, i8s);
    scan_integer!(Int16Type, i16s);
    scan_integer!(Int32Type, i32s);
    scan_integer!(Int64Type, i64s);
    scan_integer!(UInt8Type, u8s);
    scan_integer!(UInt16Type, u16s);
    scan_integer!(UInt32Type, u32s);
    scan_integer!(UInt64Type, u64s);
    scan_integer!(Date32Type, i32s);
    scan_integer!(Date64Type, i64s);
    scan_integer!(TimestampSecondType, i64s);
    scan_integer!(TimestampMillisecondType, i64s);
    scan_integer!(TimestampMicrosecondType, i64s);
    scan_integer!(TimestampNanosecondType, i64s);
    scan_float!(arrow_array::types::Float32Type, f32s, f32);
    scan_float!(arrow_array::types::Float64Type, f64s, f64);

    if let Some(typed) = array.as_any().downcast_ref::<BooleanArray>() {
        let bits = typed.values();
        let validity = typed.nulls().map(|nulls| nulls.inner());
        let level = Level::new();
        return Some(collect_user_ends(len, |offset, end| {
            let timestamps = timestamps.map(|times| &times[offset..end]);
            dispatch!(level, simd => scan_user_changes(
                simd, offset, end - offset, 64, validity, timestamps,
                |i| bitmap_word(bits, offset + i - 1, 64) ^ bitmap_word(bits, offset + i, 64),
                |i| bits.value(offset + i - 1) != bits.value(offset + i),
            ))
        }));
    }

    macro_rules! scan_array {
        ($array_type:ty, $equal:expr) => {
            if let Some(typed) = array.as_any().downcast_ref::<$array_type>() {
                return Some(scan_scalar!(typed, $equal));
            }
        };
    }

    scan_array!(StringArray, |a, b| a == b);
    scan_array!(LargeStringArray, |a, b| a == b);
    if let Some(typed) = array.as_any().downcast_ref::<StringViewArray>() {
        let views = typed.views();
        return Some(scan_equal(
            &|left, right| match (typed.is_valid(left), typed.is_valid(right)) {
                (true, true) => {
                    let a = views[left];
                    let b = views[right];
                    a == b
                        || ((a as u32) > 12
                            && (a as u32) == (b as u32)
                            && typed.value(left) == typed.value(right))
                }
                (false, false) => true,
                _ => false,
            },
        ));
    }
    scan_array!(arrow_array::Decimal128Array, |a, b| a == b);
    if matches!(array.data_type(), DataType::Null) {
        return Some(scan_equal(&|_, _| true));
    }
    None
}

/// Exclusive ends of contiguous UID runs in an Arrow array.
#[pyfunction]
pub fn compute_presorted_user_ends(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
) -> PyResult<Option<PyArray>> {
    let (array, _field) = extract_arrow_array(values, "values")?.into_inner();
    Ok(py
        .detach(|| scan_user_ends(array.as_ref(), None))
        .map(|(ends, _)| index_results(ends)))
}

/// Return exclusive run ends and whether timestamps are ordered within runs.
#[pyfunction]
pub fn compute_presorted_user_ends_with_timestamps(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    timestamps: &Bound<'_, PyAny>,
) -> PyResult<Option<(PyArray, bool)>> {
    let (array, _field) = extract_arrow_array(values, "values")?.into_inner();
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    if array.len() != timestamps.values().len() {
        return Err(PyValueError::new_err(
            "uids and timestamps must have the same length",
        ));
    }
    Ok(py
        .detach(|| scan_user_ends(array.as_ref(), Some(timestamps.values())))
        .map(|(ends, ordered)| (index_results(ends), ordered)))
}

/// Start/end offsets of each maximal run of equal uid values, or `None` when
/// the column's type is not one this can scan directly.
///
/// Only fixed-width primitive columns with no nulls are handled: those are a
/// flat buffer whose runs are found by comparing adjacent elements, which is
/// what makes this an order of magnitude cheaper than `run_end_encode`.
/// Anything else (strings, dictionaries, a column with nulls) returns `None`
/// so the caller can fall back rather than get a subtly different grouping.
#[pyfunction]
pub fn value_run_boundaries(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
) -> PyResult<Option<(PyArray, PyArray)>> {
    let (array, _field) = extract_arrow_array(values, "values")?.into_inner();
    if array.null_count() != 0 {
        return Ok(None);
    }
    Ok(py
        .detach(|| legacy_run_boundaries(array.as_ref()))
        .map(|(starts, ends)| (index_results(starts), index_results(ends))))
}

/// Validate that timestamps rise within every run delimited by `ends`.
///
/// The counterpart to `validate_grouped_user_timestamps` for callers that
/// already hold run boundaries -- deriving them from a `run_end_encode` scan is
/// cheaper than dense-coding the uid column when the answer turns out to be yes.
#[pyfunction]
pub fn validate_timestamps_within_ends(
    py: Python<'_>,
    timestamps: &Bound<'_, PyAny>,
    ends: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let ends = as_u64_array(extract_arrow_array(ends, "ends")?, "ends")?;
    Ok(py.detach(|| {
        validate_non_decreasing_within_ends(timestamps.values(), arrow_u64_values(&ends))
    }))
}

/// Do the coordinate columns hold only finite, non-null values?
///
/// The other half of the presorted fast path's precondition: those kernels sum
/// coordinates with no per-row validity test, so they may only be used on data
/// the `indexed` kernels would not have filtered.
#[pyfunction]
pub fn coordinates_all_finite(
    py: Python<'_>,
    latitudes: &Bound<'_, PyAny>,
    longitudes: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let latitudes =
        as_nullable_f64_array(extract_arrow_array(latitudes, "latitudes")?, "latitudes")?;
    let longitudes =
        as_nullable_f64_array(extract_arrow_array(longitudes, "longitudes")?, "longitudes")?;
    if latitudes.null_count() != 0 || longitudes.null_count() != 0 {
        return Ok(false);
    }
    Ok(py.detach(|| all_finite(latitudes.values()) && all_finite(longitudes.values())))
}

/// Do the millisecond timestamps hold only real values?
///
/// Null timestamps reach the kernels as the `NULL_TIMESTAMP_SENTINEL_MS` sentinel (or, for a column
/// that still carries Arrow nulls, as nulls); the indexed kernels skip those rows, the contiguous
/// ones cannot. The companion of `coordinates_all_finite` for the timestamp column.
#[pyfunction]
pub fn timestamps_ms_all_valid(py: Python<'_>, timestamps_ms: PyArray) -> PyResult<bool> {
    let timestamps = as_nullable_i64_array(timestamps_ms, "timestamps_ms")?;
    if timestamps.null_count() != 0 {
        return Ok(false);
    }
    let values = timestamps.values();
    Ok(py.detach(|| values.par_iter().all(|&t| t != NULL_TIMESTAMP_SENTINEL_MS)))
}

#[pyfunction]
#[pyo3(signature = (uids, timestamps, num_groups = None))]
pub fn time_ordered_user_indices(
    py: Python<'_>,
    uids: Option<&Bound<'_, PyAny>>,
    timestamps: &Bound<'_, PyAny>,
    num_groups: Option<usize>,
) -> PyResult<(PyArray, PyArray)> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let ordered = if let Some(uids) = uids {
        let uids = as_u32_array(extract_arrow_array(uids, "uids")?, "uids")?;
        let num_groups = num_groups.ok_or_else(|| {
            PyValueError::new_err("num_groups is required when uids are provided")
        })?;
        py.detach(|| {
            time_ordered_indices_for_u32_codes(
                arrow_u32_values(&uids),
                timestamps.values(),
                num_groups,
            )
        })
        .map_err(PyValueError::new_err)?
    } else {
        py.detach(|| time_ordered_indices_single_user(timestamps.values()))
    };
    let (indices, ends) = split_ordered_index_ranges(ordered);
    Ok((index_results(indices), index_results(ends)))
}
