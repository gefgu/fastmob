use arrow_array::types::{
    Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, Float64Array, LargeStringArray, PrimitiveArray, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray,
};
use arrow_schema::{DataType, TimeUnit};
use fastmob_core::measures::individual::time_ordering::{
    grouped_string_run_boundaries, presorted_ranges_for_u32_codes, run_boundaries,
    run_boundaries_i64, split_ordered_index_ranges, string_run_boundaries,
    time_ordered_indices_for_u32_codes, time_ordered_indices_single_user,
    validate_non_decreasing_timestamps, validate_non_decreasing_within_ends,
};
use fastmob_core::utils::all_finite;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::utils::{
    NULL_TIMESTAMP_SENTINEL_MS, arrow_values, as_nullable_f64_array, as_nullable_i64_array,
    as_u32_array, as_u64_array, extract_arrow_array, i64_results_into_arrow, into_arrow,
    u64_results_into_arrow,
};

/// The `i64` values of a timestamp column of any unit, with nulls written as
/// [`NULL_TIMESTAMP_SENTINEL_MS`]. Borrows the Arrow buffer when there are no nulls.
pub(crate) enum TimestampValues {
    Second(TimestampSecondArray),
    Millisecond(TimestampMillisecondArray),
    Microsecond(TimestampMicrosecondArray),
    Nanosecond(TimestampNanosecondArray),
    Normalized(Vec<i64>),
}

impl TimestampValues {
    pub(crate) fn values(&self) -> &[i64] {
        match self {
            Self::Second(array) => array.values(),
            Self::Millisecond(array) => array.values(),
            Self::Microsecond(array) => array.values(),
            Self::Nanosecond(array) => array.values(),
            Self::Normalized(values) => values,
        }
    }
}

pub(crate) fn timestamp_values(array: ArrowPyArray, name: &str) -> PyResult<TimestampValues> {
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
                        *value = NULL_TIMESTAMP_SENTINEL_MS;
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

/// `(starts, ends)` of each user's run in a uid column that is already grouped.
#[pyfunction]
pub fn presorted_user_starts_ends(
    py: Python<'_>,
    uids: &Bound<'_, PyAny>,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let uids = as_u32_array(extract_arrow_array(uids, "uids")?, "uids")?;
    let (starts, ends) = py.detach(|| presorted_ranges_for_u32_codes(arrow_values(&uids)));
    Ok((u64_results_into_arrow(starts), u64_results_into_arrow(ends)))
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

/// `(starts, ends, grouped)`; `grouped` is `None` when grouping was not checked.
type RunScan = (Vec<u64>, Vec<u64>, Option<bool>);

/// Find runs batch by batch, stopping at the first value that starts a second run.
fn grouped_boundaries<T: Eq + std::hash::Hash>(
    values: &[T],
    scan: impl Fn(&[T]) -> (Vec<u64>, Vec<u64>),
) -> RunScan {
    let mut seen = FxHashSet::default();
    let mut starts = Vec::new();
    let mut offset: usize = 0;
    let mut batch_size = 256;
    while offset < values.len() {
        let end = offset.saturating_add(batch_size).min(values.len());
        // Overlap by one row so runs spanning a batch boundary stay intact.
        let base = offset.saturating_sub(1);
        let (batch_starts, _) = scan(&values[base..end]);
        for start in batch_starts.into_iter().skip(usize::from(offset != 0)) {
            let start = base + start as usize;
            if !seen.insert(&values[start]) {
                return (Vec::new(), Vec::new(), Some(false));
            }
            starts.push(start as u64);
        }
        offset = end;
        // Probe a short prefix first, then use larger parallel scans for long runs.
        batch_size = (batch_size * 8).min(1 << 22);
    }

    let mut ends: Vec<_> = starts.iter().copied().skip(1).collect();
    if !starts.is_empty() {
        ends.push(values.len() as u64);
    }
    (starts, ends, Some(true))
}

/// Scan `array` for runs of equal adjacent values. `None` when the type is neither
/// a flat primitive nor a string this scan handles.
fn scan_runs(py: Python<'_>, array: &dyn Array, check_grouped: bool) -> Option<RunScan> {
    macro_rules! scan_as {
        ($arrow_type:ty, $scan:path) => {
            if let Some(typed) = array.as_any().downcast_ref::<PrimitiveArray<$arrow_type>>() {
                let values = typed.values();
                return Some(py.detach(|| {
                    if check_grouped {
                        grouped_boundaries(values, $scan)
                    } else {
                        let (starts, ends) = $scan(values);
                        (starts, ends, None)
                    }
                }));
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

    macro_rules! scan_strings {
        ($array_type:ty) => {
            if let Some(typed) = array.as_any().downcast_ref::<$array_type>() {
                let offsets = typed.value_offsets();
                let data = typed.value_data();
                return Some(py.detach(|| {
                    if check_grouped {
                        match grouped_string_run_boundaries(offsets, data) {
                            Some((starts, ends)) => (starts, ends, Some(true)),
                            None => (Vec::new(), Vec::new(), Some(false)),
                        }
                    } else {
                        let (starts, ends) = string_run_boundaries(offsets, data);
                        (starts, ends, None)
                    }
                }));
            }
        };
    }

    scan_strings!(StringArray);
    scan_strings!(LargeStringArray);
    None
}

/// `(starts, ends)` of each maximal run of equal adjacent values.
///
/// Only integer, date, timestamp and string columns without nulls are handled: their runs
/// are found by comparing adjacent elements, an order of magnitude cheaper than
/// `run_end_encode`. Anything else (floats, string views, dictionaries, nulls) returns
/// `None` so the caller can fall back rather than get a subtly different grouping.
#[pyfunction]
pub fn value_run_boundaries(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
) -> PyResult<Option<(ArrowPyArray, ArrowPyArray)>> {
    let (array, _field) = extract_arrow_array(values, "values")?.into_inner();
    if array.null_count() != 0 {
        return Ok(None);
    }
    Ok(scan_runs(py, array.as_ref(), false)
        .map(|(starts, ends, _)| (u64_results_into_arrow(starts), u64_results_into_arrow(ends))))
}

/// [`value_run_boundaries`] plus whether the column is grouped (no value starts two
/// runs). The offsets are empty when it is not.
#[pyfunction]
pub fn value_run_boundaries_try_presorted(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
) -> PyResult<Option<(ArrowPyArray, ArrowPyArray, bool)>> {
    let (array, _field) = extract_arrow_array(values, "values")?.into_inner();
    if array.null_count() != 0 {
        return Ok(None);
    }
    Ok(
        scan_runs(py, array.as_ref(), true).map(|(starts, ends, grouped)| {
            (
                u64_results_into_arrow(starts),
                u64_results_into_arrow(ends),
                grouped.unwrap_or(false),
            )
        }),
    )
}

/// Are timestamps non-decreasing within every run delimited by `ends`?
///
/// For callers that already hold run boundaries, which are cheaper to get than
/// dense codes for the uid column.
#[pyfunction]
pub fn validate_timestamps_within_ends(
    py: Python<'_>,
    timestamps: &Bound<'_, PyAny>,
    ends: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let ends = as_u64_array(extract_arrow_array(ends, "ends")?, "ends")?;
    Ok(py.detach(|| validate_non_decreasing_within_ends(timestamps.values(), arrow_values(&ends))))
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
/// A null timestamp reaches the kernels as [`NULL_TIMESTAMP_SENTINEL_MS`] or as an
/// Arrow null. The indexed kernels skip such rows; the presorted ones cannot. This is
/// the timestamp counterpart of [`coordinates_all_finite`].
#[pyfunction]
pub fn timestamps_ms_all_valid(py: Python<'_>, timestamps_ms: ArrowPyArray) -> PyResult<bool> {
    let timestamps = as_nullable_i64_array(timestamps_ms, "timestamps_ms")?;
    if timestamps.null_count() != 0 {
        return Ok(false);
    }
    let values = timestamps.values();
    Ok(py.detach(|| values.par_iter().all(|&t| t != NULL_TIMESTAMP_SENTINEL_MS)))
}

/// `(indices, ends)` listing each user's rows in time order. Without `uids`, all rows
/// belong to one user.
#[pyfunction]
#[pyo3(signature = (uids, timestamps, num_groups = None))]
pub fn time_ordered_user_indices(
    py: Python<'_>,
    uids: Option<&Bound<'_, PyAny>>,
    timestamps: &Bound<'_, PyAny>,
    num_groups: Option<usize>,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let ordered = if let Some(uids) = uids {
        let uids = as_u32_array(extract_arrow_array(uids, "uids")?, "uids")?;
        let num_groups = num_groups.ok_or_else(|| {
            PyValueError::new_err("num_groups is required when uids are provided")
        })?;
        py.detach(|| {
            time_ordered_indices_for_u32_codes(arrow_values(&uids), timestamps.values(), num_groups)
        })
        .map_err(PyValueError::new_err)?
    } else {
        py.detach(|| time_ordered_indices_single_user(timestamps.values()))
    };
    let (indices, ends) = split_ordered_index_ranges(ordered);
    Ok((
        u64_results_into_arrow(indices),
        u64_results_into_arrow(ends),
    ))
}

/// Unix milliseconds from Arrow timestamp ticks, `per_ms` of them in a millisecond.
///
/// Rounds down, as the dataframe libraries do. A null becomes [`NULL_TIMESTAMP_SENTINEL_MS`].
#[pyfunction]
pub fn epoch_ms(py: Python<'_>, ticks: ArrowPyArray, per_ms: i64) -> PyResult<ArrowPyArray> {
    let ticks = as_nullable_i64_array(ticks, "ticks")?;
    fn divide<const PER_MS: i64>(ticks: &[i64]) -> Vec<i64> {
        ticks.par_iter().map(|t| t.div_euclid(PER_MS)).collect()
    }
    let divide = match per_ms {
        1 => divide::<1>,
        1_000 => divide::<1_000>,
        1_000_000 => divide::<1_000_000>,
        _ => return Err(PyValueError::new_err("per_ms must be 1, 1000 or 1000000")),
    };
    Ok(i64_results_into_arrow(py.detach(|| {
        let mut milliseconds = divide(ticks.values());
        if let Some(nulls) = ticks.nulls() {
            for (row, value) in milliseconds.iter_mut().enumerate() {
                if nulls.is_null(row) {
                    *value = NULL_TIMESTAMP_SENTINEL_MS;
                }
            }
        }
        milliseconds
    })))
}

/// Where each timestamp falls in a repeating cycle, such as the hour of the day: of the periods
/// of `period` ticks counted from `offset` periods before 1970, modulo `cycle`. Nulls stay null.
#[pyfunction]
pub fn clock_field(
    py: Python<'_>,
    ticks: ArrowPyArray,
    period: i64,
    offset: i64,
    cycle: i64,
) -> PyResult<ArrowPyArray> {
    if period <= 0 || cycle <= 0 {
        return Err(PyValueError::new_err("period and cycle must be positive"));
    }
    let ticks = as_nullable_i64_array(ticks, "ticks")?;
    let values: Vec<f64> = py.detach(|| {
        ticks
            .values()
            .par_iter()
            .map(|t| (t.div_euclid(period) + offset).rem_euclid(cycle) as f64)
            .collect()
    });
    Ok(into_arrow(Float64Array::new(
        values.into(),
        ticks.nulls().cloned(),
    )))
}
