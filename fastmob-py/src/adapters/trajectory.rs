//! Runners that turn Arrow columns into slices and call a kernel without the GIL.
//!
//! Most runners do the same three steps:
//!
//! 1. Check the column types (and nulls) and that the lengths agree.
//! 2. Check the per-user `ends` (and `indices`).
//! 3. Call `operation` on a view of the slices, with the GIL released.
//!
//! The exceptions:
//!
//! - [`run_ranges_timed_coordinate_arrow`] checks neither lengths nor ranges.
//! - [`run_two_sequence_arrow`] has no `ends` to check.
//! - [`run_presorted_group_coordinate_arrow`] accepts null rows, although it is presorted, and
//!   reports them in `valid_rows`.
//!
//! The result of `operation` is returned as it is, so each binding shapes its own output.
//!
//! Which runner to use:
//!
//! - **presorted**: each user's rows are already one contiguous slice; nulls are rejected.
//! - **indexed**: `indices` lists the rows user by user; nulls are reported in `valid_rows`.
//! - **timed**: the view also has a time column, in the unit given by the runner's name.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use fastmob_core::utils::{validate_ends, validate_indexed_ends};

use crate::utils::{
    ArrowIndexArrayExt, arrow_usize_values, arrow_valid_rows, arrow_values, as_f64_array,
    as_i64_array, as_nullable_f64_array, as_nullable_i64_array, as_u64_array, ms_to_seconds,
};

// ---------------------------------------------------------------------------
// Views handed to `operation`
// ---------------------------------------------------------------------------

pub struct CoordinateView<'a> {
    pub latitudes: &'a [f64],
    pub longitudes: &'a [f64],
}

pub struct IndexedCoordinateView<'a> {
    pub coordinates: CoordinateView<'a>,
    pub indices: &'a [usize],
    pub ends: &'a [usize],
    pub valid_rows: Option<&'a [bool]>,
}

/// `T` is the time representation: `f64` (the default, what most kernels take) or `i64`
/// milliseconds when a kernel reads the Arrow column as it is.
pub struct TimedCoordinateView<'a, T = f64> {
    pub latitudes: &'a [f64],
    pub longitudes: &'a [f64],
    pub times: &'a [T],
}

pub struct IndexedTimedCoordinateView<'a, T = f64> {
    pub coordinates: TimedCoordinateView<'a, T>,
    pub indices: &'a [usize],
    pub ends: &'a [usize],
    pub valid_rows: Option<&'a [bool]>,
}

/// One point per user (`group_*`, for example the home) next to that user's rows.
pub struct GroupCoordinateView<'a> {
    pub group_latitudes: &'a [f64],
    pub group_longitudes: &'a [f64],
    pub row_latitudes: &'a [f64],
    pub row_longitudes: &'a [f64],
    pub valid_rows: Option<&'a [bool]>,
}

pub struct IndexedGroupCoordinateView<'a> {
    pub coordinates: GroupCoordinateView<'a>,
    pub indices: &'a [usize],
    pub ends: &'a [usize],
}

// ---------------------------------------------------------------------------
// Length checks
// ---------------------------------------------------------------------------

pub fn validate_coordinate_lengths(latitudes_len: usize, longitudes_len: usize) -> PyResult<()> {
    if latitudes_len != longitudes_len {
        return Err(PyValueError::new_err(
            "latitudes and longitudes must have the same length",
        ));
    }
    Ok(())
}

fn validate_timed_coordinate_lengths(
    latitudes_len: usize,
    longitudes_len: usize,
    times_len: usize,
) -> PyResult<()> {
    validate_coordinate_lengths(latitudes_len, longitudes_len)?;
    if latitudes_len != times_len {
        return Err(PyValueError::new_err(
            "latitudes, longitudes, and time values must have the same length",
        ));
    }
    Ok(())
}

fn validate_group_coordinate_lengths(
    group_latitudes_len: usize,
    group_longitudes_len: usize,
    row_latitudes_len: usize,
    row_longitudes_len: usize,
    group_len: usize,
) -> PyResult<()> {
    validate_coordinate_lengths(group_latitudes_len, group_longitudes_len)?;
    validate_coordinate_lengths(row_latitudes_len, row_longitudes_len)?;
    if group_latitudes_len != group_len {
        return Err(PyValueError::new_err(
            "group coordinate arrays must match the number of groups",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Coordinates only
// ---------------------------------------------------------------------------

/// Presorted latitude/longitude.
pub fn run_presorted_coordinate_arrow<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(CoordinateView<'_>, &[usize]) -> T + Send,
    T: Send,
{
    let latitudes = as_f64_array(latitudes, "latitudes")?;
    let longitudes = as_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let coordinates = CoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
    };
    let ends = ends.as_slice()?;
    validate_ends(coordinates.latitudes.len(), &ends).map_err(PyValueError::new_err)?;
    Ok(py.detach(|| operation(coordinates, &ends)))
}

/// Indexed latitude/longitude.
pub fn run_indexed_coordinate_arrow<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(IndexedCoordinateView<'_>) -> T + Send,
    T: Send,
{
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let indices = indices.as_slice()?;
    let ends = ends.as_slice()?;
    validate_indexed_ends(latitudes.len(), &indices, &ends).map_err(PyValueError::new_err)?;

    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes]);
    let coordinates = CoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
    };
    Ok(py.detach(|| {
        operation(IndexedCoordinateView {
            coordinates,
            indices: &indices,
            ends: &ends,
            valid_rows: valid_rows.as_deref(),
        })
    }))
}

// ---------------------------------------------------------------------------
// Coordinates and an `f64` time column
// ---------------------------------------------------------------------------

/// Presorted latitude/longitude/time, time in `f64` (seconds, or hour of day).
pub fn run_presorted_timed_coordinate_arrow<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    times: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(TimedCoordinateView<'_>, &[usize]) -> T + Send,
    T: Send,
{
    let latitudes = as_f64_array(latitudes, "latitudes")?;
    let longitudes = as_f64_array(longitudes, "longitudes")?;
    let times = as_f64_array(times, "times")?;
    validate_timed_coordinate_lengths(latitudes.len(), longitudes.len(), times.len())?;
    let coordinates = TimedCoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
        times: arrow_values(&times),
    };
    let ends = ends.as_slice()?;
    validate_ends(coordinates.latitudes.len(), &ends).map_err(PyValueError::new_err)?;
    Ok(py.detach(|| operation(coordinates, &ends)))
}

/// Indexed latitude/longitude/time, time in `f64` (seconds, or hour of day).
pub fn run_indexed_timed_coordinate_arrow<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    times: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(IndexedTimedCoordinateView<'_>) -> T + Send,
    T: Send,
{
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let times = as_nullable_f64_array(times, "times")?;
    validate_timed_coordinate_lengths(latitudes.len(), longitudes.len(), times.len())?;
    let indices = indices.as_slice()?;
    let ends = ends.as_slice()?;
    validate_indexed_ends(latitudes.len(), &indices, &ends).map_err(PyValueError::new_err)?;

    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes, &times]);
    let coordinates = TimedCoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
        times: arrow_values(&times),
    };
    Ok(py.detach(|| {
        operation(IndexedTimedCoordinateView {
            coordinates,
            indices: &indices,
            ends: &ends,
            valid_rows: valid_rows.as_deref(),
        })
    }))
}

/// Latitude/longitude/seconds for kernels that take their own `(start, end)` ranges.
///
/// Only types and nulls are checked here, not lengths or ranges.
pub fn run_ranges_timed_coordinate_arrow<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_s: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(TimedCoordinateView<'_>) -> T + Send,
    T: Send,
{
    let latitudes = as_f64_array(latitudes, "latitudes")?;
    let longitudes = as_f64_array(longitudes, "longitudes")?;
    let timestamps_s = as_f64_array(timestamps_s, "timestamps_s")?;
    let coordinates = TimedCoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
        times: arrow_values(&timestamps_s),
    };
    Ok(py.detach(|| operation(coordinates)))
}

// ---------------------------------------------------------------------------
// Coordinates and `i64` millisecond timestamps
// ---------------------------------------------------------------------------

/// Presorted, timestamps passed through as `i64` milliseconds (no conversion, no copy).
///
/// For kernels generic over `fastmob_core::preprocessing::segment::Timestamp`.
pub fn run_presorted_timed_coordinate_arrow_raw_ms<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(TimedCoordinateView<'_, i64>, &[usize]) -> T + Send,
    T: Send,
{
    let latitudes = as_f64_array(latitudes, "latitudes")?;
    let longitudes = as_f64_array(longitudes, "longitudes")?;
    let timestamps_ms = as_i64_array(timestamps_ms, "timestamps_ms")?;
    validate_timed_coordinate_lengths(latitudes.len(), longitudes.len(), timestamps_ms.len())?;
    let coordinates = TimedCoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
        times: arrow_values(&timestamps_ms),
    };
    let ends = ends.as_slice()?;
    validate_ends(coordinates.latitudes.len(), &ends).map_err(PyValueError::new_err)?;
    Ok(py.detach(|| operation(coordinates, &ends)))
}

/// Indexed counterpart of [`run_presorted_timed_coordinate_arrow_raw_ms`].
///
/// Nulls (including null timestamps) are reported through `valid_rows`.
pub fn run_indexed_timed_coordinate_arrow_raw_ms<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(IndexedTimedCoordinateView<'_, i64>) -> T + Send,
    T: Send,
{
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let timestamps_ms = as_nullable_i64_array(timestamps_ms, "timestamps_ms")?;
    validate_timed_coordinate_lengths(latitudes.len(), longitudes.len(), timestamps_ms.len())?;
    // Borrowed from the Arrow buffer: copying the index array into a `Vec<usize>` cost ~30 ms
    // per 25M rows.
    let indices = as_u64_array(indices, "indices")?;
    let indices = arrow_usize_values(&indices);
    let ends = ends.as_slice()?;
    validate_indexed_ends(latitudes.len(), indices, &ends).map_err(PyValueError::new_err)?;

    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes, &timestamps_ms]);
    let coordinates = TimedCoordinateView {
        latitudes: arrow_values(&latitudes),
        longitudes: arrow_values(&longitudes),
        times: arrow_values(&timestamps_ms),
    };
    Ok(py.detach(|| {
        operation(IndexedTimedCoordinateView {
            coordinates,
            indices,
            ends: &ends,
            valid_rows: valid_rows.as_deref(),
        })
    }))
}

/// Presorted, `i64` millisecond timestamps handed to `operation` as `f64` seconds.
///
/// The conversion happens once here, so the core kernels only know about seconds.
pub fn run_presorted_timed_coordinate_arrow_ms<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(TimedCoordinateView<'_>, &[usize]) -> T + Send,
    T: Send,
{
    run_presorted_timed_coordinate_arrow_raw_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        ends,
        |view, ends| {
            let times_s = ms_to_seconds(view.times);
            let view = TimedCoordinateView {
                latitudes: view.latitudes,
                longitudes: view.longitudes,
                times: &times_s,
            };
            operation(view, ends)
        },
    )
}

/// Indexed counterpart of [`run_presorted_timed_coordinate_arrow_ms`].
pub fn run_indexed_timed_coordinate_arrow_ms<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(IndexedTimedCoordinateView<'_>) -> T + Send,
    T: Send,
{
    run_indexed_timed_coordinate_arrow_raw_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        indices,
        ends,
        |view| {
            let times_s = ms_to_seconds(view.coordinates.times);
            operation(IndexedTimedCoordinateView {
                coordinates: TimedCoordinateView {
                    latitudes: view.coordinates.latitudes,
                    longitudes: view.coordinates.longitudes,
                    times: &times_s,
                },
                indices: view.indices,
                ends: view.ends,
                valid_rows: view.valid_rows,
            })
        },
    )
}

/// The rows a timed kernel reads: each user's `(start, end)` slice where it is stored, or rows
/// listed by indices.
pub enum TimedRows<'v, 'r> {
    InPlace(TimedCoordinateView<'v>, &'r [(usize, usize)]),
    Indexed(IndexedTimedCoordinateView<'v>),
}

/// [`run_indexed_timed_coordinate_arrow_ms`] when `indices` is given, else
/// [`run_presorted_timed_coordinate_arrow_ms`] with `ends` turned into ranges.
pub fn run_timed_coordinate_rows_arrow_ms<T, F>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(TimedRows<'_, '_>) -> T + Send,
    T: Send,
{
    match indices {
        Some(indices) => run_indexed_timed_coordinate_arrow_ms(
            py,
            latitudes,
            longitudes,
            timestamps_ms,
            indices,
            ends,
            |view| operation(TimedRows::Indexed(view)),
        ),
        None => run_presorted_timed_coordinate_arrow_ms(
            py,
            latitudes,
            longitudes,
            timestamps_ms,
            ends,
            |view, ends| operation(TimedRows::InPlace(view, &ranges_of(ends))),
        ),
    }
}

/// Each user's `(start, end)` from the exclusive `ends`.
pub fn ranges_of(ends: &[usize]) -> Vec<(usize, usize)> {
    let starts = std::iter::once(0).chain(ends.iter().copied());
    starts.zip(ends.iter().copied()).collect()
}

// ---------------------------------------------------------------------------
// One point per user plus that user's rows
// ---------------------------------------------------------------------------

/// Presorted rows with one (non-null) point per user.
pub fn run_presorted_group_coordinate_arrow<T, F>(
    py: Python<'_>,
    group_latitudes: ArrowPyArray,
    group_longitudes: ArrowPyArray,
    row_latitudes: ArrowPyArray,
    row_longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(GroupCoordinateView<'_>, &[usize]) -> T + Send,
    T: Send,
{
    let group_latitudes = as_f64_array(group_latitudes, "group_latitudes")?;
    let group_longitudes = as_f64_array(group_longitudes, "group_longitudes")?;
    let row_latitudes = as_nullable_f64_array(row_latitudes, "row_latitudes")?;
    let row_longitudes = as_nullable_f64_array(row_longitudes, "row_longitudes")?;
    let ends = ends.as_slice()?;
    validate_group_coordinate_lengths(
        group_latitudes.len(),
        group_longitudes.len(),
        row_latitudes.len(),
        row_longitudes.len(),
        ends.len(),
    )?;
    validate_ends(row_latitudes.len(), &ends).map_err(PyValueError::new_err)?;
    let valid_rows = arrow_valid_rows(&[&row_latitudes, &row_longitudes]);
    let coordinates = GroupCoordinateView {
        group_latitudes: arrow_values(&group_latitudes),
        group_longitudes: arrow_values(&group_longitudes),
        row_latitudes: arrow_values(&row_latitudes),
        row_longitudes: arrow_values(&row_longitudes),
        valid_rows: valid_rows.as_deref(),
    };
    Ok(py.detach(|| operation(coordinates, &ends)))
}

/// Indexed counterpart of [`run_presorted_group_coordinate_arrow`].
pub fn run_indexed_group_coordinate_arrow<T, F>(
    py: Python<'_>,
    group_latitudes: ArrowPyArray,
    group_longitudes: ArrowPyArray,
    row_latitudes: ArrowPyArray,
    row_longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    operation: F,
) -> PyResult<T>
where
    F: FnOnce(IndexedGroupCoordinateView<'_>) -> T + Send,
    T: Send,
{
    let indices = indices.as_slice()?;
    let ends = ends.as_slice()?;

    let group_latitudes = as_f64_array(group_latitudes, "group_latitudes")?;
    let group_longitudes = as_f64_array(group_longitudes, "group_longitudes")?;
    let row_latitudes = as_nullable_f64_array(row_latitudes, "row_latitudes")?;
    let row_longitudes = as_nullable_f64_array(row_longitudes, "row_longitudes")?;
    validate_group_coordinate_lengths(
        group_latitudes.len(),
        group_longitudes.len(),
        row_latitudes.len(),
        row_longitudes.len(),
        ends.len(),
    )?;
    validate_indexed_ends(row_latitudes.len(), &indices, &ends).map_err(PyValueError::new_err)?;
    let valid_rows = arrow_valid_rows(&[&row_latitudes, &row_longitudes]);
    let coordinates = GroupCoordinateView {
        group_latitudes: arrow_values(&group_latitudes),
        group_longitudes: arrow_values(&group_longitudes),
        row_latitudes: arrow_values(&row_latitudes),
        row_longitudes: arrow_values(&row_longitudes),
        valid_rows: valid_rows.as_deref(),
    };
    Ok(py.detach(|| {
        operation(IndexedGroupCoordinateView {
            coordinates,
            indices: &indices,
            ends: &ends,
        })
    }))
}

// ---------------------------------------------------------------------------
// Two independent sequences
// ---------------------------------------------------------------------------

/// Two whole trajectories to one number (the `trajectory_distance` methods).
///
/// No grouping and no null handling: `fastmob/trajectory/_distance.py` sorts each
/// trajectory and drops its nulls before calling.
pub fn run_two_sequence_arrow<F>(
    py: Python<'_>,
    latitudes_a: ArrowPyArray,
    longitudes_a: ArrowPyArray,
    latitudes_b: ArrowPyArray,
    longitudes_b: ArrowPyArray,
    operation: F,
) -> PyResult<f64>
where
    F: FnOnce(CoordinateView<'_>, CoordinateView<'_>) -> Result<f64, String> + Send,
{
    let latitudes_a = as_f64_array(latitudes_a, "latitudes_a")?;
    let longitudes_a = as_f64_array(longitudes_a, "longitudes_a")?;
    let latitudes_b = as_f64_array(latitudes_b, "latitudes_b")?;
    let longitudes_b = as_f64_array(longitudes_b, "longitudes_b")?;
    validate_coordinate_lengths(latitudes_a.len(), longitudes_a.len())?;
    validate_coordinate_lengths(latitudes_b.len(), longitudes_b.len())?;
    let a = CoordinateView {
        latitudes: arrow_values(&latitudes_a),
        longitudes: arrow_values(&longitudes_a),
    };
    let b = CoordinateView {
        latitudes: arrow_values(&latitudes_b),
        longitudes: arrow_values(&longitudes_b),
    };
    py.detach(|| operation(a, b)).map_err(PyValueError::new_err)
}
