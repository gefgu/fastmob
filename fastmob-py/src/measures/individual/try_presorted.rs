//! Bindings for the kernels that check, while computing, that rows can be read in place. Each
//! returns `None` when they cannot, and the caller takes the `indexed` kernel.

use arrow_array::Array;
use arrow_schema::{DataType, TimeUnit};
use fastmob_core::measures::individual::try_presorted::{
    jump_lengths_try_presorted_impl, maximum_distance_try_presorted_impl,
    mean_square_displacement_try_presorted_impl, radius_of_gyration_try_presorted_impl,
    total_distance_try_presorted_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use super::time_ordering::timestamp_values;
use crate::adapters::trajectory::validate_coordinate_lengths;
use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array, extract_arrow_array,
    f64_results_into_arrow, u64_from_usize,
};

/// Calls `kernel` on the coordinate buffers and ends, or returns `None` if a coordinate is null.
fn on_coordinates<T: Send>(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    kernel: impl FnOnce(&[f64], &[f64], &[usize]) -> Result<Option<T>, String> + Send,
) -> PyResult<Option<T>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let ends = ends.as_usize_slice()?;
    if latitudes.null_count() != 0 || longitudes.null_count() != 0 {
        return Ok(None);
    }
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    py.detach(|| kernel(lats, lngs, ends))
        .map_err(PyValueError::new_err)
}

/// `(starts, ends, lengths_km)`, as `jump_lengths_presorted`, or `None` if the rows do not
/// qualify.
type PyJumpLengths<'py> = Option<(
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
)>;

#[pyfunction]
pub fn jump_lengths_try_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps: &Bound<'py, PyAny>,
    ends: ArrowPyArray,
) -> PyResult<PyJumpLengths<'py>> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let jumps = on_coordinates(py, latitudes, longitudes, ends, |lats, lngs, ends| {
        jump_lengths_try_presorted_impl(lats, lngs, timestamps.values(), ends)
    })?;
    Ok(jumps.map(|(starts, ends, values)| {
        (
            u64_from_usize(starts).into_pyarray(py),
            u64_from_usize(ends).into_pyarray(py),
            f64_results_into_arrow(values),
        )
    }))
}

/// Distance travelled per user (km), or `None` if the rows do not qualify.
#[pyfunction]
pub fn total_distance_try_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps: &Bound<'_, PyAny>,
    ends: ArrowPyArray,
) -> PyResult<Option<ArrowPyArray>> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let totals = on_coordinates(py, latitudes, longitudes, ends, |lats, lngs, ends| {
        total_distance_try_presorted_impl(lats, lngs, timestamps.values(), ends)
    })?;
    Ok(totals.map(f64_results_into_arrow))
}

/// Longest jump per user (km), or `None` if the rows do not qualify.
#[pyfunction]
pub fn maximum_distance_try_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps: &Bound<'_, PyAny>,
    ends: ArrowPyArray,
) -> PyResult<Option<ArrowPyArray>> {
    let timestamps =
        timestamp_values(extract_arrow_array(timestamps, "timestamps")?, "timestamps")?;
    let longest = on_coordinates(py, latitudes, longitudes, ends, |lats, lngs, ends| {
        maximum_distance_try_presorted_impl(lats, lngs, timestamps.values(), ends)
    })?;
    Ok(longest.map(f64_results_into_arrow))
}

/// `(radius_km, is_valid)` per user, or `None` if a coordinate is not finite.
#[pyfunction]
pub fn radius_of_gyration_try_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<Option<(ArrowPyArray, Bound<'py, PyArray1<bool>>)>> {
    let radii = on_coordinates(
        py,
        latitudes,
        longitudes,
        ends,
        radius_of_gyration_try_presorted_impl,
    )?;
    Ok(radii.map(|(values, validity)| (f64_results_into_arrow(values), validity.into_pyarray(py))))
}

/// Mean square displacement (km²) `delta_s` seconds after each user's first record, or `None` if
/// time goes backwards within a user. Rows with a null or non-finite coordinate are skipped.
#[pyfunction]
pub fn mean_square_displacement_try_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps: &Bound<'_, PyAny>,
    ends: ArrowPyArray,
    delta_s: f64,
) -> PyResult<Option<f64>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_coordinate_lengths(latitudes.len(), longitudes.len())?;
    let ends = ends.as_usize_slice()?;
    let timestamps = extract_arrow_array(timestamps, "timestamps")?;
    let ticks_per_second = match timestamps.field().data_type() {
        DataType::Timestamp(TimeUnit::Second, _) => 1,
        DataType::Timestamp(TimeUnit::Millisecond, _) => 1_000,
        DataType::Timestamp(TimeUnit::Microsecond, _) => 1_000_000,
        DataType::Timestamp(TimeUnit::Nanosecond, _) => 1_000_000_000,
        _ => {
            return Err(PyValueError::new_err(
                "expected timestamp Arrow array for timestamps",
            ));
        }
    };
    let timestamps = timestamp_values(timestamps, "timestamps")?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    py.detach(|| {
        mean_square_displacement_try_presorted_impl(
            lats,
            lngs,
            timestamps.values(),
            ticks_per_second,
            ends,
            delta_s,
            valid_rows.as_deref(),
        )
    })
    .map_err(PyValueError::new_err)
}
