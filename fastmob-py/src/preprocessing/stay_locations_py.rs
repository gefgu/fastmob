use fastmob_core::preprocessing::stay_locations::{
    detect_stay_locations_batch_impl, detect_stay_locations_batch_indexed_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{
    TimedRows, run_ranges_timed_coordinate_arrow, run_timed_coordinate_rows_arrow_ms,
};
use crate::utils::{f64_results_into_arrow, seconds_into_ms_arrow, u64_from_usize};

/// `(latitudes, longitudes, entry_times, leaving_times, user_range_idx)`, one row per stay.
type StayLocationsBatchResult<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
);

/// Stay locations of rows grouped by user; `ranges` are each user's `(start, end)`.
///
/// Entry and leaving times are in seconds, like the input.
///
/// # Warning
///
/// `ranges` and column lengths are not validated: a reversed or out-of-bounds range panics, and
/// overlapping ranges are accepted. The `fastmob` package does not call this function:
/// validate the ranges before it does.
#[pyfunction]
pub fn detect_stay_locations_batch_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_s: ArrowPyArray,
    ranges: Vec<(usize, usize)>,
    stop_radius_km: f64,
    minutes_for_a_stop: f64,
    no_data_for_minutes: f64,
    min_speed_kmh: f64,
    include_last: bool,
) -> PyResult<StayLocationsBatchResult<'py>> {
    let (out_lats, out_lngs, entry_times, leaving_times, user_range_idx) =
        run_ranges_timed_coordinate_arrow(py, latitudes, longitudes, timestamps_s, |view| {
            detect_stay_locations_batch_impl(
                view.latitudes,
                view.longitudes,
                view.times,
                &ranges,
                stop_radius_km,
                minutes_for_a_stop,
                no_data_for_minutes,
                min_speed_kmh,
                include_last,
            )
        })?;
    Ok((
        f64_results_into_arrow(out_lats),
        f64_results_into_arrow(out_lngs),
        f64_results_into_arrow(entry_times),
        f64_results_into_arrow(leaving_times),
        u64_from_usize(user_range_idx).into_pyarray(py),
    ))
}

/// [`detect_stay_locations_batch_presorted`] for rows reached through `sorted_indices`, with
/// input, entry and leaving times in milliseconds.
///
/// Without `sorted_indices`, rows are grouped by user with no null and no non-finite value (and,
/// for the timed kernels, in time order unless stored order is wanted): they are read in place.
#[pyfunction]
pub fn detect_stay_locations_batch_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    sorted_indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    stop_radius_km: f64,
    minutes_for_a_stop: f64,
    no_data_for_minutes: f64,
    min_speed_kmh: f64,
    include_last: bool,
) -> PyResult<StayLocationsBatchResult<'py>> {
    let (out_lats, out_lngs, entry_times, leaving_times, user_range_idx) =
        run_timed_coordinate_rows_arrow_ms(
            py,
            latitudes,
            longitudes,
            timestamps_ms,
            sorted_indices,
            ends,
            |rows| match rows {
                TimedRows::Indexed(view) => detect_stay_locations_batch_indexed_impl(
                    view.coordinates.latitudes,
                    view.coordinates.longitudes,
                    view.coordinates.times,
                    view.indices,
                    view.ends,
                    view.valid_rows,
                    stop_radius_km,
                    minutes_for_a_stop,
                    no_data_for_minutes,
                    min_speed_kmh,
                    include_last,
                ),
                TimedRows::InPlace(view, ranges) => detect_stay_locations_batch_impl(
                    view.latitudes,
                    view.longitudes,
                    view.times,
                    ranges,
                    stop_radius_km,
                    minutes_for_a_stop,
                    no_data_for_minutes,
                    min_speed_kmh,
                    include_last,
                ),
            },
        )?;
    Ok((
        f64_results_into_arrow(out_lats),
        f64_results_into_arrow(out_lngs),
        seconds_into_ms_arrow(entry_times),
        seconds_into_ms_arrow(leaving_times),
        u64_from_usize(user_range_idx).into_pyarray(py),
    ))
}
