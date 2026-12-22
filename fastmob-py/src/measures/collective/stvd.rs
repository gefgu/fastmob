use fastmob_core::measures::collective::stvd::mean_area_volume_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_valid_rows, arrow_values, as_nullable_timestamp_us_array, as_nullable_u32_array,
    f64_results_into_arrow, u32_results_into_arrow,
};

/// Spatio-temporal volume of factorized staypoints.
///
/// Returns `(area_codes, ten_minute_bins, mean_volumes)`; rows with a null are skipped.
#[pyfunction]
pub fn mean_area_volume_arrow(
    py: Python<'_>,
    area_codes: ArrowPyArray,
    user_codes: ArrowPyArray,
    starts_us: ArrowPyArray,
    ends_us: ArrowPyArray,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let area_codes = as_nullable_u32_array(area_codes, "area_codes")?;
    let user_codes = as_nullable_u32_array(user_codes, "user_codes")?;
    let starts_us = as_nullable_timestamp_us_array(starts_us, "starts_us")?;
    let ends_us = as_nullable_timestamp_us_array(ends_us, "ends_us")?;

    let rows = py
        .detach(|| {
            let valid_rows = arrow_valid_rows(&[&area_codes, &user_codes, &starts_us, &ends_us]);
            mean_area_volume_impl(
                arrow_values(&area_codes),
                arrow_values(&user_codes),
                arrow_values(&starts_us),
                arrow_values(&ends_us),
                valid_rows.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;

    let mut areas = Vec::with_capacity(rows.len());
    let mut minutes = Vec::with_capacity(rows.len());
    let mut means = Vec::with_capacity(rows.len());
    for (area, minute, mean) in rows {
        areas.push(area);
        minutes.push(minute as u32);
        means.push(mean);
    }
    Ok((
        u32_results_into_arrow(areas),
        u32_results_into_arrow(minutes),
        f64_results_into_arrow(means),
    ))
}
