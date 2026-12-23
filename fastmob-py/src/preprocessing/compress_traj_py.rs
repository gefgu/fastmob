//! Compression: merge consecutive points within `spatial_radius_km` into one median point.

use fastmob_core::preprocessing::compress_traj::{
    compress_trajectory_representatives_impl, compress_trajectory_representatives_indexed_impl,
    compress_user_slice,
};
use fastmob_core::utils::validate_indexed_ends;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::run_presorted_coordinate_arrow;
use crate::utils::ranges_from_cumulative_ends;
use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_f64_array, as_nullable_f64_array,
    f64_results_into_arrow, u64_from_usize, u64_results_into_arrow,
};

/// `(representative_row_indices, median_latitudes, median_longitudes)`, one per group.
type CompressRepresentatives = (ArrowPyArray, ArrowPyArray, ArrowPyArray);

fn representatives_into_arrow(
    (indices, lats, lngs): (Vec<usize>, Vec<f64>, Vec<f64>),
) -> CompressRepresentatives {
    (
        u64_results_into_arrow(u64_from_usize(indices)),
        f64_results_into_arrow(lats),
        f64_results_into_arrow(lngs),
    )
}

/// The `(start, end)` rows of every compressed group, from plain lists.
///
/// # Warning
///
/// `ranges` and column lengths are not validated: a reversed or out-of-bounds range panics, and
/// overlapping ranges are accepted. The `fastmob` package does not call this function:
/// validate the ranges before it does.
#[pyfunction]
pub fn compress_trajectory_batch(
    latitudes: Vec<f64>,
    longitudes: Vec<f64>,
    ranges: Vec<(usize, usize)>,
    spatial_radius_km: f64,
) -> PyResult<Vec<(usize, usize)>> {
    Ok(ranges
        .iter()
        .flat_map(|&(start, end)| {
            compress_user_slice(
                &latitudes[start..end],
                &longitudes[start..end],
                spatial_radius_km,
                start,
            )
        })
        .collect())
}

/// Compress rows that are grouped by user; `ranges` are each user's `(start, end)`.
///
/// # Warning
///
/// `ranges` and column lengths are not validated: a reversed or out-of-bounds range panics, and
/// overlapping ranges are accepted. The `fastmob` package does not call this function:
/// validate the ranges before it does.
#[pyfunction]
pub fn compress_trajectory_representatives_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ranges: Vec<(usize, usize)>,
    spatial_radius_km: f64,
) -> PyResult<CompressRepresentatives> {
    let latitudes = as_f64_array(latitudes, "latitudes")?;
    let longitudes = as_f64_array(longitudes, "longitudes")?;
    let representatives = py.detach(|| {
        compress_trajectory_representatives_impl(
            arrow_values(&latitudes),
            arrow_values(&longitudes),
            &ranges,
            spatial_radius_km,
        )
    });
    Ok(representatives_into_arrow(representatives))
}

/// [`compress_trajectory_representatives_presorted`] for rows reached through
/// `sorted_indices`.
///
/// Without `sorted_indices`, rows are grouped by user with no null and no non-finite value (and,
/// for the timed kernels, in time order unless stored order is wanted): they are read in place.
#[pyfunction]
pub fn compress_trajectory_representatives_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    sorted_indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    spatial_radius_km: f64,
) -> PyResult<CompressRepresentatives> {
    let Some(sorted_indices) = sorted_indices else {
        let representatives =
            run_presorted_coordinate_arrow(py, latitudes, longitudes, ends, |view, ends| {
                compress_trajectory_representatives_impl(
                    view.latitudes,
                    view.longitudes,
                    &ranges_from_cumulative_ends(ends),
                    spatial_radius_km,
                )
            })?;
        return Ok(representatives_into_arrow(representatives));
    };
    let sorted_indices = sorted_indices.as_usize_slice()?;
    let ends = ends.as_usize_slice()?;

    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    validate_indexed_ends(latitudes.len(), sorted_indices, ends).map_err(PyValueError::new_err)?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let representatives = py.detach(|| {
        compress_trajectory_representatives_indexed_impl(
            arrow_values(&latitudes),
            arrow_values(&longitudes),
            sorted_indices,
            ends,
            valid_rows.as_deref(),
            spatial_radius_km,
        )
    });
    Ok(representatives_into_arrow(representatives))
}
