use arrow_array::{Array, Float64Array};
use fastmob_core::measures::individual::location_frequency::{
    frequency_rank_indexed_impl, frequency_rank_indexed_with_row_validity_impl,
    frequency_rank_presorted_impl, frequency_rank_presorted_with_row_validity_impl,
    location_frequency_indexed_values_impl,
    location_frequency_indexed_values_with_row_validity_impl,
    location_frequency_presorted_values_impl,
    location_frequency_presorted_values_with_row_validity_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_values, as_nullable_f64_array, f64_results_into_arrow,
    u64_from_usize, u64_results_into_arrow,
};

/// `(lats, lngs, values, user_indices, user_starts, user_ends, rank_means)`: one row per user
/// and location, plus the mean value at each frequency rank.
type LocFreqValues<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    ArrowPyArray,
);

/// `(lats, lngs, ranks, user_indices)`, one row per user and location.
type FrequencyRank<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
);

/// Whether neither coordinate is null on a row. The `_with_row_validity_` kernels take this
/// instead of a materialised mask.
fn row_validity<'a>(
    latitudes: &'a Float64Array,
    longitudes: &'a Float64Array,
) -> impl Fn(usize) -> bool + Copy + Send + Sync + 'a {
    let lat_nulls = latitudes.nulls();
    let lng_nulls = longitudes.nulls();
    move |row| {
        lat_nulls.is_none_or(|nulls| nulls.is_valid(row))
            && lng_nulls.is_none_or(|nulls| nulls.is_valid(row))
    }
}

/// Shared body of the location-frequency bindings. `indices = None` means presorted rows.
fn location_frequency_values_from_arrow<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    normalize: bool,
) -> PyResult<LocFreqValues<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let ends = ends.as_usize_slice()?;
    let no_nulls = latitudes.nulls().is_none() && longitudes.nulls().is_none();
    let is_valid_row = row_validity(&latitudes, &longitudes);

    let (out_lats, out_lngs, out_values, out_user_indices, out_starts, out_ends, rank_means) =
        match indices {
            Some(indices) => {
                let indices = indices.as_usize_slice()?;
                if no_nulls {
                    location_frequency_indexed_values_impl(
                        lats, lngs, indices, ends, normalize, None,
                    )
                } else {
                    location_frequency_indexed_values_with_row_validity_impl(
                        lats,
                        lngs,
                        indices,
                        ends,
                        normalize,
                        is_valid_row,
                    )
                }
            }
            None if no_nulls => {
                location_frequency_presorted_values_impl(lats, lngs, ends, normalize, None)
            }
            None => location_frequency_presorted_values_with_row_validity_impl(
                lats,
                lngs,
                ends,
                normalize,
                is_valid_row,
            ),
        }
        .map_err(PyValueError::new_err)?;

    Ok((
        f64_results_into_arrow(out_lats),
        f64_results_into_arrow(out_lngs),
        f64_results_into_arrow(out_values),
        u64_from_usize(out_user_indices).into_pyarray(py),
        u64_from_usize(out_starts).into_pyarray(py),
        u64_from_usize(out_ends).into_pyarray(py),
        f64_results_into_arrow(rank_means),
    ))
}

/// Shared body of the frequency-rank bindings. `indices = None` means presorted rows.
fn frequency_rank_from_arrow<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
) -> PyResult<FrequencyRank<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let ends = ends.as_usize_slice()?;
    let no_nulls = latitudes.nulls().is_none() && longitudes.nulls().is_none();
    let is_valid_row = row_validity(&latitudes, &longitudes);

    let (out_lats, out_lngs, out_ranks, out_user_indices) = match indices {
        Some(indices) => {
            let indices = indices.as_usize_slice()?;
            if no_nulls {
                frequency_rank_indexed_impl(lats, lngs, indices, ends, None)
            } else {
                frequency_rank_indexed_with_row_validity_impl(
                    lats,
                    lngs,
                    indices,
                    ends,
                    is_valid_row,
                )
            }
        }
        None if no_nulls => frequency_rank_presorted_impl(lats, lngs, ends, None),
        None => frequency_rank_presorted_with_row_validity_impl(lats, lngs, ends, is_valid_row),
    }
    .map_err(PyValueError::new_err)?;

    Ok((
        f64_results_into_arrow(out_lats),
        f64_results_into_arrow(out_lngs),
        u64_results_into_arrow(out_ranks),
        u64_from_usize(out_user_indices).into_pyarray(py),
    ))
}

/// How often each user visits each location, rows reached through `indices`.
#[pyfunction]
pub fn location_frequency_values_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    normalize: bool,
) -> PyResult<LocFreqValues<'py>> {
    location_frequency_values_from_arrow(py, latitudes, longitudes, Some(indices), ends, normalize)
}

/// [`location_frequency_values_indexed`] when each user's rows are contiguous.
#[pyfunction]
pub fn location_frequency_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    normalize: bool,
) -> PyResult<LocFreqValues<'py>> {
    location_frequency_values_from_arrow(py, latitudes, longitudes, None, ends, normalize)
}

/// Rank each user's locations by visit count, rows reached through `indices`.
#[pyfunction]
pub fn frequency_rank_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<FrequencyRank<'py>> {
    frequency_rank_from_arrow(py, latitudes, longitudes, Some(indices), ends)
}

/// [`frequency_rank_indexed`] when each user's rows are contiguous.
#[pyfunction]
pub fn frequency_rank_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<FrequencyRank<'py>> {
    frequency_rank_from_arrow(py, latitudes, longitudes, None, ends)
}
