use fastmob_core::measures::individual::recency_rank::{
    recency_rank_indexed_values_impl, recency_rank_presorted_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array,
    f64_results_into_arrow, u64_from_usize, u64_results_into_arrow,
};

/// `(lats, lngs, ranks, user_indices)`, one row per user and distinct location.
type RecencyRankValues<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
);

fn recency_rank_into_py(
    py: Python<'_>,
    (lats, lngs, ranks, user_indices): (Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>),
) -> RecencyRankValues<'_> {
    (
        f64_results_into_arrow(lats),
        f64_results_into_arrow(lngs),
        u64_results_into_arrow(ranks),
        u64_from_usize(user_indices).into_pyarray(py),
    )
}

/// Rank each user's locations from most to least recently visited, rows reached through
/// `indices`.
#[pyfunction]
pub fn recency_rank_values_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<RecencyRankValues<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let ranked = recency_rank_indexed_values_impl(
        arrow_values(&latitudes),
        arrow_values(&longitudes),
        indices.as_usize_slice()?,
        ends.as_usize_slice()?,
        valid_rows.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(recency_rank_into_py(py, ranked))
}

/// [`recency_rank_values_indexed`] when each user's rows are contiguous.
#[pyfunction]
pub fn recency_rank_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<RecencyRankValues<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let ranked = recency_rank_presorted_impl(
        arrow_values(&latitudes),
        arrow_values(&longitudes),
        ends.as_usize_slice()?,
        valid_rows.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(recency_rank_into_py(py, ranked))
}
