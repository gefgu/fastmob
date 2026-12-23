use fastmob_core::measures::individual::spatial_counts::{
    number_of_locations_from_ends_impl, number_of_locations_indexed_impl,
    number_of_visits_from_ends_impl, number_of_visits_grouped_impl,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::{run_indexed_coordinate_arrow, run_presorted_coordinate_arrow};
use crate::utils::{ArrowIndexArrayExt, arrow_values, as_u32_array, u64_results_into_arrow};

/// Number of records of each user, from the group ends alone.
#[pyfunction]
pub fn number_of_visits_presorted<'py>(
    py: Python<'py>,
    n_values: usize,
    ends: ArrowPyArray,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    Ok(
        number_of_visits_from_ends_impl(n_values, ends.as_usize_slice()?)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py),
    )
}

/// [`number_of_visits_presorted`] for rows in any order: `codes` is the user of each row, below
/// `num_groups`. Rows where `valid_rows` is false are not counted.
#[pyfunction]
#[pyo3(signature = (codes, num_groups, valid_rows = None))]
pub fn number_of_visits_grouped<'py>(
    py: Python<'py>,
    codes: ArrowPyArray,
    num_groups: usize,
    valid_rows: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let valid_slice = valid_rows.as_ref().map(|v| v.as_slice()).transpose()?;
    let codes = as_u32_array(codes, "codes")?;
    Ok(
        number_of_visits_grouped_impl(arrow_values(&codes), num_groups, valid_slice)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py),
    )
}

/// Number of distinct `(lat, lng)` locations of each user. Each user's rows are contiguous.
#[pyfunction]
pub fn number_of_locations_presorted(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values =
        run_presorted_coordinate_arrow(py, latitudes, longitudes, ends, |coords, ends| {
            number_of_locations_from_ends_impl(coords.latitudes, coords.longitudes, ends)
        })?
        .map_err(PyValueError::new_err)?;
    Ok(u64_results_into_arrow(values))
}

/// [`number_of_locations_presorted`] for rows reached through `indices`.
#[pyfunction]
pub fn number_of_locations_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
) -> PyResult<ArrowPyArray> {
    let values = run_indexed_coordinate_arrow(py, latitudes, longitudes, indices, ends, |view| {
        number_of_locations_indexed_impl(
            view.coordinates.latitudes,
            view.coordinates.longitudes,
            view.indices,
            view.ends,
            view.valid_rows,
        )
    })?
    .map_err(PyValueError::new_err)?;
    Ok(u64_results_into_arrow(values))
}
