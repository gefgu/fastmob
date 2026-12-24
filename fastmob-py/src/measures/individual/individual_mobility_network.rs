use fastmob_core::measures::individual::individual_mobility_network::{
    individual_mobility_network_indexed_impl, individual_mobility_network_presorted_impl,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array,
    f64_results_into_arrow, u64_from_usize, u64_results_into_arrow,
};

/// `(lat_origins, lng_origins, lat_dests, lng_dests, n_trips, user_indices)`, one row per
/// user and origin-destination edge.
type MobilityNetwork<'py> = (
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    Bound<'py, PyArray1<u64>>,
);

/// What the core kernels return, in the order of [`MobilityNetwork`].
type NetworkColumns = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>);

fn network_into_py(
    py: Python<'_>,
    (lat_origins, lng_origins, lat_dests, lng_dests, n_trips, user_indices): NetworkColumns,
) -> MobilityNetwork<'_> {
    (
        f64_results_into_arrow(lat_origins),
        f64_results_into_arrow(lng_origins),
        f64_results_into_arrow(lat_dests),
        f64_results_into_arrow(lng_dests),
        u64_results_into_arrow(n_trips),
        u64_from_usize(user_indices).into_pyarray(py),
    )
}

/// Each user's trips between locations, counted per edge, rows reached through `indices`.
#[pyfunction]
pub fn individual_mobility_network_indexed<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    self_loops: bool,
) -> PyResult<MobilityNetwork<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let network = individual_mobility_network_indexed_impl(
        arrow_values(&latitudes),
        arrow_values(&longitudes),
        indices.as_usize_slice()?,
        ends.as_usize_slice()?,
        self_loops,
        valid_rows.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(network_into_py(py, network))
}

/// [`individual_mobility_network_indexed`] when each user's rows are contiguous.
#[pyfunction]
pub fn individual_mobility_network_presorted<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    self_loops: bool,
) -> PyResult<MobilityNetwork<'py>> {
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    let network = individual_mobility_network_presorted_impl(
        arrow_values(&latitudes),
        arrow_values(&longitudes),
        ends.as_usize_slice()?,
        self_loops,
        valid_rows.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(network_into_py(py, network))
}
