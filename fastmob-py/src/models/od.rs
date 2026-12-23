use fastmob_core::models::od::gravity_matrix_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_values, as_complete_f64_array, as_f64_array, f64_results_into_arrow,
    u64_results_into_arrow,
};

// The kernel panics on an empty catalogue.
fn require_locations(n: usize) -> PyResult<()> {
    if n == 0 {
        return Err(PyValueError::new_err(
            "the gravity model needs at least one location",
        ));
    }
    Ok(())
}

/// Gravity-model matrix for every pair of locations, as sparse `(origins, destinations, values)`
/// with only positive values.
#[pyfunction]
pub fn model_gravity_flows_arrow<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    relevances: ArrowPyArray,
    tot_outflows: ArrowPyArray,
    deterrence_type: &str,
    deterrence_arg: f64,
    origin_exp: f64,
    destination_exp: f64,
    gravity_type: &str,
    out_format: &str,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let latitudes = as_f64_array(latitudes, "latitudes")?;
    let longitudes = as_f64_array(longitudes, "longitudes")?;
    let relevances = as_complete_f64_array(relevances, "relevances")?;
    let tot_outflows = as_complete_f64_array(tot_outflows, "tot_outflows")?;
    let n = latitudes.len();
    require_locations(n)?;
    let matrix = py
        .detach(|| {
            gravity_matrix_impl(
                arrow_values(&latitudes),
                arrow_values(&longitudes),
                arrow_values(&relevances),
                arrow_values(&tot_outflows),
                deterrence_type,
                deterrence_arg,
                origin_exp,
                destination_exp,
                gravity_type,
                out_format,
            )
        })
        .map_err(PyValueError::new_err)?;
    let mut origins = Vec::new();
    let mut destinations = Vec::new();
    let mut values = Vec::new();
    for (index, value) in matrix.into_iter().enumerate() {
        if value > 0.0 {
            origins.push((index / n) as u64);
            destinations.push((index % n) as u64);
            values.push(value);
        }
    }
    Ok((
        u64_results_into_arrow(origins),
        u64_results_into_arrow(destinations),
        f64_results_into_arrow(values),
    ))
}
