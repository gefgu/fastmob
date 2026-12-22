use fastmob_core::models::epr::simulate_epr_agents_from_cached_od_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_i64_values, arrow_values, as_complete_f64_array, as_f64_array, as_i64_array,
    f64_results_into_arrow, i64_results_into_arrow,
};

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (
    latitudes, longitudes, relevances,
    rho, gamma, beta, tau, xmin,
    start_ts, end_ts,
    deterrence_type, deterrence_arg, origin_exp, destination_exp,
    n_agents, random_state=None, starting_locs=None
))]
pub fn model_epr_simulate_agents_arrow<'py>(
    py: Python<'py>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    relevances: ArrowPyArray,
    rho: f64,
    gamma: f64,
    beta: f64,
    tau: f64,
    xmin: f64,
    start_ts: i64,
    end_ts: i64,
    deterrence_type: &str,
    deterrence_arg: f64,
    origin_exp: f64,
    destination_exp: f64,
    n_agents: usize,
    random_state: Option<u64>,
    starting_locs: Option<ArrowPyArray>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let lats = as_f64_array(latitudes, "latitudes")?;
    let lons = as_f64_array(longitudes, "longitudes")?;
    let rels = as_complete_f64_array(relevances, "relevances")?;
    let starts = starting_locs
        .map(|values| as_i64_array(values, "starting_locs"))
        .transpose()?;
    let (out_agents, out_lats, out_lons, out_ts) = simulate_epr_agents_from_cached_od_impl(
        arrow_values(&lats),
        arrow_values(&lons),
        arrow_values(&rels),
        deterrence_type,
        deterrence_arg,
        origin_exp,
        destination_exp,
        rho,
        gamma,
        beta,
        tau,
        xmin,
        start_ts,
        end_ts,
        n_agents,
        random_state,
        starts.as_ref().map(arrow_i64_values),
    )
    .map_err(PyValueError::new_err)?;
    Ok((
        Py::new(py, i64_results_into_arrow(out_agents))?.into_any(),
        Py::new(py, f64_results_into_arrow(out_lats))?.into_any(),
        Py::new(py, f64_results_into_arrow(out_lons))?.into_any(),
        Py::new(py, i64_results_into_arrow(out_ts))?.into_any(),
    ))
}
