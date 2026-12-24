use fastmob_core::models::ditras::simulate_ditras_agents_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use super::{AgentPoints, agent_points_into_arrow};
use crate::utils::{
    arrow_values, as_complete_f64_array, as_f64_array, as_i32_array, as_i64_array,
    non_negative_usize_values,
};

/// DITRAS: agents that follow their Markov diaries, choosing places by gravity.
///
/// Returns `(agent_ids, latitudes, longitudes, timestamps)`.
#[pyfunction]
#[pyo3(signature = (
    latitudes, longitudes, relevances,
    diary_timestamps, diary_abs_locs, diary_starts, diary_ends,
    deterrence_type, deterrence_arg, origin_exp, destination_exp,
    rho, gamma, start_ts, end_ts,
    n_agents, master_seed=None, starting_locs=None
))]
pub fn model_ditras_simulate_agents_arrow(
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    relevances: ArrowPyArray,
    diary_timestamps: ArrowPyArray,
    diary_abs_locs: ArrowPyArray,
    diary_starts: ArrowPyArray,
    diary_ends: ArrowPyArray,
    deterrence_type: &str,
    deterrence_arg: f64,
    origin_exp: f64,
    destination_exp: f64,
    rho: f64,
    gamma: f64,
    start_ts: i64,
    end_ts: i64,
    n_agents: usize,
    master_seed: Option<u64>,
    starting_locs: Option<ArrowPyArray>,
) -> PyResult<AgentPoints> {
    let lats = as_f64_array(latitudes, "latitudes")?;
    let lngs = as_f64_array(longitudes, "longitudes")?;
    let rels = as_complete_f64_array(relevances, "relevances")?;
    let timestamps = as_i64_array(diary_timestamps, "diary_timestamps")?;
    let locations = as_i32_array(diary_abs_locs, "diary_abs_locs")?;
    let starts = as_i64_array(diary_starts, "diary_starts")?;
    let ends = as_i64_array(diary_ends, "diary_ends")?;
    let starts = non_negative_usize_values(arrow_values(&starts), "starts")?;
    let ends = non_negative_usize_values(arrow_values(&ends), "ends")?;
    let start_locations = starting_locs
        .map(|values| as_i64_array(values, "starting_locs"))
        .transpose()?;
    let start_locations = start_locations
        .as_ref()
        .map(|array| non_negative_usize_values(arrow_values(array), "starting_locs"))
        .transpose()?;
    let (agents, out_lats, out_lngs, out_ts) = simulate_ditras_agents_impl(
        arrow_values(&lats),
        arrow_values(&lngs),
        arrow_values(&rels),
        arrow_values(&timestamps),
        arrow_values(&locations),
        &starts,
        &ends,
        deterrence_type,
        deterrence_arg,
        origin_exp,
        destination_exp,
        rho,
        gamma,
        start_ts,
        end_ts,
        n_agents,
        master_seed,
        start_locations.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(agent_points_into_arrow(agents, out_lats, out_lngs, out_ts))
}
