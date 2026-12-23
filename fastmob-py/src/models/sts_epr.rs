use fastmob_core::models::sts_epr::simulate_sts_epr_impl;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use super::{AgentPoints, agent_points_into_arrow};
use crate::utils::{
    arrow_values, as_complete_f64_array, as_f64_array, as_i32_array, as_i64_array,
    non_negative_usize_values,
};

// The kernel advances time one window at a time, so it never ends on a window of zero or less.
fn require_window(indipendency_window_s: i64) -> PyResult<()> {
    if indipendency_window_s <= 0 {
        return Err(PyValueError::new_err(
            "indipendency_window must be at least one second",
        ));
    }
    Ok(())
}

/// STS-EPR: [GeoSim](super::geosim) with agents that follow their Markov diaries.
///
/// Returns `(agent_ids, latitudes, longitudes, timestamps)`.
#[pyfunction]
#[pyo3(signature = (
    latitudes, longitudes, relevances, distances,
    neighbor_starts, neighbors,
    diary_timestamps, diary_abs_locs, diary_starts, diary_ends,
    rho, gamma, alpha,
    start_ts, end_ts, indipendency_window_s, dt_update_mob_sim_s,
    n_agents, master_seed=None, starting_locs=None,
    starting_locs_mode_relevance=false
))]
pub fn model_sts_epr_simulate_agents<'py>(
    py: Python<'py>,
    latitudes: PyReadonlyArray1<'py, f64>,
    longitudes: PyReadonlyArray1<'py, f64>,
    relevances: PyReadonlyArray1<'py, f64>,
    distances: PyReadonlyArray1<'py, f64>,
    neighbor_starts: PyReadonlyArray1<'py, i64>,
    neighbors: PyReadonlyArray1<'py, i64>,
    diary_timestamps: PyReadonlyArray1<'py, i64>,
    diary_abs_locs: PyReadonlyArray1<'py, i32>,
    diary_starts: PyReadonlyArray1<'py, i64>,
    diary_ends: PyReadonlyArray1<'py, i64>,
    rho: f64,
    gamma: f64,
    alpha: f64,
    start_ts: i64,
    end_ts: i64,
    indipendency_window_s: i64,
    dt_update_mob_sim_s: i64,
    n_agents: usize,
    master_seed: Option<u64>,
    starting_locs: Option<PyReadonlyArray1<'py, i64>>,
    starting_locs_mode_relevance: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    require_window(indipendency_window_s)?;
    let lats = latitudes.as_slice()?;
    let lngs = longitudes.as_slice()?;
    let rels = relevances.as_slice()?;
    let dists = distances.as_slice()?;
    let neighbor_starts =
        non_negative_usize_values(neighbor_starts.as_slice()?, "neighbor_starts")?;
    let neighbors = non_negative_usize_values(neighbors.as_slice()?, "neighbors")?;
    let diary_timestamps = diary_timestamps.as_slice()?;
    let diary_locations = diary_abs_locs.as_slice()?;
    let diary_starts = non_negative_usize_values(diary_starts.as_slice()?, "diary_starts")?;
    let diary_ends = non_negative_usize_values(diary_ends.as_slice()?, "diary_ends")?;
    let starting_locs = match &starting_locs {
        Some(values) => Some(non_negative_usize_values(
            values.as_slice()?,
            "starting_locs",
        )?),
        None => None,
    };

    let (out_agents, out_lats, out_lngs, out_ts) = simulate_sts_epr_impl(
        lats,
        lngs,
        rels,
        dists,
        &neighbor_starts,
        &neighbors,
        diary_timestamps,
        diary_locations,
        &diary_starts,
        &diary_ends,
        rho,
        gamma,
        alpha,
        start_ts,
        end_ts,
        indipendency_window_s,
        dt_update_mob_sim_s,
        n_agents,
        master_seed,
        starting_locs.as_deref(),
        starting_locs_mode_relevance,
    )
    .map_err(PyValueError::new_err)?;

    Ok((
        out_agents.into_pyarray(py),
        out_lats.into_pyarray(py),
        out_lngs.into_pyarray(py),
        out_ts.into_pyarray(py),
    ))
}

/// [`model_sts_epr_simulate_agents`] for Arrow columns.
#[pyfunction]
#[pyo3(signature = (
    latitudes, longitudes, relevances, distances,
    neighbor_starts, neighbors,
    diary_timestamps, diary_abs_locs, diary_starts, diary_ends,
    rho, gamma, alpha,
    start_ts, end_ts, indipendency_window_s, dt_update_mob_sim_s,
    n_agents, master_seed=None, starting_locs=None,
    starting_locs_mode_relevance=false
))]
pub fn model_sts_epr_simulate_agents_arrow(
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    relevances: ArrowPyArray,
    distances: ArrowPyArray,
    neighbor_starts: ArrowPyArray,
    neighbors: ArrowPyArray,
    diary_timestamps: ArrowPyArray,
    diary_abs_locs: ArrowPyArray,
    diary_starts: ArrowPyArray,
    diary_ends: ArrowPyArray,
    rho: f64,
    gamma: f64,
    alpha: f64,
    start_ts: i64,
    end_ts: i64,
    indipendency_window_s: i64,
    dt_update_mob_sim_s: i64,
    n_agents: usize,
    master_seed: Option<u64>,
    starting_locs: Option<ArrowPyArray>,
    starting_locs_mode_relevance: bool,
) -> PyResult<AgentPoints> {
    require_window(indipendency_window_s)?;
    let lats = as_f64_array(latitudes, "latitudes")?;
    let lngs = as_f64_array(longitudes, "longitudes")?;
    let relevances = as_complete_f64_array(relevances, "relevances")?;
    let distances = as_f64_array(distances, "distances")?;
    let neighbor_starts = as_i64_array(neighbor_starts, "neighbor_starts")?;
    let neighbors = as_i64_array(neighbors, "neighbors")?;
    let diary_timestamps = as_i64_array(diary_timestamps, "diary_timestamps")?;
    let diary_locations = as_i32_array(diary_abs_locs, "diary_abs_locs")?;
    let diary_starts = as_i64_array(diary_starts, "diary_starts")?;
    let diary_ends = as_i64_array(diary_ends, "diary_ends")?;
    let starts = non_negative_usize_values(arrow_values(&neighbor_starts), "starts")?;
    let neighbors = non_negative_usize_values(arrow_values(&neighbors), "neighbors")?;
    let diary_starts = non_negative_usize_values(arrow_values(&diary_starts), "diary_starts")?;
    let diary_ends = non_negative_usize_values(arrow_values(&diary_ends), "diary_ends")?;
    let starting_locs = starting_locs
        .map(|values| as_i64_array(values, "starting_locs"))
        .transpose()?;
    let starting_locs = starting_locs
        .as_ref()
        .map(|array| non_negative_usize_values(arrow_values(array), "starting_locs"))
        .transpose()?;
    let (agents, out_lats, out_lngs, timestamps) = simulate_sts_epr_impl(
        arrow_values(&lats),
        arrow_values(&lngs),
        arrow_values(&relevances),
        arrow_values(&distances),
        &starts,
        &neighbors,
        arrow_values(&diary_timestamps),
        arrow_values(&diary_locations),
        &diary_starts,
        &diary_ends,
        rho,
        gamma,
        alpha,
        start_ts,
        end_ts,
        indipendency_window_s,
        dt_update_mob_sim_s,
        n_agents,
        master_seed,
        starting_locs.as_deref(),
        starting_locs_mode_relevance,
    )
    .map_err(PyValueError::new_err)?;
    Ok(agent_points_into_arrow(
        agents, out_lats, out_lngs, timestamps,
    ))
}
