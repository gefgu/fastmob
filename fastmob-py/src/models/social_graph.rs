//! Social graphs for the agent models, as CSR `(neighbor_starts, neighbors)`.

use fastmob_core::models::social_graph::{edges_to_csr, random_geometric_graph};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{arrow_values, as_i64_array, i64_results_into_arrow, non_negative_usize_values};

/// The kernels' `usize` CSR as the `i64` Python receives.
fn signed_csr((starts, neighbors): (Vec<usize>, Vec<usize>)) -> (Vec<i64>, Vec<i64>) {
    (
        starts.into_iter().map(|v| v as i64).collect(),
        neighbors.into_iter().map(|v| v as i64).collect(),
    )
}

fn csr_into_arrow(csr: (Vec<usize>, Vec<usize>)) -> (ArrowPyArray, ArrowPyArray) {
    let (starts, neighbors) = signed_csr(csr);
    (
        i64_results_into_arrow(starts),
        i64_results_into_arrow(neighbors),
    )
}

/// CSR adjacency of an undirected edge list (self-loops dropped).
#[pyfunction]
pub fn model_social_graph_edges_to_csr(
    srcs: PyReadonlyArray1<i64>,
    dsts: PyReadonlyArray1<i64>,
    n_nodes: usize,
) -> PyResult<(Vec<i64>, Vec<i64>)> {
    let sources = non_negative_usize_values(srcs.as_slice()?, "sources")?;
    let destinations = non_negative_usize_values(dsts.as_slice()?, "destinations")?;
    Ok(signed_csr(edges_to_csr(&sources, &destinations, n_nodes)))
}

/// Random geometric graph: points in the unit square, linked when closer than `radius`.
#[pyfunction]
pub fn model_social_graph_random_geometric(
    n_nodes: usize,
    radius: f64,
    seed: u64,
) -> (Vec<i64>, Vec<i64>) {
    signed_csr(random_geometric_graph(n_nodes, radius, seed))
}

/// [`model_social_graph_edges_to_csr`] for Arrow columns.
#[pyfunction]
pub fn model_social_graph_edges_to_csr_arrow(
    srcs: ArrowPyArray,
    dsts: ArrowPyArray,
    n_nodes: usize,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let srcs = as_i64_array(srcs, "srcs")?;
    let dsts = as_i64_array(dsts, "dsts")?;
    let sources = non_negative_usize_values(arrow_values(&srcs), "sources")?;
    let destinations = non_negative_usize_values(arrow_values(&dsts), "destinations")?;
    Ok(csr_into_arrow(edges_to_csr(
        &sources,
        &destinations,
        n_nodes,
    )))
}

/// [`model_social_graph_random_geometric`] returning Arrow arrays.
#[pyfunction]
pub fn model_social_graph_random_geometric_arrow(
    n_nodes: usize,
    radius: f64,
    seed: u64,
) -> (ArrowPyArray, ArrowPyArray) {
    csr_into_arrow(random_geometric_graph(n_nodes, radius, seed))
}
