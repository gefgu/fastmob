use fastmob_core::network::road_graph::{
    RoadGraph, batch_nearest_coordinates, batch_road_distances, batch_road_routes,
    batch_route_edge_flows,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_values, as_complete_f64_array, as_f64_array, as_i64_array, bool_results_into_arrow,
    f64_results_into_arrow, i64_results_into_arrow, u64_from_usize, u64_results_into_arrow,
};

/// The node id reported for a point farther than `max_distance_m` from every node.
const NO_NODE: i64 = -1;

fn usize_values(values: &[i64], name: &str) -> PyResult<Vec<usize>> {
    values
        .iter()
        .map(|&value| {
            usize::try_from(value)
                .map_err(|_| PyValueError::new_err(format!("{name} must be non-negative")))
        })
        .collect()
}

fn validate_equal_lengths(left: usize, right: usize, names: &str) -> PyResult<()> {
    if left != right {
        return Err(PyValueError::new_err(format!(
            "{names} must have the same length"
        )));
    }
    Ok(())
}

/// Replace the nodes farther than `max_distance_m` by [`NO_NODE`].
fn drop_far_nodes(nodes: Vec<i64>, distances: &[f64], max_distance_m: f64) -> Vec<i64> {
    nodes
        .into_iter()
        .zip(distances)
        .map(|(node, &distance)| {
            if distance <= max_distance_m {
                node
            } else {
                NO_NODE
            }
        })
        .collect()
}

/// A road (or rail) network prepared once (contraction hierarchy) and reused
/// for Arrow-native snapping and routing queries.
#[pyclass]
pub struct RoadNetworkHandle {
    pub(super) graph: RoadGraph,
}

#[pymethods]
impl RoadNetworkHandle {
    #[new]
    fn new(
        edge_from: ArrowPyArray,
        edge_to: ArrowPyArray,
        edge_weight_ds: ArrowPyArray,
        edge_length_m: ArrowPyArray,
        node_lat: ArrowPyArray,
        node_lng: ArrowPyArray,
    ) -> PyResult<Self> {
        let edge_from = as_i64_array(edge_from, "edge_from")?;
        let edge_to = as_i64_array(edge_to, "edge_to")?;
        let edge_weight_ds = as_i64_array(edge_weight_ds, "edge_weight_ds")?;
        let edge_length_m = as_complete_f64_array(edge_length_m, "edge_length_m")?;
        let node_lat = as_complete_f64_array(node_lat, "node_lat")?;
        let node_lng = as_complete_f64_array(node_lng, "node_lng")?;
        validate_equal_lengths(edge_from.len(), edge_to.len(), "edge_from and edge_to")?;
        validate_equal_lengths(edge_from.len(), edge_weight_ds.len(), "edge arrays")?;
        validate_equal_lengths(edge_from.len(), edge_length_m.len(), "edge arrays")?;
        validate_equal_lengths(node_lat.len(), node_lng.len(), "node_lat and node_lng")?;
        let edge_from = usize_values(arrow_values(&edge_from), "edge_from")?;
        let edge_to = usize_values(arrow_values(&edge_to), "edge_to")?;
        let edge_weight_ds = usize_values(arrow_values(&edge_weight_ds), "edge_weight_ds")?;
        Ok(Self {
            graph: RoadGraph::build_with_length_and_coords(
                &edge_from,
                &edge_to,
                &edge_weight_ds,
                arrow_values(&edge_length_m),
                arrow_values(&node_lat),
                arrow_values(&node_lng),
            ),
        })
    }

    /// Nearest graph node of each point, as `(nodes, distances_m)`; see [`NO_NODE`].
    fn batch_nearest_nodes(
        &self,
        py: Python<'_>,
        latitudes: ArrowPyArray,
        longitudes: ArrowPyArray,
        max_distance_m: f64,
    ) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
        let latitudes = as_f64_array(latitudes, "latitudes")?;
        let longitudes = as_f64_array(longitudes, "longitudes")?;
        validate_equal_lengths(
            latitudes.len(),
            longitudes.len(),
            "latitudes and longitudes",
        )?;
        let (nodes, distances) = py.detach(|| {
            self.graph
                .batch_nearest_nodes(arrow_values(&latitudes), arrow_values(&longitudes))
        });
        let nodes = drop_far_nodes(nodes, &distances, max_distance_m);
        Ok((
            i64_results_into_arrow(nodes),
            f64_results_into_arrow(distances),
        ))
    }

    /// `(distances, connected)` of the shortest path between each pair of nodes.
    fn batch_distances(
        &self,
        py: Python<'_>,
        from_nodes: ArrowPyArray,
        to_nodes: ArrowPyArray,
    ) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
        let from_nodes = as_i64_array(from_nodes, "from_nodes")?;
        let to_nodes = as_i64_array(to_nodes, "to_nodes")?;
        validate_equal_lengths(from_nodes.len(), to_nodes.len(), "from_nodes and to_nodes")?;
        let (distances, connected) = py.detach(|| {
            batch_road_distances(
                &self.graph,
                arrow_values(&from_nodes),
                arrow_values(&to_nodes),
            )
        });
        Ok((
            f64_results_into_arrow(distances),
            bool_results_into_arrow(connected),
        ))
    }

    /// Shortest path of each pair of nodes, as `(lats, lngs, cumulative_weights, connected,
    /// starts, ends)`; pair `i` owns the waypoints `starts[i]..ends[i]`.
    fn batch_routes(
        &self,
        py: Python<'_>,
        from_nodes: ArrowPyArray,
        to_nodes: ArrowPyArray,
        max_waypoints: usize,
    ) -> PyResult<(
        ArrowPyArray,
        ArrowPyArray,
        ArrowPyArray,
        ArrowPyArray,
        ArrowPyArray,
        ArrowPyArray,
    )> {
        let from_nodes = as_i64_array(from_nodes, "from_nodes")?;
        let to_nodes = as_i64_array(to_nodes, "to_nodes")?;
        validate_equal_lengths(from_nodes.len(), to_nodes.len(), "from_nodes and to_nodes")?;
        let (lats, lngs, weights, connected, starts, ends) = py.detach(|| {
            batch_road_routes(
                &self.graph,
                arrow_values(&from_nodes),
                arrow_values(&to_nodes),
                max_waypoints,
            )
        });
        Ok((
            f64_results_into_arrow(lats),
            f64_results_into_arrow(lngs),
            i64_results_into_arrow(weights),
            bool_results_into_arrow(connected),
            u64_results_into_arrow(u64_from_usize(starts)),
            u64_results_into_arrow(u64_from_usize(ends)),
        ))
    }

    /// Route each pair's flow along its shortest path and total it per edge, as
    /// `(from_nodes, to_nodes, flows, dropped_flow)`.
    fn route_edge_flows(
        &self,
        py: Python<'_>,
        from_nodes: ArrowPyArray,
        to_nodes: ArrowPyArray,
        flows: ArrowPyArray,
    ) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray, f64)> {
        let from_nodes = as_i64_array(from_nodes, "from_nodes")?;
        let to_nodes = as_i64_array(to_nodes, "to_nodes")?;
        let flows = as_f64_array(flows, "flows")?;
        validate_equal_lengths(from_nodes.len(), to_nodes.len(), "from_nodes and to_nodes")?;
        validate_equal_lengths(from_nodes.len(), flows.len(), "node and flow arrays")?;
        let (from, to, total, dropped) = py.detach(|| {
            batch_route_edge_flows(
                &self.graph,
                arrow_values(&from_nodes),
                arrow_values(&to_nodes),
                arrow_values(&flows),
            )
        });
        Ok((
            u64_results_into_arrow(from.into_iter().map(|v| v as u64).collect()),
            u64_results_into_arrow(to.into_iter().map(|v| v as u64).collect()),
            f64_results_into_arrow(total),
            dropped,
        ))
    }
}

/// Nearest reference point of each query point, without building a graph; see [`NO_NODE`].
#[pyfunction]
pub fn nearest_nodes_arrow(
    py: Python<'_>,
    query_lat: ArrowPyArray,
    query_lng: ArrowPyArray,
    reference_lat: ArrowPyArray,
    reference_lng: ArrowPyArray,
    max_distance_m: f64,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let query_lat = as_f64_array(query_lat, "query_lat")?;
    let query_lng = as_f64_array(query_lng, "query_lng")?;
    let reference_lat = as_f64_array(reference_lat, "reference_lat")?;
    let reference_lng = as_f64_array(reference_lng, "reference_lng")?;
    validate_equal_lengths(query_lat.len(), query_lng.len(), "query coordinates")?;
    validate_equal_lengths(
        reference_lat.len(),
        reference_lng.len(),
        "reference coordinates",
    )?;
    let (nodes, distances) = py.detach(|| {
        batch_nearest_coordinates(
            arrow_values(&query_lat),
            arrow_values(&query_lng),
            arrow_values(&reference_lat),
            arrow_values(&reference_lng),
        )
    });
    let nodes = drop_far_nodes(nodes, &distances, max_distance_m);
    Ok((
        i64_results_into_arrow(nodes),
        f64_results_into_arrow(distances),
    ))
}
