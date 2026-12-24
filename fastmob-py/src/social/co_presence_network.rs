//! RECAST: classify the edges of a co-presence network as friends, bridges, acquaintances
//! or random.

use arrow_array::{Float32Array, Float64Array, Int64Array, UInt8Array, UInt32Array, UInt64Array};
use fastmob_core::social::co_presence_network::{
    aggregate_flat_events, event_graphs, expected_degree_graph, flatten_events,
    local_clustering_coefficients, recast_classify, rnd_graph, t_rnd_graph, topological_overlaps,
    validate_recast,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{arrow_values, as_i64_array, as_u32_array, as_u64_array, into_arrow};

fn validate_lengths(from: &[u32], to: &[u32]) -> PyResult<()> {
    if from.len() != to.len() {
        return Err(PyValueError::new_err(
            "edge_from and edge_to must have the same length",
        ));
    }
    Ok(())
}

/// Check an edge list over the nodes `0..node_count`.
fn validate_graph(node_count: usize, from: &[u32], to: &[u32]) -> PyResult<()> {
    validate_lengths(from, to)?;
    if from
        .iter()
        .chain(to)
        .any(|&node| node as usize >= node_count)
    {
        return Err(PyValueError::new_err(
            "edge endpoints must be smaller than node_count",
        ));
    }
    Ok(())
}

/// Do `offsets` start at 0, end at `edge_count` and never decrease?
fn offsets_cover(offsets: &[u64], edge_count: usize) -> bool {
    offsets.first() == Some(&0)
        && offsets.last().copied() == Some(edge_count as u64)
        && offsets.windows(2).all(|pair| pair[0] <= pair[1])
}

/// The contact columns: who was where, from when to when.
struct Contacts {
    users: UInt32Array,
    locations: UInt32Array,
    starts: Int64Array,
    ends: Int64Array,
}

impl Contacts {
    fn new(
        users: ArrowPyArray,
        locations: ArrowPyArray,
        starts_ms: ArrowPyArray,
        ends_ms: ArrowPyArray,
    ) -> PyResult<Self> {
        Ok(Self {
            users: as_u32_array(users, "users")?,
            locations: as_u32_array(locations, "locations")?,
            starts: as_i64_array(starts_ms, "starts_ms")?,
            ends: as_i64_array(ends_ms, "ends_ms")?,
        })
    }

    /// The columns have one length, and `min_contact_ms` is positive.
    fn check_shape(&self, min_contact_ms: i64) -> PyResult<()> {
        let length = self.users.len();
        if length != self.locations.len()
            || length != self.starts.len()
            || length != self.ends.len()
        {
            return Err(PyValueError::new_err(
                "users, locations, starts_ms and ends_ms must have the same length",
            ));
        }
        if min_contact_ms <= 0 {
            return Err(PyValueError::new_err("min_contact_ms must be positive"));
        }
        Ok(())
    }

    /// No contact ends before it starts.
    fn check_intervals(&self) -> PyResult<()> {
        let starts = arrow_values(&self.starts);
        if arrow_values(&self.ends)
            .iter()
            .zip(starts)
            .any(|(end, start)| end < start)
        {
            return Err(PyValueError::new_err("ends_ms must be >= starts_ms"));
        }
        Ok(())
    }

    /// All the checks of the classification functions.
    fn check_recast_args(&self, min_contact_ms: i64, p_rnd: f64, replicas: usize) -> PyResult<()> {
        self.check_shape(min_contact_ms)?;
        if !(0.0..=1.0).contains(&p_rnd) {
            return Err(PyValueError::new_err("p_rnd must be between 0 and 1"));
        }
        if replicas == 0 {
            return Err(PyValueError::new_err("replicas must be at least 1"));
        }
        self.check_intervals()
    }
}

/// Local clustering coefficient of every node.
#[pyfunction]
#[pyo3(name = "recast_local_clustering_coefficients")]
pub fn recast_local_clustering_coefficients_py<'py>(
    py: Python<'py>,
    node_count: usize,
    edge_from: PyReadonlyArray1<'py, u32>,
    edge_to: PyReadonlyArray1<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let from = edge_from.as_slice()?;
    let to = edge_to.as_slice()?;
    validate_graph(node_count, from, to)?;
    Ok(py
        .detach(|| local_clustering_coefficients(node_count, from, to))
        .into_pyarray(py))
}

/// Topological overlap of every edge.
#[pyfunction]
#[pyo3(name = "recast_topological_overlaps")]
pub fn recast_topological_overlaps_py<'py>(
    py: Python<'py>,
    node_count: usize,
    edge_from: PyReadonlyArray1<'py, u32>,
    edge_to: PyReadonlyArray1<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let from = edge_from.as_slice()?;
    let to = edge_to.as_slice()?;
    validate_graph(node_count, from, to)?;
    Ok(py
        .detach(|| topological_overlaps(node_count, from, to))
        .into_pyarray(py))
}

/// Random graph whose nodes have the given degrees in expectation.
#[pyfunction]
#[pyo3(name = "recast_expected_degree_graph")]
pub fn recast_expected_degree_graph_py<'py>(
    py: Python<'py>,
    degrees: PyReadonlyArray1<'py, u64>,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<u32>>)> {
    let degrees = degrees.as_slice()?;
    let degree = degrees
        .iter()
        .map(|&value| usize::try_from(value))
        .collect::<Result<Vec<usize>, _>>()
        .map_err(|_| PyValueError::new_err("degrees exceed this platform's supported range"))?;
    let (from, to) = py.detach(|| expected_degree_graph(&degree, seed));
    Ok((from.into_pyarray(py), to.into_pyarray(py)))
}

/// Merge the edges of all event graphs, as `(from, to, persistence)`.
///
/// `edge_offsets` splits the edge columns by graph.
#[pyfunction]
#[pyo3(name = "recast_aggregate_event_graphs")]
pub fn recast_aggregate_event_graphs_py(
    py: Python<'_>,
    edge_offsets: ArrowPyArray,
    edge_from: ArrowPyArray,
    edge_to: ArrowPyArray,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let offsets = as_u64_array(edge_offsets, "edge_offsets")?;
    let from = as_u32_array(edge_from, "edge_from")?;
    let to = as_u32_array(edge_to, "edge_to")?;
    let offsets = arrow_values(&offsets);
    let (from, to) = (arrow_values(&from), arrow_values(&to));
    validate_lengths(from, to)?;
    if !offsets_cover(offsets, from.len()) {
        return Err(PyValueError::new_err(
            "edge_offsets must start at 0, end at edge count, and be non-decreasing",
        ));
    }
    let (from, to, persistence) = py.detach(|| aggregate_flat_events(offsets, from, to));
    Ok((
        into_arrow(UInt32Array::from(from)),
        into_arrow(UInt32Array::from(to)),
        into_arrow(Float64Array::from(persistence)),
    ))
}
/// One co-presence graph per UTC day, as `(window_starts_ms, edge_offsets, edge_from,
/// edge_to)`.
#[pyfunction]
#[pyo3(name = "recast_event_graphs")]
pub fn recast_event_graphs_py(
    py: Python<'_>,
    users: ArrowPyArray,
    locations: ArrowPyArray,
    starts_ms: ArrowPyArray,
    ends_ms: ArrowPyArray,
    min_contact_ms: i64,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let contacts = Contacts::new(users, locations, starts_ms, ends_ms)?;
    contacts.check_shape(min_contact_ms)?;
    contacts.check_intervals()?;
    let graph = py.detach(|| {
        flatten_events(&event_graphs(
            arrow_values(&contacts.users),
            arrow_values(&contacts.locations),
            arrow_values(&contacts.starts),
            arrow_values(&contacts.ends),
            min_contact_ms,
        ))
    });
    Ok((
        into_arrow(Int64Array::from(graph.window_starts_ms)),
        into_arrow(UInt64Array::from(graph.edge_offsets)),
        into_arrow(UInt32Array::from(graph.edge_from)),
        into_arrow(UInt32Array::from(graph.edge_to)),
    ))
}

/// Classify every edge: 0 friends, 1 bridges, 2 acquaintances, 3 random.
///
/// Returns `(edge_from, edge_to, persistence, topological_overlap, classes,
/// persistence_threshold, overlap_threshold, time_steps)`.
#[pyfunction]
#[pyo3(name = "recast_classify")]
pub fn recast_classify_py(
    py: Python<'_>,
    node_count: usize,
    users: ArrowPyArray,
    locations: ArrowPyArray,
    starts_ms: ArrowPyArray,
    ends_ms: ArrowPyArray,
    min_contact_ms: i64,
    p_rnd: f64,
    replicas: usize,
    seed: u64,
) -> PyResult<(
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    f64,
    f64,
    usize,
)> {
    let contacts = Contacts::new(users, locations, starts_ms, ends_ms)?;
    contacts.check_recast_args(min_contact_ms, p_rnd, replicas)?;
    let result = py.detach(|| {
        recast_classify(
            node_count,
            arrow_values(&contacts.users),
            arrow_values(&contacts.locations),
            arrow_values(&contacts.starts),
            arrow_values(&contacts.ends),
            min_contact_ms,
            p_rnd,
            replicas,
            seed,
        )
    });
    Ok((
        into_arrow(UInt32Array::from(result.edge_from)),
        into_arrow(UInt32Array::from(result.edge_to)),
        into_arrow(Float32Array::from(result.persistence)),
        into_arrow(Float32Array::from(result.topological_overlap)),
        into_arrow(UInt8Array::from(result.classes)),
        result.persistence_threshold,
        result.overlap_threshold,
        result.time_steps,
    ))
}

/// Randomised version of one graph.
#[pyfunction]
#[pyo3(name = "recast_rnd")]
pub fn recast_rnd_py(
    py: Python<'_>,
    node_count: usize,
    edge_from: ArrowPyArray,
    edge_to: ArrowPyArray,
    seed: u64,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let from = as_u32_array(edge_from, "edge_from")?;
    let to = as_u32_array(edge_to, "edge_to")?;
    let (from, to) = (arrow_values(&from), arrow_values(&to));
    validate_graph(node_count, from, to)?;
    let (from, to) = py.detach(|| rnd_graph(node_count, from, to, seed));
    Ok((
        into_arrow(UInt32Array::from(from)),
        into_arrow(UInt32Array::from(to)),
    ))
}

/// Randomised version of a sequence of daily graphs, in the layout of
/// `recast_event_graphs`.
#[pyfunction]
#[pyo3(name = "recast_t_rnd")]
pub fn recast_t_rnd_py(
    py: Python<'_>,
    node_count: usize,
    window_starts_ms: ArrowPyArray,
    edge_offsets: ArrowPyArray,
    edge_from: ArrowPyArray,
    edge_to: ArrowPyArray,
    replica: usize,
    seed: u64,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let windows = as_i64_array(window_starts_ms, "window_starts_ms")?;
    let offsets = as_u64_array(edge_offsets, "edge_offsets")?;
    let from = as_u32_array(edge_from, "edge_from")?;
    let to = as_u32_array(edge_to, "edge_to")?;
    let windows = arrow_values(&windows);
    let offsets = arrow_values(&offsets);
    let (from, to) = (arrow_values(&from), arrow_values(&to));
    validate_lengths(from, to)?;
    if offsets.len() != windows.len() + 1 || !offsets_cover(offsets, from.len()) {
        return Err(PyValueError::new_err(
            "edge_offsets must start at 0, end at edge count, and have one entry per window plus one",
        ));
    }
    let graph = py.detach(|| t_rnd_graph(node_count, windows, offsets, from, to, replica, seed));
    Ok((
        into_arrow(Int64Array::from(graph.window_starts_ms)),
        into_arrow(UInt64Array::from(graph.edge_offsets)),
        into_arrow(UInt32Array::from(graph.edge_from)),
        into_arrow(UInt32Array::from(graph.edge_to)),
    ))
}

/// [`recast_classify`] plus the comparisons against random graphs that justify the classes.
///
/// Returns a list: the eight [`recast_classify`] values; then the observed persistence and
/// overlap and the random persistence and overlap; then observed, random mean and random std
/// of clustering, for the full and for the random-only network; then the event graphs as in
/// `recast_event_graphs`.
#[pyfunction]
#[pyo3(name = "recast_validate")]
pub fn recast_validate_py(
    py: Python<'_>,
    node_count: usize,
    users: ArrowPyArray,
    locations: ArrowPyArray,
    starts_ms: ArrowPyArray,
    ends_ms: ArrowPyArray,
    min_contact_ms: i64,
    p_rnd: f64,
    replicas: usize,
    seed: u64,
) -> PyResult<Py<PyAny>> {
    let contacts = Contacts::new(users, locations, starts_ms, ends_ms)?;
    contacts.check_recast_args(min_contact_ms, p_rnd, replicas)?;
    let result = py.detach(|| {
        validate_recast(
            node_count,
            arrow_values(&contacts.users),
            arrow_values(&contacts.locations),
            arrow_values(&contacts.starts),
            arrow_values(&contacts.ends),
            min_contact_ms,
            p_rnd,
            replicas,
            seed,
        )
    });
    let c = result.classification;
    let g = result.graph;
    let out = PyList::empty(py);
    out.append(into_arrow(UInt32Array::from(c.edge_from)))?;
    out.append(into_arrow(UInt32Array::from(c.edge_to)))?;
    out.append(into_arrow(Float32Array::from(c.persistence)))?;
    out.append(into_arrow(Float32Array::from(c.topological_overlap)))?;
    out.append(into_arrow(UInt8Array::from(c.classes)))?;
    out.append(c.persistence_threshold)?;
    out.append(c.overlap_threshold)?;
    out.append(c.time_steps)?;
    out.append(into_arrow(Float32Array::from(result.observed_persistence)))?;
    out.append(into_arrow(Float32Array::from(result.observed_overlap)))?;
    out.append(into_arrow(Float32Array::from(result.random_persistence)))?;
    out.append(into_arrow(Float32Array::from(result.random_overlap)))?;
    out.append(into_arrow(Float64Array::from(
        result.full_observed_clustering,
    )))?;
    out.append(into_arrow(Float64Array::from(result.full_random_mean)))?;
    out.append(into_arrow(Float64Array::from(result.full_random_std)))?;
    out.append(into_arrow(Float64Array::from(
        result.random_only_observed_clustering,
    )))?;
    out.append(into_arrow(Float64Array::from(
        result.random_only_random_mean,
    )))?;
    out.append(into_arrow(Float64Array::from(
        result.random_only_random_std,
    )))?;
    out.append(into_arrow(Int64Array::from(g.window_starts_ms)))?;
    out.append(into_arrow(UInt64Array::from(g.edge_offsets)))?;
    out.append(into_arrow(UInt32Array::from(g.edge_from)))?;
    out.append(into_arrow(UInt32Array::from(g.edge_to)))?;
    Ok(out.into_any().unbind())
}
