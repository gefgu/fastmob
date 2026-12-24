use std::borrow::Cow;

use arrow_array::{Array, Float64Array, Int64Array, StringArray};
use fastmob_core::utils::validate_indexed_ends;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;
use rustc_hash::FxHashMap;

use super::map_match::{Fix, Match, MatchSettings, Segment, match_users};
use super::road_graph_py::RoadNetworkHandle;
use crate::utils::{
    ArrowIndexArrayExt, arrow_values, as_complete_f64_array, as_i64_array, as_nullable_f64_array,
    into_arrow,
};

/// Join the edge list with the node coordinates. Edges that name an unknown node are left out.
fn road_segments(
    edge_from: &[i64],
    edge_to: &[i64],
    edge_length_m: &[f64],
    node_ids: &[i64],
    node_lat: &[f64],
    node_lng: &[f64],
) -> PyResult<Vec<Segment>> {
    if edge_from.len() != edge_to.len() || edge_from.len() != edge_length_m.len() {
        return Err(PyValueError::new_err(
            "edge arrays must have the same length",
        ));
    }
    if node_ids.len() != node_lat.len() || node_ids.len() != node_lng.len() {
        return Err(PyValueError::new_err(
            "node arrays must have the same length",
        ));
    }
    let coordinates: FxHashMap<i64, (f64, f64)> = node_ids
        .iter()
        .zip(node_lat.iter().zip(node_lng))
        .map(|(&node, (&lat, &lng))| (node, (lat, lng)))
        .collect();
    let mut segments = Vec::with_capacity(edge_from.len());
    for ((&from, &to), &length_m) in edge_from.iter().zip(edge_to).zip(edge_length_m) {
        let (Some(&(from_lat, from_lng)), Some(&(to_lat, to_lng))) =
            (coordinates.get(&from), coordinates.get(&to))
        else {
            continue;
        };
        let (Ok(from), Ok(to)) = (usize::try_from(from), usize::try_from(to)) else {
            return Err(PyValueError::new_err("node ids must be non-negative"));
        };
        segments.push(Segment {
            from,
            to,
            from_lat,
            from_lng,
            to_lat,
            to_lng,
            length_m,
        });
    }
    Ok(segments)
}

/// Gather the fix columns, reading a null coordinate as NaN and a null time as no time.
fn gps_fixes(lat: &Float64Array, lng: &Float64Array, time_s: &Float64Array) -> PyResult<Vec<Fix>> {
    if lat.len() != lng.len() || lat.len() != time_s.len() {
        return Err(PyValueError::new_err(
            "latitudes, longitudes, and time values must have the same length",
        ));
    }
    let coordinate = |array: &Float64Array, row: usize| {
        if array.is_valid(row) {
            array.value(row)
        } else {
            f64::NAN
        }
    };
    Ok((0..lat.len())
        .map(|row| Fix {
            lat: coordinate(lat, row),
            lng: coordinate(lng, row),
            time_s: time_s.is_valid(row).then(|| time_s.value(row)),
        })
        .collect())
}

/// Map-match the fixes of many users on a prepared road network. See [`super::map_match`].
///
/// `ends` splits the rows by user; `indices` lists the row numbers grouped that way, or is `None` when the rows
/// already are. Returns `edge_from`, `edge_to`, `fraction`, `lat`, `lng`, `distance_m`, `status` and `score`,
/// one value per fix and null (status `"unmatched"`) where a fix has no candidate segment.
#[pyfunction]
pub fn match_trajectories(
    py: Python<'_>,
    network: PyRef<'_, RoadNetworkHandle>,
    edge_from: ArrowPyArray,
    edge_to: ArrowPyArray,
    edge_length_m: ArrowPyArray,
    node_ids: ArrowPyArray,
    node_lat: ArrowPyArray,
    node_lng: ArrowPyArray,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    times_s: ArrowPyArray,
    indices: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    candidate_radius_m: f64,
    max_candidates: usize,
    gps_sigma_m: f64,
    gap_seconds: f64,
    max_speed_mps: f64,
) -> PyResult<[ArrowPyArray; 8]> {
    let edge_from = as_i64_array(edge_from, "edge_from")?;
    let edge_to = as_i64_array(edge_to, "edge_to")?;
    let edge_length_m = as_complete_f64_array(edge_length_m, "edge_length_m")?;
    let node_ids = as_i64_array(node_ids, "node_ids")?;
    let node_lat = as_complete_f64_array(node_lat, "node_lat")?;
    let node_lng = as_complete_f64_array(node_lng, "node_lng")?;
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let times_s = as_nullable_f64_array(times_s, "times_s")?;
    let ends = ends.as_usize_slice()?;
    let indices = indices
        .as_ref()
        .map(|indices| indices.as_usize_slice())
        .transpose()?;
    let settings = MatchSettings {
        candidate_radius_m,
        max_candidates,
        gps_sigma_m,
        gap_seconds,
        max_speed_mps,
    };

    let graph = &network.graph;
    let n_rows = latitudes.len();
    // Without indices the rows are read in their own order.
    let rows = indices.map_or_else(|| Cow::Owned((0..n_rows).collect()), Cow::Borrowed);
    validate_indexed_ends(n_rows, &rows, ends).map_err(PyValueError::new_err)?;
    let segments = road_segments(
        arrow_values(&edge_from),
        arrow_values(&edge_to),
        arrow_values(&edge_length_m),
        arrow_values(&node_ids),
        arrow_values(&node_lat),
        arrow_values(&node_lng),
    )?;
    let fixes = gps_fixes(&latitudes, &longitudes, &times_s)?;
    let matches = py.detach(|| match_users(graph, &segments, &fixes, &rows, ends, &settings));

    let floats = |value: fn(&Match) -> f64| {
        into_arrow(Float64Array::from_iter(
            matches.iter().map(|found| found.as_ref().map(value)),
        ))
    };
    let nodes = |node: fn(&Match) -> usize| {
        into_arrow(Int64Array::from_iter(
            matches
                .iter()
                .map(|found| found.as_ref().map(|m| node(m) as i64)),
        ))
    };
    let status = StringArray::from_iter_values(matches.iter().map(|found| match found {
        None => "unmatched",
        Some(m) if m.sequence_start => "gap_start",
        Some(_) => "matched",
    }));
    Ok([
        nodes(|m| m.candidate.from),
        nodes(|m| m.candidate.to),
        floats(|m| m.candidate.fraction),
        floats(|m| m.candidate.lat),
        floats(|m| m.candidate.lng),
        floats(|m| m.candidate.distance_m),
        into_arrow(status),
        floats(|m| m.score),
    ])
}
