use fastmob_core::preprocessing::trajectory_od::od_edge_counts_impl;
use fastmob_core::utils::validate_ends;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{ArrowIndexArrayExt, arrow_values, as_u64_array, u64_results_into_arrow};

/// Count each user's moves between consecutive H3 cells, as `(origins, destinations,
/// counts)`.
///
/// `cells` must be grouped by user, in time order, without nulls; `ends` are each user's
/// cumulative end.
#[pyfunction]
pub fn od_edge_counts_presorted(
    py: Python<'_>,
    cells: ArrowPyArray,
    ends: ArrowPyArray,
    drop_self_loops: bool,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let cells = as_u64_array(cells, "cells")?;
    let ends = ends.as_usize_slice()?;
    validate_ends(cells.len(), ends).map_err(PyValueError::new_err)?;

    let (origins, destinations, counts) =
        py.detach(|| od_edge_counts_impl(arrow_values(&cells), ends, drop_self_loops));

    Ok((
        u64_results_into_arrow(origins),
        u64_results_into_arrow(destinations),
        u64_results_into_arrow(counts),
    ))
}
