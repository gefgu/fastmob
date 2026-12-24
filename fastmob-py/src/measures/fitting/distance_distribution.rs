use fastmob_core::measures::fitting::distance_distribution::{
    BinnedData, Family, Search, SearchRange, maximise_likelihood,
};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Maximum-likelihood search for a distance distribution.
///
/// `ranges` holds `(low, high, log)` per parameter, `starts` one unconstrained point after another
/// and `fixed` one parameter, `(index, value)`, to hold. Returns the unconstrained solution of the
/// searched parameters and its negative log-likelihood.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fit_distance_counts(
    py: Python<'_>,
    family: &str,
    ranges: Vec<(f64, f64, bool)>,
    nodes: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray1<'_, f64>,
    counts: PyReadonlyArray1<'_, f64>,
    values: Option<PyReadonlyArray1<'_, f64>>,
    starts: Vec<f64>,
    step: f64,
    max_iter: usize,
    polish: bool,
    fixed: Option<(usize, f64)>,
) -> PyResult<(Vec<f64>, f64)> {
    let family: Family = family.parse().map_err(PyValueError::new_err)?;
    let ranges: Vec<SearchRange> = ranges
        .into_iter()
        .map(|(low, high, log)| SearchRange { low, high, log })
        .collect();
    let data = BinnedData {
        nodes: nodes.as_slice()?,
        weights: weights.as_slice()?,
        counts: counts.as_slice()?,
        values: values.as_ref().map(|v| v.as_slice()).transpose()?,
    };
    let search = Search {
        starts: &starts,
        step,
        max_iter,
        polish,
    };
    py.detach(|| maximise_likelihood(family, &ranges, fixed, &data, &search))
        .map_err(PyValueError::new_err)
}
