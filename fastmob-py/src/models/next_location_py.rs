use fastmob_core::models::next_location::{
    MarkovLocationModel, NextLocationConfig as CoreNextLocationConfig, markov_fit_indexed,
    markov_predict_batch,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_values, as_u32_array, f64_results_into_arrow, u32_results_into_arrow,
    u64_from_usize, u64_results_into_arrow,
};

/// Order-k Markov next-location models (with backoff), one per user.
///
/// Fitting is the expensive step, so the handle is built once and queried many times.
#[pyclass(name = "NextLocationModels")]
pub struct PyNextLocationModels {
    models: Vec<MarkovLocationModel>,
}

#[pymethods]
impl PyNextLocationModels {
    #[new]
    #[pyo3(signature = (location_codes, sorted_indices, ends, order=1, backoff=true))]
    fn new(
        location_codes: ArrowPyArray,
        sorted_indices: ArrowPyArray,
        ends: ArrowPyArray,
        order: usize,
        backoff: bool,
    ) -> PyResult<Self> {
        let codes = as_u32_array(location_codes, "location_codes")?;
        let indices = sorted_indices.as_usize_slice()?;
        let ends = ends.as_usize_slice()?;
        let config = CoreNextLocationConfig::new(order, backoff);
        let models = markov_fit_indexed(arrow_values(&codes), indices, ends, &config)
            .map_err(PyValueError::new_err)?;
        Ok(Self { models })
    }

    /// Predict the next location of every user from their recent context.
    ///
    /// Contexts are given in the user order used to fit. Returns
    /// `(codes, probs, user_starts, user_ends)` with up to `top_k` candidates per user, most
    /// frequent first; fewer when there are fewer candidates, or none for an unseen context
    /// without backoff.
    #[pyo3(signature = (context_codes, context_starts, context_ends, top_k=1))]
    fn predict_batch(
        &self,
        context_codes: ArrowPyArray,
        context_starts: ArrowPyArray,
        context_ends: ArrowPyArray,
        top_k: usize,
    ) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
        let codes = as_u32_array(context_codes, "context_codes")?;
        let starts = context_starts.as_usize_slice()?;
        let ends = context_ends.as_usize_slice()?;
        let (out_codes, out_probs, out_starts, out_ends) =
            markov_predict_batch(&self.models, arrow_values(&codes), starts, ends, top_k)
                .map_err(PyValueError::new_err)?;
        Ok((
            u32_results_into_arrow(out_codes),
            f64_results_into_arrow(out_probs),
            u64_results_into_arrow(u64_from_usize(out_starts)),
            u64_results_into_arrow(u64_from_usize(out_ends)),
        ))
    }

    fn __len__(&self) -> usize {
        self.models.len()
    }
}
