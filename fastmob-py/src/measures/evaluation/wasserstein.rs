use fastmob_core::measures::evaluation::wasserstein::empirical_wasserstein_1d;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{arrow_values, as_f64_array};

/// First Wasserstein distance between two 1-D samples.
#[pyfunction]
pub fn wasserstein(a: ArrowPyArray, b: ArrowPyArray) -> PyResult<f64> {
    let a = as_f64_array(a, "a")?;
    let b = as_f64_array(b, "b")?;
    let (a, b) = (arrow_values(&a), arrow_values(&b));
    // The kernel never finishes on a NaN when the samples differ in size.
    if a.iter().chain(b).any(|value| value.is_nan()) {
        return Err(PyValueError::new_err("samples must not contain NaN"));
    }
    empirical_wasserstein_1d(a, b).map_err(PyValueError::new_err)
}
