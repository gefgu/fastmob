use fastmob_core::trajectory::distance::{
    dtw_distance_impl, frechet_distance_impl, hausdorff_distance_impl, lcss_similarity_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::run_two_sequence_arrow;

/// A metric over two sequences `(lats_a, lngs_a, lats_b, lngs_b, epsilon_km)`.
type Metric = fn(&[f64], &[f64], &[f64], &[f64], f64) -> Result<f64, String>;

/// Which trajectory metric to compute: `"dtw"`, `"frechet"`, `"hausdorff"` or `"lcss"`.
///
/// `epsilon_km` is the match radius, used by `"lcss"` only.
#[pyclass(name = "DistanceConfig", from_py_object)]
#[derive(Clone)]
pub struct PyDistanceConfig {
    pub method: String,
    pub epsilon_km: f64,
}

#[pymethods]
impl PyDistanceConfig {
    #[new]
    #[pyo3(signature = (method="dtw", epsilon_km=0.1))]
    fn new(method: &str, epsilon_km: f64) -> Self {
        PyDistanceConfig {
            method: method.to_string(),
            epsilon_km,
        }
    }
}

/// Distance in km between two trajectories. `"lcss"` returns a similarity in `[0, 1]`
/// instead.
#[pyfunction]
pub fn trajectory_distance(
    py: Python<'_>,
    latitudes_a: ArrowPyArray,
    longitudes_a: ArrowPyArray,
    latitudes_b: ArrowPyArray,
    longitudes_b: ArrowPyArray,
    config: PyDistanceConfig,
) -> PyResult<f64> {
    let metric: Metric = match config.method.as_str() {
        "dtw" => {
            |lats_a, lngs_a, lats_b, lngs_b, _| dtw_distance_impl(lats_a, lngs_a, lats_b, lngs_b)
        }
        "frechet" => |lats_a, lngs_a, lats_b, lngs_b, _| {
            frechet_distance_impl(lats_a, lngs_a, lats_b, lngs_b)
        },
        "hausdorff" => |lats_a, lngs_a, lats_b, lngs_b, _| {
            hausdorff_distance_impl(lats_a, lngs_a, lats_b, lngs_b)
        },
        "lcss" => lcss_similarity_impl,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown distance method: {other:?}"
            )));
        }
    };
    let epsilon_km = config.epsilon_km;
    run_two_sequence_arrow(
        py,
        latitudes_a,
        longitudes_a,
        latitudes_b,
        longitudes_b,
        |a, b| {
            metric(
                a.latitudes,
                a.longitudes,
                b.latitudes,
                b.longitudes,
                epsilon_km,
            )
        },
    )
}
