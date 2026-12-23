use fastmob_core::trajectory::shape_cluster::cluster_shape_signatures;
use fastmob_core::trajectory::shape_signature::batch_distance_geometry_signatures;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Distance-geometry shape signature of each `(lats, lngs)` trajectory.
///
/// Returns a flat, row-major `n_trajectories * depth * (depth + 1) / 2` array; Python
/// reshapes it.
#[pyfunction]
pub fn trajectory_shape_signatures<'py>(
    py: Python<'py>,
    trajectories: Vec<(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>)>,
    depth: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // Copied, although the kernels only read them: another Python thread can write to a NumPy array
    // while the GIL is released.
    let owned: Vec<(Vec<f64>, Vec<f64>)> = trajectories
        .iter()
        .map(|(lats, lngs)| Ok((lats.as_slice()?.to_vec(), lngs.as_slice()?.to_vec())))
        .collect::<PyResult<_>>()?;

    let signatures = py
        .detach(|| batch_distance_geometry_signatures(&owned, depth))
        .map_err(PyValueError::new_err)?;

    let flat: Vec<f64> = signatures.into_iter().flatten().collect();
    Ok(flat.into_pyarray(py))
}

/// DBSCAN, with a Euclidean radius `epsilon`, over flat row-major signatures of
/// `signature_len` values each.
///
/// Returns one label per trajectory: a cluster id, or `-1` for noise.
#[pyfunction]
pub fn cluster_trajectory_shape_signatures<'py>(
    py: Python<'py>,
    flat_signatures: PyReadonlyArray1<'py, f64>,
    signature_len: usize,
    epsilon: f64,
    min_cluster_size: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let flat = flat_signatures.as_slice()?;
    if signature_len == 0 || !flat.len().is_multiple_of(signature_len) {
        return Err(PyValueError::new_err(
            "flat_signatures length must be a multiple of signature_len",
        ));
    }
    // Copied for the same reason as in `trajectory_shape_signatures`.
    let rows: Vec<Vec<f64>> = flat
        .chunks_exact(signature_len)
        .map(<[f64]>::to_vec)
        .collect();

    let labels = py
        .detach(|| cluster_shape_signatures(&rows, epsilon, min_cluster_size))
        .map_err(PyValueError::new_err)?;

    Ok(labels.into_pyarray(py))
}
