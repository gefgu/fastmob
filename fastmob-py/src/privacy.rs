use std::borrow::Cow;

use fastmob_core::preprocessing::h3::{INVALID_CELL, batch_latlng_to_cells};
use fastmob_core::privacy::{AttackKind, PrivacyRiskResult, privacy_assess_risk_impl};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    ArrowIndexArrayExt, arrow_valid_rows, arrow_values, as_nullable_f64_array, as_u32_array,
    as_u64_array, h3_resolution as parse_h3_resolution,
};

/// The result of [`privacy_assess_risk`]; every attribute is a PyArrow array.
#[pyclass(name = "PrivacyRiskResult")]
pub struct PyPrivacyRiskResult(PrivacyRiskResult);

#[pymethods]
impl PyPrivacyRiskResult {
    #[getter]
    fn user_indices(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.user_indices.clone())
    }
    #[getter]
    fn risks(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.risks.clone())
    }
    #[getter]
    fn force_lats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.force_lats.clone())
    }
    #[getter]
    fn force_lngs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.force_lngs.clone())
    }
    #[getter]
    fn row_indices(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.row_indices.clone())
    }
    #[getter]
    fn force_user_indices(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.force_user_indices.clone())
    }
    #[getter]
    fn instances(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.instances.clone())
    }
    #[getter]
    fn elems(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.elems.clone())
    }
    #[getter]
    fn probs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyarrow_array(py, self.0.probs.clone())
    }
}

fn pyarrow_array<'py>(py: Python<'py>, values: impl IntoPyObject<'py>) -> PyResult<Py<PyAny>> {
    PyModule::import(py, "pyarrow")?
        .getattr("array")?
        .call1((values,))
        .map(Bound::unbind)
}

fn attack_kind(name: &str) -> PyResult<AttackKind> {
    AttackKind::try_from(name).map_err(PyValueError::new_err)
}

/// Re-identification risk of each target user under a background-knowledge attack.
///
/// Locations are `location_ids` when given, otherwise H3 cells at `h3_resolution`.
#[pyfunction]
#[pyo3(signature = (latitudes, longitudes, ends, target_user_indices, attack, knowledge_length, time_keys=None, indices=None, tolerance=0.0, force_instances=false, h3_resolution=12, location_ids=None))]
pub fn privacy_assess_risk(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    ends: ArrowPyArray,
    target_user_indices: ArrowPyArray,
    attack: &str,
    knowledge_length: usize,
    time_keys: Option<ArrowPyArray>,
    indices: Option<ArrowPyArray>,
    tolerance: f64,
    force_instances: bool,
    h3_resolution: u8,
    location_ids: Option<ArrowPyArray>,
) -> PyResult<Py<PyPrivacyRiskResult>> {
    let time_keys = time_keys
        .map(|values| as_u32_array(values, "time_keys"))
        .transpose()?;
    let time_keys_slice = time_keys.as_ref().map(arrow_values);
    let indices = match indices.as_ref() {
        Some(values) => Some(values.as_usize_slice()?),
        None => None,
    };
    let ends = ends.as_usize_slice()?;
    let target_user_indices = target_user_indices.as_usize_slice()?;
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;
    let provided_location_ids = location_ids
        .map(|values| as_u64_array(values, "location_ids"))
        .transpose()?;
    if force_instances && provided_location_ids.is_some() {
        return Err(PyValueError::new_err(
            "force_instances is not supported with externally assigned location_ids",
        ));
    }
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;
    if provided_location_ids
        .as_ref()
        .is_some_and(|ids| ids.len() != latitudes.len())
    {
        return Err(PyValueError::new_err(
            "location_ids must have the same length as latitudes",
        ));
    }
    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let row_is_valid = |row: usize| valid_rows.as_ref().is_none_or(|rows| rows[row]);
    // Provided ids are read where they are; H3 cells are computed here.
    let (location_ids, h3_valid_rows) = if let Some(ids) = provided_location_ids.as_ref() {
        let cells = Cow::Borrowed(arrow_values(ids));
        let valid = (0..cells.len()).map(row_is_valid).collect();
        (cells, valid)
    } else {
        let resolution = parse_h3_resolution(h3_resolution, "h3_resolution")?;
        py.detach(|| {
            let cells = batch_latlng_to_cells(lats, lngs, resolution, valid_rows.as_deref());
            let valid: Vec<bool> = cells
                .iter()
                .enumerate()
                .map(|(row, &cell)| cell != INVALID_CELL && row_is_valid(row))
                .collect();
            (Cow::Owned(cells), valid)
        })
    };
    let result = privacy_assess_risk_impl(
        lats,
        lngs,
        time_keys_slice,
        indices,
        ends,
        target_user_indices,
        attack_kind(attack)?,
        knowledge_length,
        tolerance,
        force_instances,
        Some(&h3_valid_rows),
        &location_ids,
    )
    .map_err(PyValueError::new_err)?;
    Py::new(py, PyPrivacyRiskResult(result))
}
