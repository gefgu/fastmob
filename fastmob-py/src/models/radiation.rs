use fastmob_core::models::radiation::{
    model_radiation_probabilities_impl, model_radiation_sample_flows_impl,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_values, as_complete_f64_array, as_f64_array, f64_results_into_arrow,
    u32_results_into_arrow,
};

/// `(origins, destinations, values)`, one row per origin-destination pair.
type RadiationFlows = (ArrowPyArray, ArrowPyArray, ArrowPyArray);

fn u32_location_indices(indices: impl IntoIterator<Item = usize>) -> Vec<u32> {
    indices
        .into_iter()
        .map(|value| u32::try_from(value).expect("location index exceeds u32 range"))
        .collect()
}

/// The four location columns of the radiation model; weights and outflows may not be NaN.
struct Locations {
    latitudes: arrow_array::Float64Array,
    longitudes: arrow_array::Float64Array,
    relevances: arrow_array::Float64Array,
    tot_outflows: arrow_array::Float64Array,
}

impl Locations {
    fn new(
        latitudes: ArrowPyArray,
        longitudes: ArrowPyArray,
        relevances: ArrowPyArray,
        tot_outflows: ArrowPyArray,
    ) -> PyResult<Self> {
        Ok(Self {
            latitudes: as_f64_array(latitudes, "latitudes")?,
            longitudes: as_f64_array(longitudes, "longitudes")?,
            relevances: as_complete_f64_array(relevances, "relevances")?,
            tot_outflows: as_complete_f64_array(tot_outflows, "tot_outflows")?,
        })
    }
}

/// Radiation-model flow probabilities between every pair of locations, keeping only positive
/// values.
///
/// With `out_format="flows"` each probability is multiplied by the origin's total outflow and
/// rounded.
#[pyfunction]
pub fn model_radiation_flows_arrow(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    relevances: ArrowPyArray,
    tot_outflows: ArrowPyArray,
    out_format: &str,
) -> PyResult<RadiationFlows> {
    let locations = Locations::new(latitudes, longitudes, relevances, tot_outflows)?;
    let (origins, destinations, mut values) = py
        .detach(|| {
            model_radiation_probabilities_impl(
                arrow_values(&locations.latitudes),
                arrow_values(&locations.longitudes),
                arrow_values(&locations.relevances),
                arrow_values(&locations.tot_outflows),
            )
        })
        .map_err(PyValueError::new_err)?;
    if out_format == "flows" {
        for (index, value) in values.iter_mut().enumerate() {
            *value = (locations.tot_outflows.value(origins[index]) * *value).round();
        }
    }
    let keep: Vec<usize> = values
        .iter()
        .enumerate()
        .filter_map(|(i, value)| (*value > 0.0).then_some(i))
        .collect();
    Ok((
        u32_results_into_arrow(u32_location_indices(keep.iter().map(|&i| origins[i]))),
        u32_results_into_arrow(u32_location_indices(keep.iter().map(|&i| destinations[i]))),
        f64_results_into_arrow(keep.iter().map(|&i| values[i]).collect()),
    ))
}

/// Draw integer flows from the radiation model, reproducibly for a given `seed`.
#[pyfunction]
pub fn model_radiation_sample_flows_arrow(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    relevances: ArrowPyArray,
    tot_outflows: ArrowPyArray,
    seed: u64,
) -> PyResult<RadiationFlows> {
    let locations = Locations::new(latitudes, longitudes, relevances, tot_outflows)?;
    let (origins, destinations, values) = py
        .detach(|| {
            model_radiation_sample_flows_impl(
                arrow_values(&locations.latitudes),
                arrow_values(&locations.longitudes),
                arrow_values(&locations.relevances),
                arrow_values(&locations.tot_outflows),
                seed,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        u32_results_into_arrow(u32_location_indices(origins)),
        u32_results_into_arrow(u32_location_indices(destinations)),
        f64_results_into_arrow(values),
    ))
}
