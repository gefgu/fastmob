//! Common part of commuters (CPC) and of links (CPL) between two OD matrices.
//!
//! Each matrix is three sparse columns: origin, destination and an optional flow weight.

use std::borrow::Cow;

use arrow_array::{Array, ArrowPrimitiveType, Float64Array, PrimitiveArray};
use fastmob_core::measures::evaluation::cpc::{
    EdgeCounts, common_part_of_commuters_distance as core_cpc_distance,
    common_part_of_commuters_from_counts, common_part_of_links_from_counts, sparse_edge_counts,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{as_nullable_u32_array, as_nullable_u64_array};

/// The flow column of a matrix; without one every row counts once.
enum Weights {
    Values(Float64Array),
    Ones,
}

impl Weights {
    fn len(&self) -> Option<usize> {
        match self {
            Self::Values(values) => Some(values.len()),
            Self::Ones => None,
        }
    }

    fn value(&self, index: usize) -> f64 {
        match self {
            Self::Values(values) => {
                // A missing flow, null or NaN, counts as zero.
                if values.is_valid(index) && !values.value(index).is_nan() {
                    values.value(index)
                } else {
                    0.0
                }
            }
            Self::Ones => 1.0,
        }
    }
}

fn weights(array: Option<ArrowPyArray>, name: &str) -> PyResult<Weights> {
    let Some(array) = array else {
        return Ok(Weights::Ones);
    };
    let (array, _) = array.into_inner();
    array
        .as_any()
        .downcast_ref::<Float64Array>()
        .cloned()
        .map(Weights::Values)
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be an Arrow float64 array")))
}

/// One OD matrix with ids of type `T`.
struct OdColumns<T: ArrowPrimitiveType> {
    origin: PrimitiveArray<T>,
    destination: PrimitiveArray<T>,
    weight: Weights,
}

impl<T> OdColumns<T>
where
    T: ArrowPrimitiveType,
    T::Native: std::hash::Hash + Eq,
{
    fn check_lengths(&self, name: &str) -> PyResult<()> {
        let length = self.origin.len();
        if length != self.destination.len() || self.weight.len().is_some_and(|w| length != w) {
            return Err(PyValueError::new_err(format!(
                "origin_{name}, destination_{name}, and weight_{name} must have equal lengths"
            )));
        }
        Ok(())
    }

    /// Flow per edge and the total flow.
    // Inlined so that the core counting loop stays a function of its own: inlined into this
    // one it compiles about 5% slower.
    #[inline(always)]
    fn edge_counts(&self) -> PyResult<(EdgeCounts<T::Native>, f64)> {
        let rows = (0..self.origin.len()).map(|index| {
            (
                self.origin
                    .is_valid(index)
                    .then(|| self.origin.value(index)),
                self.destination
                    .is_valid(index)
                    .then(|| self.destination.value(index)),
                self.weight.value(index),
            )
        });
        sparse_edge_counts(rows).map_err(PyValueError::new_err)
    }
}

/// Downcast the columns of both matrices, `a` then `b`, ids before weights.
fn od_pair<T: ArrowPrimitiveType>(
    ids: [ArrowPyArray; 4],
    weight_a: Option<ArrowPyArray>,
    weight_b: Option<ArrowPyArray>,
    as_ids: fn(ArrowPyArray, &str) -> PyResult<PrimitiveArray<T>>,
) -> PyResult<(OdColumns<T>, OdColumns<T>)> {
    let [origin_a, destination_a, origin_b, destination_b] = ids;
    let origin_a = as_ids(origin_a, "origin_a")?;
    let destination_a = as_ids(destination_a, "destination_a")?;
    let origin_b = as_ids(origin_b, "origin_b")?;
    let destination_b = as_ids(destination_b, "destination_b")?;
    let a = OdColumns {
        origin: origin_a,
        destination: destination_a,
        weight: weights(weight_a, "weight_a")?,
    };
    let b = OdColumns {
        origin: origin_b,
        destination: destination_b,
        weight: weights(weight_b, "weight_b")?,
    };
    Ok((a, b))
}

fn commuters<T>((a, b): (OdColumns<T>, OdColumns<T>)) -> PyResult<f64>
where
    T: ArrowPrimitiveType,
    T::Native: std::hash::Hash + Eq,
{
    a.check_lengths("a")?;
    b.check_lengths("b")?;
    let (counts_a, total_a) = a.edge_counts()?;
    let (counts_b, total_b) = b.edge_counts()?;
    Ok(common_part_of_commuters_from_counts(
        counts_a, total_a, counts_b, total_b,
    ))
}

fn links<T>((a, b): (OdColumns<T>, OdColumns<T>)) -> PyResult<f64>
where
    T: ArrowPrimitiveType,
    T::Native: std::hash::Hash + Eq,
{
    a.check_lengths("a")?;
    b.check_lengths("b")?;
    let (counts_a, _) = a.edge_counts()?;
    let (counts_b, _) = b.edge_counts()?;
    Ok(common_part_of_links_from_counts(&counts_a, &counts_b))
}

/// CPC of two OD matrices whose ids were factorized to shared `uint32` codes.
#[pyfunction]
pub fn common_part_of_commuters(
    origin_a: ArrowPyArray,
    destination_a: ArrowPyArray,
    weight_a: Option<ArrowPyArray>,
    origin_b: ArrowPyArray,
    destination_b: ArrowPyArray,
    weight_b: Option<ArrowPyArray>,
) -> PyResult<f64> {
    commuters(od_pair(
        [origin_a, destination_a, origin_b, destination_b],
        weight_a,
        weight_b,
        as_nullable_u32_array,
    )?)
}

/// [`common_part_of_commuters`] for ids that are already `uint64` (such as H3 cells), so
/// no factorization is needed.
#[pyfunction]
pub fn common_part_of_commuters_u64(
    origin_a: ArrowPyArray,
    destination_a: ArrowPyArray,
    weight_a: Option<ArrowPyArray>,
    origin_b: ArrowPyArray,
    destination_b: ArrowPyArray,
    weight_b: Option<ArrowPyArray>,
) -> PyResult<f64> {
    commuters(od_pair(
        [origin_a, destination_a, origin_b, destination_b],
        weight_a,
        weight_b,
        as_nullable_u64_array,
    )?)
}

/// Common part of links: CPC on which edges exist, ignoring how much flows on them.
#[pyfunction]
pub fn common_part_of_links(
    origin_a: ArrowPyArray,
    destination_a: ArrowPyArray,
    weight_a: Option<ArrowPyArray>,
    origin_b: ArrowPyArray,
    destination_b: ArrowPyArray,
    weight_b: Option<ArrowPyArray>,
) -> PyResult<f64> {
    links(od_pair(
        [origin_a, destination_a, origin_b, destination_b],
        weight_a,
        weight_b,
        as_nullable_u32_array,
    )?)
}

/// [`common_part_of_links`] for `uint64` ids.
#[pyfunction]
pub fn common_part_of_links_u64(
    origin_a: ArrowPyArray,
    destination_a: ArrowPyArray,
    weight_a: Option<ArrowPyArray>,
    origin_b: ArrowPyArray,
    destination_b: ArrowPyArray,
    weight_b: Option<ArrowPyArray>,
) -> PyResult<f64> {
    links(od_pair(
        [origin_a, destination_a, origin_b, destination_b],
        weight_a,
        weight_b,
        as_nullable_u64_array,
    )?)
}

/// The distances with NaN for the missing ones, which the kernel leaves out: the slot behind a null
/// holds any value.
fn distances_or_nan(array: &Float64Array) -> Cow<'_, [f64]> {
    if array.null_count() == 0 {
        Cow::Borrowed(&array.values()[..])
    } else {
        Cow::Owned(array.iter().map(|v| v.unwrap_or(f64::NAN)).collect())
    }
}

/// CPC of two aligned distance distributions.
#[pyfunction]
pub fn common_part_of_commuters_distance(
    values_a: ArrowPyArray,
    values_b: ArrowPyArray,
) -> PyResult<f64> {
    let (a, _) = values_a.into_inner();
    let (b, _) = values_b.into_inner();
    let a = a
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| PyValueError::new_err("values_a must be float64"))?;
    let b = b
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| PyValueError::new_err("values_b must be float64"))?;
    Ok(core_cpc_distance(
        &distances_or_nan(a),
        &distances_or_nan(b),
    ))
}
