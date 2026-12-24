use fastmob_core::preprocessing::h3::{
    INVALID_CELL, batch_cells_to_latlng, batch_latlng_to_cells, batch_latlng_to_h3_centered,
};
use geo::{LineString, Polygon};
use h3o::CellIndex;
use h3o::geom::TilerBuilder;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{
    arrow_valid_rows, arrow_values, as_nullable_f64_array, as_nullable_u64_array,
    f64_results_into_arrow_nullable, h3_resolution, u64_results_into_arrow_nullable,
};

/// How resolution errors name the argument.
const RESOLUTION_NAME: &str = "H3 resolution";

/// A polygon from its `(lng, lat)` rings, the exterior one first.
fn polygon_from_rings(rings: Vec<Vec<(f64, f64)>>) -> Result<Polygon<f64>, String> {
    let mut rings = rings.into_iter();
    let exterior = rings
        .next()
        .ok_or_else(|| "polygon must have an exterior ring".to_owned())?;
    if exterior.len() < 4 {
        return Err("polygon exterior ring must have at least four coordinates".to_owned());
    }
    let interiors = rings
        .map(|ring| {
            if ring.len() < 4 {
                Err("polygon interior ring must have at least four coordinates".to_owned())
            } else {
                Ok(LineString::from(ring))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Polygon::new(LineString::from(exterior), interiors))
}

/// H3 cells covering a multipolygon, sorted and without duplicates.
///
/// `polygons` is a list of polygons, each a list of rings of `(longitude, latitude)` pairs.
/// Plain lists keep it free of GeoPandas/Shapely types, so the GIL can be released.
#[pyfunction]
pub fn h3_polygons_to_cells(
    py: Python<'_>,
    polygons: Vec<Vec<Vec<(f64, f64)>>>,
    resolution: u8,
) -> PyResult<Vec<u64>> {
    let resolution = h3_resolution(resolution, RESOLUTION_NAME)?;
    let result: Result<Vec<u64>, String> = py.detach(|| {
        let mut tiler = TilerBuilder::new(resolution).build();
        for polygon in polygons {
            tiler
                .add(polygon_from_rings(polygon)?)
                .map_err(|err| err.to_string())?;
        }
        let mut cells: Vec<u64> = tiler.into_coverage().map(u64::from).collect();
        cells.sort_unstable();
        cells.dedup();
        Ok(cells)
    });
    result.map_err(PyValueError::new_err)
}

/// The closed `(longitude, latitude)` boundary ring of each H3 cell.
#[pyfunction]
pub fn h3_cells_to_boundaries(py: Python<'_>, cells: Vec<u64>) -> PyResult<Vec<Vec<(f64, f64)>>> {
    let result: Result<Vec<Vec<(f64, f64)>>, String> = py.detach(|| {
        cells
            .into_iter()
            .map(|cell| {
                let cell = CellIndex::try_from(cell).map_err(|err| err.to_string())?;
                let mut ring: Vec<(f64, f64)> = cell
                    .boundary()
                    .iter()
                    .map(|point| (point.lng(), point.lat()))
                    .collect();
                if let Some(first) = ring.first().copied() {
                    ring.push(first);
                }
                Ok(ring)
            })
            .collect()
    });
    result.map_err(PyValueError::new_err)
}

/// Centre `(latitudes, longitudes)` of each H3 cell; null for a null or invalid cell.
#[pyfunction]
pub fn h3_to_latlng_arrow(
    py: Python<'_>,
    cells: ArrowPyArray,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let cells = as_nullable_u64_array(cells, "cells")?;
    let values = arrow_values(&cells);
    let valid_rows = arrow_valid_rows(&[&cells])?;
    let (lats, lngs) = py.detach(|| batch_cells_to_latlng(values, valid_rows.as_deref()));
    Ok((
        f64_results_into_arrow_nullable(lats),
        f64_results_into_arrow_nullable(lngs),
    ))
}

/// H3 cell of each point, for NumPy arrays.
#[pyfunction]
pub fn latlng_to_h3_numpy<'py>(
    py: Python<'py>,
    latitudes: PyReadonlyArray1<'py, f64>,
    longitudes: PyReadonlyArray1<'py, f64>,
    resolution: u8,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let resolution = h3_resolution(resolution, RESOLUTION_NAME)?;
    let lats = latitudes.as_slice()?;
    let lngs = longitudes.as_slice()?;

    let cells = py.detach(|| batch_latlng_to_cells(lats, lngs, resolution, None));

    Ok(PyArray1::from_vec(py, cells))
}

/// H3 cell of each point; null where the point has none.
#[pyfunction]
pub fn latlng_to_h3_arrow(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    resolution: u8,
) -> PyResult<ArrowPyArray> {
    let resolution = h3_resolution(resolution, RESOLUTION_NAME)?;
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;

    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;

    let cells = py.detach(|| batch_latlng_to_cells(lats, lngs, resolution, valid_rows.as_deref()));

    Ok(u64_results_into_arrow_nullable(cells, INVALID_CELL))
}

/// `(cells, center_latitudes, center_longitudes)` of each point in one pass, instead of
/// chaining [`latlng_to_h3_arrow`] and [`h3_to_latlng_arrow`].
#[pyfunction]
pub fn latlng_to_h3_centered_arrow(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    resolution: u8,
) -> PyResult<(ArrowPyArray, ArrowPyArray, ArrowPyArray)> {
    let resolution = h3_resolution(resolution, RESOLUTION_NAME)?;
    let latitudes = as_nullable_f64_array(latitudes, "latitudes")?;
    let longitudes = as_nullable_f64_array(longitudes, "longitudes")?;

    let lats = arrow_values(&latitudes);
    let lngs = arrow_values(&longitudes);
    let valid_rows = arrow_valid_rows(&[&latitudes, &longitudes])?;

    let (cells, center_lats, center_lngs) =
        py.detach(|| batch_latlng_to_h3_centered(lats, lngs, resolution, valid_rows.as_deref()));

    Ok((
        u64_results_into_arrow_nullable(cells, INVALID_CELL),
        f64_results_into_arrow_nullable(center_lats),
        f64_results_into_arrow_nullable(center_lngs),
    ))
}
