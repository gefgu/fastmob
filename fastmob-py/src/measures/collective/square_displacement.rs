use fastmob_core::measures::collective::square_displacement::mean_square_displacement_indexed_impl;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::adapters::trajectory::run_indexed_timed_coordinate_arrow_ms;

/// Mean over users of the squared displacement `delta_s` seconds after their first record.
#[pyfunction]
pub fn mean_square_displacement_indexed(
    py: Python<'_>,
    latitudes: ArrowPyArray,
    longitudes: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    delta_s: f64,
) -> PyResult<f64> {
    run_indexed_timed_coordinate_arrow_ms(
        py,
        latitudes,
        longitudes,
        timestamps_ms,
        indices,
        ends,
        |view| {
            mean_square_displacement_indexed_impl(
                view.coordinates.latitudes,
                view.coordinates.longitudes,
                view.coordinates.times,
                view.indices,
                view.ends,
                delta_s,
                view.valid_rows,
            )
        },
    )?
    .map_err(PyValueError::new_err)
}
