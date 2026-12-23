use arrow_array::ArrayRef;
use fastmob_core::measures::{
    collective::visitation_law::visitation_distances_km as core_visitation_distances_km,
    fitting::visitation_law::{
        aggregate_visitation_cells_impl, bin_visitation_law_impl, fit_visitation_law_impl,
    },
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;

use crate::{
    measures::individual::factorization::factorize_array,
    utils::{
        MILLISECONDS_PER_DAY, arrow_values, as_f64_array, as_i64_array, as_u32_array, as_u64_array,
        f64_results_into_arrow, u32_results_into_arrow, u64_results_into_arrow,
    },
};

/// Distance (km) from each home to the paired location.
#[pyfunction]
pub fn visitation_distances(
    home_latitudes: ArrowPyArray,
    home_longitudes: ArrowPyArray,
    location_latitudes: ArrowPyArray,
    location_longitudes: ArrowPyArray,
) -> PyResult<Vec<f64>> {
    let home_latitudes = as_f64_array(home_latitudes, "home_latitudes")?;
    let home_longitudes = as_f64_array(home_longitudes, "home_longitudes")?;
    let location_latitudes = as_f64_array(location_latitudes, "location_latitudes")?;
    let location_longitudes = as_f64_array(location_longitudes, "location_longitudes")?;
    core_visitation_distances_km(
        arrow_values(&home_latitudes),
        arrow_values(&home_longitudes),
        arrow_values(&location_latitudes),
        arrow_values(&location_longitudes),
    )
    .map_err(PyValueError::new_err)
}

/// Least-squares fit of `rho = mu * rf^-eta` in log-log space: `(eta, mu, r2, rf_min, rf_max)`,
/// the last two being the range of the points used.
#[pyfunction]
#[pyo3(signature = (rf_values, rho_values, min_rf=None, max_rf=None))]
pub fn fit_visitation_law(
    rf_values: ArrowPyArray,
    rho_values: ArrowPyArray,
    min_rf: Option<f64>,
    max_rf: Option<f64>,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let rf_values = as_f64_array(rf_values, "rf_values")?;
    let rho_values = as_f64_array(rho_values, "rho_values")?;
    fit_visitation_law_impl(
        arrow_values(&rf_values),
        arrow_values(&rho_values),
        min_rf,
        max_rf,
    )
    .map_err(PyValueError::new_err)
}

/// Dense `u32` codes for a user or location identifier column of any factorizable type.
fn codes_for_grouping(array: ArrayRef) -> Result<Vec<u32>, String> {
    factorize_array(array.as_ref(), false).map(|(codes, _)| codes)
}

/// Log-binned `(rf, rho)` points of the visitation law.
///
/// `r_km` and `f` must be non-null `float64`. The identifier columns are factorized here.
#[pyfunction]
pub fn bin_visitation_law_arrow(
    py: Python<'_>,
    user_ids: ArrowPyArray,
    location_ids: ArrowPyArray,
    r_km: ArrowPyArray,
    f: ArrowPyArray,
    n_bins: usize,
    distance_bin_width_km: f64,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let (user_ids, _) = user_ids.into_inner();
    let (location_ids, _) = location_ids.into_inner();
    let r_km = as_f64_array(r_km, "r_km")?;
    let f = as_f64_array(f, "f")?;
    let (rf, rho) = py
        .detach(|| {
            let user_codes = codes_for_grouping(user_ids)?;
            let location_codes = codes_for_grouping(location_ids)?;
            bin_visitation_law_impl(
                &user_codes,
                &location_codes,
                arrow_values(&r_km),
                arrow_values(&f),
                n_bins,
                distance_bin_width_km,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((f64_results_into_arrow(rf), f64_results_into_arrow(rho)))
}

/// Aggregate staypoints into one row per `(user, H3 cell)` pair.
///
/// Returns `(user_codes, h3_cells, n_staypoints, f, loc_lat, loc_lng)`, where `f` counts
/// the distinct calendar days of the pair. No input may contain nulls.
#[pyfunction]
pub fn aggregate_visitation_cells_arrow(
    py: Python<'_>,
    user_codes: ArrowPyArray,
    h3_cells: ArrowPyArray,
    timestamps_ms: ArrowPyArray,
    lats: ArrowPyArray,
    lngs: ArrowPyArray,
) -> PyResult<(
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
    ArrowPyArray,
)> {
    let user_codes = as_u32_array(user_codes, "user_codes")?;
    let h3_cells = as_u64_array(h3_cells, "h3_cells")?;
    let timestamps_ms = as_i64_array(timestamps_ms, "timestamps_ms")?;
    let lats = as_f64_array(lats, "lats")?;
    let lngs = as_f64_array(lngs, "lngs")?;
    let (out_users, out_cells, out_counts, out_f, out_lat, out_lng) = py
        .detach(|| {
            let days: Vec<i64> = arrow_values(&timestamps_ms)
                .iter()
                .map(|ms| ms.div_euclid(MILLISECONDS_PER_DAY))
                .collect();
            aggregate_visitation_cells_impl(
                arrow_values(&user_codes),
                arrow_values(&h3_cells),
                &days,
                arrow_values(&lats),
                arrow_values(&lngs),
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        u32_results_into_arrow(out_users),
        u64_results_into_arrow(out_cells),
        u64_results_into_arrow(out_counts),
        f64_results_into_arrow(out_f),
        f64_results_into_arrow(out_lat),
        f64_results_into_arrow(out_lng),
    ))
}
