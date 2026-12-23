//! PyO3 bindings of `fastmob-core`: the `fastmob._core` extension module.
//!
//! Each binding converts its Arrow/NumPy arguments, calls a core kernel and converts the
//! result back. The shared conversions live in [`utils`] and [`adapters`].

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

mod adapters;
mod hierarchy_py;
mod integration;
mod measures;
mod models;
mod network;
mod preprocessing;
mod privacy;
mod social;
mod trajectory;
mod utils;

use pyo3::prelude::*;

use integration::events_py;
use measures::collective::{interest_network, square_displacement, stvd, visitation_law};
#[cfg(feature = "stvd-emd")]
use measures::evaluation::stvd_emd;
use measures::evaluation::{cpc, jsd, kl_divergence, wasserstein};
use measures::fitting::{daily_location_lognormal, distance_distribution, truncated_powerlaw};
use measures::individual::{
    activity, diversity, entropy, factorization, home_location, indexed_user_indices,
    individual_mobility_network, jump_lengths, k_radius_of_gyration, location_frequency,
    max_distance_from_point, maximum_distance, motifs, radius_of_gyration, recency_rank,
    spatial_counts, time_ordering, total_distance, try_presorted, uncorrelated_entropy,
    waiting_times,
};
use models::{
    ditras, epr, geosim, markov_diary, next_location_py, od, radiation, social_graph, sts_epr,
};
use network::{map_match_py, road_graph_py};
use preprocessing::{
    cdr, clustering, compress_traj_py, expand_trajectory_py, filter_traj_py, h3_cluster_py, h3_py,
    outliers_traj_py, segment_traj_py, simplify_traj_py, stay_locations_py, trajectory_od_py,
};
use social::co_presence_network;
use trajectory::{distance_py, interpolate_at_py, interpolate_py, shape_cluster_py, smooth_py};
use utils::haversine_py;

/// Register each `#[pyfunction]` of the list on the module.
macro_rules! add_functions {
    ($module:ident, [$($function:path),+ $(,)?]) => {
        $($module.add_function(wrap_pyfunction!($function, $module)?)?;)+
    };
}

fn add_individual_measures(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        [
            activity::activity_counts,
            activity::activity_transition_counts,
            activity::daily_activity_percentages,
            diversity::diversity_users,
            entropy::real_entropy_users,
            entropy::trajectory_predictability_batch,
            uncorrelated_entropy::uncorrelated_entropy_indexed,
            uncorrelated_entropy::uncorrelated_entropy_presorted,
            factorization::factorize_arrow,
            indexed_user_indices::indexed_user_indices,
            indexed_user_indices::single_user_indices,
            time_ordering::time_ordered_user_indices,
            time_ordering::presorted_user_starts_ends,
            time_ordering::validate_timestamps_sorted,
            time_ordering::validate_timestamps_within_ends,
            time_ordering::coordinates_all_finite,
            time_ordering::timestamps_ms_all_valid,
            time_ordering::epoch_ms,
            time_ordering::clock_field,
            time_ordering::value_run_boundaries,
            time_ordering::value_run_boundaries_try_presorted,
            try_presorted::jump_lengths_try_presorted,
            try_presorted::total_distance_try_presorted,
            try_presorted::maximum_distance_try_presorted,
            try_presorted::radius_of_gyration_try_presorted,
            try_presorted::mean_square_displacement_try_presorted,
            jump_lengths::jump_lengths_km,
            jump_lengths::jump_lengths_presorted,
            jump_lengths::jump_lengths_indexed,
            waiting_times::waiting_times_presorted,
            waiting_times::waiting_times_presorted_flat,
            waiting_times::waiting_times_indexed,
            waiting_times::waiting_times_indexed_flat,
            total_distance::total_distance_presorted,
            total_distance::total_distance_indexed,
            maximum_distance::maximum_distance_presorted,
            maximum_distance::maximum_distance_indexed,
            max_distance_from_point::max_distance_from_point_presorted,
            max_distance_from_point::max_distance_from_point_indexed,
            radius_of_gyration::radius_of_gyration_presorted,
            radius_of_gyration::radius_of_gyration_indexed,
            radius_of_gyration::radius_of_gyration_grouped,
            k_radius_of_gyration::k_radius_of_gyration_km,
            k_radius_of_gyration::k_radius_of_gyration_presorted,
            k_radius_of_gyration::k_radius_of_gyration_indexed,
            spatial_counts::number_of_visits_presorted,
            spatial_counts::number_of_visits_grouped,
            spatial_counts::number_of_locations_presorted,
            spatial_counts::number_of_locations_indexed,
            location_frequency::location_frequency_values_indexed,
            location_frequency::location_frequency_presorted,
            location_frequency::frequency_rank_indexed,
            location_frequency::frequency_rank_presorted,
            recency_rank::recency_rank_values_indexed,
            recency_rank::recency_rank_presorted,
            individual_mobility_network::individual_mobility_network_indexed,
            individual_mobility_network::individual_mobility_network_presorted,
            home_location::home_location_presorted,
            home_location::home_location_indexed,
            motifs::canonical_adjacency_form,
            motifs::encode_motif_purposes,
            motifs::daily_motifs_indexed,
            motifs::daily_motifs_presorted,
            motifs::daily_motifs_indexed_joined,
            motifs::daily_motifs_presorted_joined,
        ]
    );
    Ok(())
}

/// Collective measures, model evaluation and distribution fitting.
fn add_collective_measures(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        [
            interest_network::interest_network,
            stvd::mean_area_volume_arrow,
            square_displacement::square_displacement_km2,
            square_displacement::mean_square_displacement_indexed,
            visitation_law::visitation_distances_km,
            visitation_law::visitation_distances,
            visitation_law::bin_visitation_law_arrow,
            visitation_law::aggregate_visitation_cells_arrow,
            cpc::common_part_of_commuters,
            cpc::common_part_of_commuters_u64,
            cpc::common_part_of_links,
            cpc::common_part_of_links_u64,
            cpc::common_part_of_commuters_distance,
            wasserstein::wasserstein,
            jsd::jensen_shannon,
            kl_divergence::kullback_leibler_divergence,
            truncated_powerlaw::fit_truncated_powerlaw_grid,
            distance_distribution::fit_distance_counts,
            daily_location_lognormal::daily_unique_location_histogram_arrow,
        ]
    );
    #[cfg(feature = "stvd-emd")]
    add_functions!(m, [stvd_emd::stvd_emd]);
    Ok(())
}

fn add_preprocessing(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<filter_traj_py::PyFilterConfig>()?;
    m.add_class::<outliers_traj_py::PyOutlierConfig>()?;
    m.add_class::<simplify_traj_py::PySimplifyConfig>()?;
    m.add_class::<segment_traj_py::PySegmentConfig>()?;
    add_functions!(
        m,
        [
            filter_traj_py::filter_trajectory,
            filter_traj_py::filter_trajectory_presorted,
            filter_traj_py::filter_trajectory_indexed,
            outliers_traj_py::outlier_trajectory_presorted,
            outliers_traj_py::outlier_trajectory_indexed,
            compress_traj_py::compress_trajectory_batch,
            compress_traj_py::compress_trajectory_representatives_presorted,
            compress_traj_py::compress_trajectory_representatives_indexed,
            simplify_traj_py::simplify_trajectory_presorted,
            simplify_traj_py::simplify_trajectory_indexed,
            segment_traj_py::segment_trajectory_presorted,
            segment_traj_py::segment_trajectory_indexed,
            stay_locations_py::detect_stay_locations_batch_presorted,
            stay_locations_py::detect_stay_locations_batch_indexed,
            expand_trajectory_py::expand_5min_trajectory_batch_indexed,
            expand_trajectory_py::expand_5min_trajectory_with_imputation_batch_indexed,
            trajectory_od_py::od_edge_counts_presorted,
            cdr::cdr_approx_travel_minutes,
            cdr::cdr_visitation_stays,
            cdr::cdr_trip_indices,
            h3_py::latlng_to_h3_numpy,
            h3_py::latlng_to_h3_arrow,
            h3_py::latlng_to_h3_centered_arrow,
            h3_py::h3_to_latlng_arrow,
            h3_py::h3_polygons_to_cells,
            h3_py::h3_cells_to_boundaries,
            h3_cluster_py::h3_cluster_labels_arrow,
            clustering::cluster_kmeans,
            clustering::cluster_standardized_kmeans_arrow,
            clustering::cluster_gmm,
        ]
    );
    Ok(())
}

/// Operations on whole trajectories.
fn add_trajectory(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<interpolate_py::PyInterpolationConfig>()?;
    m.add_class::<distance_py::PyDistanceConfig>()?;
    m.add_class::<smooth_py::PySmoothConfig>()?;
    add_functions!(
        m,
        [
            interpolate_py::interpolate_trajectory_indexed,
            interpolate_py::interpolate_trajectory_presorted,
            interpolate_at_py::interpolate_at_indexed,
            interpolate_at_py::interpolate_at_presorted,
            distance_py::trajectory_distance,
            smooth_py::smooth_trajectory_indexed,
            smooth_py::smooth_trajectory_presorted,
            shape_cluster_py::trajectory_shape_signatures,
            shape_cluster_py::cluster_trajectory_shape_signatures,
        ]
    );
    Ok(())
}

fn add_models(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<next_location_py::PyNextLocationModels>()?;
    add_functions!(
        m,
        [
            od::model_gravity_matrix_numpy,
            od::model_gravity_od_row_numpy,
            od::model_gravity_flows_arrow,
            radiation::model_radiation_probabilities,
            radiation::model_radiation_flows_arrow,
            radiation::model_radiation_sample_flows_arrow,
            epr::model_epr_simulate_agents_arrow,
            social_graph::model_social_graph_edges_to_csr,
            social_graph::model_social_graph_random_geometric,
            social_graph::model_social_graph_edges_to_csr_arrow,
            social_graph::model_social_graph_random_geometric_arrow,
            markov_diary::markov_diary_update_chain,
            markov_diary::markov_diary_normalize,
            markov_diary::markov_diary_build_cdf,
            markov_diary::markov_diary_fit_from_arrays,
            markov_diary::markov_diary_fit_from_arrow,
            markov_diary::markov_diary_batch_generate,
            markov_diary::markov_diary_batch_generate_arrow,
            markov_diary::markov_diary_generate,
            geosim::model_geosim_simulate_agents,
            geosim::model_geosim_simulate_agents_arrow,
            sts_epr::model_sts_epr_simulate_agents,
            sts_epr::model_sts_epr_simulate_agents_arrow,
            ditras::model_ditras_simulate_agents_arrow,
        ]
    );
    Ok(())
}

/// Road networks, social networks, hierarchy, event integration and privacy.
fn add_networks_and_others(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<road_graph_py::RoadNetworkHandle>()?;
    m.add_class::<privacy::PyPrivacyRiskResult>()?;
    add_functions!(
        m,
        [
            road_graph_py::nearest_nodes_arrow,
            map_match_py::match_trajectories,
            co_presence_network::recast_local_clustering_coefficients_py,
            co_presence_network::recast_topological_overlaps_py,
            co_presence_network::recast_expected_degree_graph_py,
            co_presence_network::recast_aggregate_event_graphs_py,
            co_presence_network::recast_event_graphs_py,
            co_presence_network::recast_classify_py,
            co_presence_network::recast_rnd_py,
            co_presence_network::recast_t_rnd_py,
            co_presence_network::recast_validate_py,
            hierarchy_py::tripleg_lengths_attributed,
            hierarchy_py::trips_from_timeline,
            hierarchy_py::tours_from_trips,
            events_py::nearest_event_within_window_arrow,
            privacy::privacy_assess_risk,
            haversine_py::haversine_km,
            haversine_py::haversine_m_batch,
        ]
    );
    Ok(())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_individual_measures(m)?;
    add_collective_measures(m)?;
    add_preprocessing(m)?;
    add_trajectory(m)?;
    add_models(m)?;
    add_networks_and_others(m)
}
