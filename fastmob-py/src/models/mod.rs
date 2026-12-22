pub mod ditras;
pub mod epr;
pub mod geosim;
pub mod markov_diary;
pub mod next_location_py;
pub mod od;
pub mod radiation;
pub mod social_graph;
pub mod sts_epr;

use pyo3_arrow::PyArray as ArrowPyArray;

use crate::utils::{f64_results_into_arrow, i64_results_into_arrow};

/// `(agent_ids, latitudes, longitudes, timestamps)`: the points an agent simulation emits.
type AgentPoints = (ArrowPyArray, ArrowPyArray, ArrowPyArray, ArrowPyArray);

fn agent_points_into_arrow(
    agents: Vec<i64>,
    latitudes: Vec<f64>,
    longitudes: Vec<f64>,
    timestamps: Vec<i64>,
) -> AgentPoints {
    (
        i64_results_into_arrow(agents),
        f64_results_into_arrow(latitudes),
        f64_results_into_arrow(longitudes),
        i64_results_into_arrow(timestamps),
    )
}
