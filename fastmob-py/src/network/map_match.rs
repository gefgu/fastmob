//! Hidden Markov map matching of GPS fixes onto directed, straight road segments.
//!
//! 1. Each fix gets candidate segments: the nearest ones within a radius (the states).
//! 2. A state scores high when the fix is close to its segment.
//! 3. Moving between two states costs the length of the route between them.
//! 4. Viterbi picks the best chain of states. A time gap or an impossible move starts a new chain.

use fastmob_core::network::road_graph::RoadGraph;
use fastmob_core::network::segment_search::{SegmentIndex, project_onto_segment};
use rayon::prelude::*;

/// Score margin of a state that has no rival: large enough for the match score to be 1 to within 3e-9.
const UNRIVALLED_MARGIN: f64 = 20.0;
/// Fewer fixes than this are not worth splitting between threads.
const MIN_FIXES_PER_TASK: usize = 16;
/// Fewer fixes than this are compared with every segment: indexing them would cost more.
const MIN_FIXES_TO_INDEX: usize = 16;

/// One directed road segment, taken as a straight line between its end nodes.
pub struct Segment {
    pub from: usize,
    pub to: usize,
    pub from_lat: f64,
    pub from_lng: f64,
    pub to_lat: f64,
    pub to_lng: f64,
    pub length_m: f64,
}

/// One GPS fix. A missing coordinate is NaN; a missing time is `None`.
pub struct Fix {
    pub lat: f64,
    pub lng: f64,
    pub time_s: Option<f64>,
}

pub struct MatchSettings {
    pub candidate_radius_m: f64,
    pub max_candidates: usize,
    pub gps_sigma_m: f64,
    pub gap_seconds: f64,
    pub max_speed_mps: f64,
}

/// The projection of a fix onto a segment.
#[derive(Clone, Copy)]
pub struct Candidate {
    pub from: usize,
    pub to: usize,
    /// Position along the segment, 0 at `from` and 1 at `to`.
    pub fraction: f64,
    pub lat: f64,
    pub lng: f64,
    pub distance_m: f64,
    length_m: f64,
    /// Log-likelihood (up to a constant) of seeing the fix from this point.
    emission: f64,
}

/// The state chosen for one fix.
#[derive(Clone, Copy)]
pub struct Match {
    pub candidate: Candidate,
    /// True for the first fix of a chain.
    pub sequence_start: bool,
    /// Logistic of the score margin between the two best states of the fix, from 0.5 to 1.
    pub score: f64,
}

/// The candidates of one fix in a chain, with the best score of reaching each of them.
struct Layer {
    row: usize,
    candidates: Vec<Candidate>,
    scores: Vec<f64>,
    /// For each candidate, the index of the state before it on its best path.
    previous: Vec<usize>,
}

impl Layer {
    fn starting(row: usize, candidates: Vec<Candidate>) -> Self {
        let scores = candidates.iter().map(|c| c.emission).collect();
        let previous = vec![usize::MAX; candidates.len()];
        Self {
            row,
            candidates,
            scores,
            previous,
        }
    }
}

/// The straight line of a segment, as `[from_lat, from_lng, to_lat, to_lng]`.
fn line(segment: &Segment) -> [f64; 4] {
    [
        segment.from_lat,
        segment.from_lng,
        segment.to_lat,
        segment.to_lng,
    ]
}

/// Project a fix onto a segment.
fn project(segment: &Segment, fix: &Fix, gps_sigma_m: f64) -> Candidate {
    let (fraction, distance_m) = project_onto_segment(&line(segment), fix.lat, fix.lng);
    let sigmas = distance_m / gps_sigma_m;
    Candidate {
        from: segment.from,
        to: segment.to,
        fraction,
        lat: segment.from_lat + fraction * (segment.to_lat - segment.from_lat),
        lng: segment.from_lng + fraction * (segment.to_lng - segment.from_lng),
        distance_m,
        length_m: segment.length_m,
        emission: -(sigmas * sigmas) / 2.0,
    }
}

/// The nearest segments within the search radius, nearest first. A fix with a NaN coordinate has none.
///
/// `index`, when given, narrows the segments to measure; `found` is scratch space for it.
fn candidates(
    segments: &[Segment],
    index: Option<&SegmentIndex>,
    found: &mut Vec<usize>,
    fix: &Fix,
    settings: &MatchSettings,
) -> Vec<Candidate> {
    let within = |segment: &Segment| {
        let candidate = project(segment, fix, settings.gps_sigma_m);
        (candidate.distance_m <= settings.candidate_radius_m).then_some(candidate)
    };
    let mut near: Vec<Candidate> = match index {
        Some(index) => {
            index.candidates(fix.lat, fix.lng, found);
            found
                .iter()
                .filter_map(|&number| within(&segments[number]))
                .collect()
        }
        None => segments.iter().filter_map(within).collect(),
    };
    near.sort_by(|a, b| {
        a.distance_m
            .total_cmp(&b.distance_m)
            .then(a.from.cmp(&b.from))
            .then(a.to.cmp(&b.to))
    });
    near.truncate(settings.max_candidates);
    near.shrink_to_fit();
    near
}

/// Extend a chain by one fix, or return `None` when no candidate of the fix can be reached.
fn advance(
    last: &Layer,
    row: usize,
    current: &[Candidate],
    elapsed_s: f64,
    settings: &MatchSettings,
    route_length_m: &mut impl FnMut(usize, usize) -> Option<f64>,
) -> Option<Layer> {
    // A NaN elapsed time stays NaN, which lets every speed pass.
    let seconds = if 1.0 > elapsed_s { 1.0 } else { elapsed_s };
    let mut scores = Vec::with_capacity(current.len());
    let mut previous = Vec::with_capacity(current.len());
    for right in current {
        let (mut best_score, mut best_left) = (f64::NEG_INFINITY, usize::MAX);
        for (index, left) in last.candidates.iter().enumerate() {
            let Some(between_m) = route_length_m(left.to, right.from) else {
                continue;
            };
            // The rest of the left segment, the route, then the start of the right segment.
            let route_m =
                between_m + (1.0 - left.fraction) * left.length_m + right.fraction * right.length_m;
            if route_m / seconds > settings.max_speed_mps {
                continue;
            }
            let score = last.scores[index] + right.emission - route_m / 1000.0;
            if score > best_score {
                (best_score, best_left) = (score, index);
            }
        }
        scores.push(best_score);
        previous.push(best_left);
    }
    if scores.iter().all(|&score| score == f64::NEG_INFINITY) {
        return None;
    }
    Some(Layer {
        row,
        candidates: current.to_vec(),
        scores,
        previous,
    })
}

/// Walk a finished chain backwards from its best end state, record its matches and empty it.
fn close_chain(chain: &mut Vec<Layer>, matches: &mut Vec<(usize, Match)>) {
    let Some(last) = chain.last() else {
        return;
    };
    // The first of the highest scores.
    let mut state = (1..last.scores.len()).fold(0, |best, index| {
        if last.scores[index] > last.scores[best] {
            index
        } else {
            best
        }
    });
    for (depth, layer) in chain.iter().enumerate().rev() {
        let mut ranked = layer.scores.clone();
        ranked.sort_by(|a, b| b.total_cmp(a));
        let margin = match ranked[..] {
            [best, second, ..] => best - second,
            _ => UNRIVALLED_MARGIN,
        };
        matches.push((
            layer.row,
            Match {
                candidate: layer.candidates[state],
                sequence_start: depth == 0,
                score: 1.0 / (1.0 + (-margin).exp()),
            },
        ));
        state = layer.previous[state];
    }
    chain.clear();
}

/// Run Viterbi over the fixes of one user, in the order of `rows`.
fn match_user(
    rows: &[usize],
    fixes: &[Fix],
    candidates_per_row: Vec<Vec<Candidate>>,
    settings: &MatchSettings,
    route_length_m: &mut impl FnMut(usize, usize) -> Option<f64>,
    matches: &mut Vec<(usize, Match)>,
) {
    let mut chain: Vec<Layer> = Vec::new();
    let mut previous_time: Option<f64> = None;
    for (&row, current) in rows.iter().zip(candidates_per_row) {
        let time = fixes[row].time_s;
        if current.is_empty() {
            close_chain(&mut chain, matches);
        } else {
            let elapsed = match (previous_time, time) {
                (Some(before), Some(now)) => {
                    let restart = now <= before || now - before > settings.gap_seconds;
                    (!restart).then_some(now - before)
                }
                _ => None,
            };
            let next = match (chain.last(), elapsed) {
                (Some(last), Some(elapsed_s)) => {
                    advance(last, row, &current, elapsed_s, settings, route_length_m)
                }
                _ => None,
            };
            match next {
                Some(layer) => chain.push(layer),
                None => {
                    close_chain(&mut chain, matches);
                    chain.push(Layer::starting(row, current));
                }
            }
        }
        previous_time = time;
    }
    close_chain(&mut chain, matches);
}

/// Match every user's fixes, users in parallel.
///
/// User `u` owns `rows[ends[u - 1]..ends[u]]`, the row numbers of its fixes in the order to match them.
/// Returns one entry per fix, `None` for a fix with no candidate segment.
pub fn match_users(
    graph: &RoadGraph,
    segments: &[Segment],
    fixes: &[Fix],
    rows: &[usize],
    ends: &[usize],
    settings: &MatchSettings,
) -> Vec<Option<Match>> {
    let users: Vec<&[usize]> = ends
        .iter()
        .scan(0, |start, &end| {
            let user = &rows[*start..end];
            *start = end;
            Some(user)
        })
        .collect();
    let index = (fixes.len() >= MIN_FIXES_TO_INDEX)
        .then(|| {
            let lines: Vec<[f64; 4]> = segments.iter().map(line).collect();
            SegmentIndex::new(&lines, settings.candidate_radius_m)
        })
        .flatten();
    // A path calculator is as large as the graph, so it is shared by a chunk of users instead of rebuilt per route.
    let chunk_size = (users.len() / (rayon::current_num_threads() * 4)).max(1);
    let matches: Vec<(usize, Match)> = users
        .par_chunks(chunk_size)
        .flat_map_iter(|chunk| {
            let mut calculator = graph.new_calculator();
            let mut route_length_m = |from: usize, to: usize| {
                graph
                    .shortest_path(&mut calculator, from, to)
                    .map(|(_, nodes)| {
                        nodes
                            .windows(2)
                            .map(|edge| graph.edge_length_m(edge[0], edge[1]))
                            .sum::<f64>()
                    })
            };
            let mut matches = Vec::new();
            for &user_rows in chunk {
                // Finding candidates is the costly step, so it is also split within a user.
                let candidates_per_row = user_rows
                    .par_iter()
                    .with_min_len(MIN_FIXES_PER_TASK)
                    .map_init(Vec::new, |found, &row| {
                        candidates(segments, index.as_ref(), found, &fixes[row], settings)
                    })
                    .collect();
                match_user(
                    user_rows,
                    fixes,
                    candidates_per_row,
                    settings,
                    &mut route_length_m,
                    &mut matches,
                );
            }
            matches
        })
        .collect();

    let mut by_row = vec![None; fixes.len()];
    for (row, found) in matches {
        by_row[row] = Some(found);
    }
    by_row
}
