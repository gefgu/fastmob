//! Exact persistence using bitmaps for first appearances and counters for repeats.

use super::{Aggregate, Edge, SamplingDay, edge, profile, sample_ordered_edges, stream_seed};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Day(FxHashMap<u32, RoaringBitmap>);

impl Day {
    fn insert(&mut self, (u, v): Edge) {
        self.0.entry(u).or_default().insert(v);
    }
}

#[derive(Default)]
struct Row {
    // Targets without explicit counters have appeared exactly once.
    seen: RoaringBitmap,
    repeats: FxHashMap<u32, usize>,
}

impl Row {
    fn add(&mut self, targets: RoaringBitmap) {
        for target in &self.seen & &targets {
            *self.repeats.entry(target).or_insert(1) += 1;
        }
        self.seen |= targets;
    }
}

fn reduce(
    nodes: usize,
    steps: usize,
    mut make_days: impl FnMut(usize, usize) -> Vec<Day>,
) -> Aggregate {
    const DAYS_PER_BATCH: usize = 4;
    let width = nodes.div_ceil(rayon::current_num_threads() * 4).max(1);
    let mut rows: Vec<Row> = (0..nodes).map(|_| Row::default()).collect();
    let mut staging = Duration::ZERO;
    let mut counting = Duration::ZERO;
    for start in (0..steps).step_by(DAYS_PER_BATCH) {
        let clock = Instant::now();
        let days = make_days(start, (start + DAYS_PER_BATCH).min(steps));
        // Bound daily staging and give each source row a single writer.
        let mut shards: Vec<Vec<_>> = (0..nodes.div_ceil(width)).map(|_| Vec::new()).collect();
        for day in days {
            for (source, targets) in day.0 {
                let source = source as usize;
                shards[source / width].push((source % width, targets));
            }
        }
        staging += clock.elapsed();
        let clock = Instant::now();
        rows.par_chunks_mut(width)
            .zip(shards)
            .for_each(|(rows, shard)| {
                for (row, targets) in shard {
                    rows[row].add(targets);
                }
            });
        counting += clock.elapsed();
    }

    let clock = Instant::now();
    let distinct: usize = rows.iter().map(|row| row.seen.len() as usize).sum();
    if std::env::var_os("FASTMOB_RECAST_PROFILE").is_some() {
        let repeated: usize = rows.iter().map(|row| row.repeats.len()).sum();
        let extra: usize = rows
            .iter()
            .flat_map(|row| row.repeats.values())
            .map(|count| count - 1)
            .sum();
        eprintln!(
            "recast bitmap_staging seconds={:.6} edges={distinct}",
            staging.as_secs_f64()
        );
        eprintln!(
            "recast bitmap_count seconds={:.6} edges={distinct}",
            counting.as_secs_f64()
        );
        eprintln!(
            "recast persistence_counts once={} repeated={repeated} extra={extra}",
            distinct - repeated
        );
    }

    let denominator = steps.max(1) as f64;
    let mut from = Vec::with_capacity(distinct);
    let mut to = Vec::with_capacity(distinct);
    let mut persistence = Vec::with_capacity(distinct);
    for (source, row) in rows.into_iter().enumerate() {
        for target in row.seen {
            from.push(source as u32);
            to.push(target);
            let count = *row.repeats.get(&target).unwrap_or(&1);
            persistence.push((count as f64 / denominator) as f32);
        }
    }
    profile("bitmap_emit", clock, distinct);
    (from, to, persistence)
}

pub(super) fn observed_aggregate(nodes: usize, days: &[FxHashSet<Edge>]) -> Aggregate {
    reduce(nodes, days.len(), |start, end| {
        days[start..end]
            .par_iter()
            .map(|edges| {
                let mut day = Day::default();
                for &edge in edges {
                    day.insert(edge);
                }
                day
            })
            .collect()
    })
}

pub(super) fn null_aggregate(
    nodes: usize,
    sampling: &[SamplingDay],
    replica: usize,
    seed: u64,
) -> Aggregate {
    reduce(nodes, sampling.len(), |start, end| {
        (start..end)
            .into_par_iter()
            .map(|window| {
                let (order, degrees, sum) = &sampling[window];
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(stream_seed(seed, replica, window));
                let mut day = Day::default();
                sample_ordered_edges(order, degrees, *sum, &mut rng, |u, v| {
                    day.insert(edge(u, v))
                });
                day
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_counts_match_seeded_reference_across_batches() {
        let days: Vec<SamplingDay> = (0..10)
            .map(|day| {
                let degrees = if day % 3 == 0 {
                    vec![0.0; 4]
                } else {
                    vec![3.0, 2.0, 2.0, 1.0]
                };
                let sum = degrees.iter().sum::<f64>() as usize;
                (vec![0, 1, 2, 3], degrees, sum)
            })
            .collect();
        for replica in 0..3 {
            let mut counts = FxHashMap::default();
            for (window, (order, degrees, sum)) in days.iter().enumerate() {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(stream_seed(42, replica, window));
                sample_ordered_edges(order, degrees, *sum, &mut rng, |u, v| {
                    *counts.entry(edge(u, v)).or_insert(0) += 1;
                });
            }
            assert_eq!(
                null_aggregate(4, &days, replica, 42),
                super::super::aggregate_from_counts(counts, days.len())
            );
        }
    }

    #[test]
    fn counts_survive_empty_days_and_more_than_byte_range() {
        let mut days = vec![FxHashSet::default(); 257];
        for day in &mut days[1..] {
            day.insert((0, 1));
        }
        days[3].insert((0, 2));
        assert_eq!(observed_aggregate(3, &days), super::super::aggregate(&days));
    }
}
