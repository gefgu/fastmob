use std::sync::atomic::{AtomicU64, Ordering};

use fearless_simd::{Level, Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::sync::OnceLock;

pub type IndexRanges = Vec<(u64, u64)>;
pub type OrderedIndexRanges = (Vec<u64>, IndexRanges);

/// Value the PyO3 binding substitutes for a null timestamp before handing the
/// buffer to these kernels. It is the smallest `i64`, so it sorts before every
/// real timestamp -- but it is excluded from the range/divisor analysis below,
/// since a single null would otherwise force the packed-key span to the full
/// `i64` width.
const NULL_TIMESTAMP: i64 = i64::MIN;

/// Group length at or above which a single group's sort is itself parallelized.
///
/// Without this, a column where one group holds most of the rows (a single
/// heavy user, a default/unknown uid bucket) degenerates to one thread doing
/// nearly all the work while the rest idle -- the parallel iterator below
/// splits by *group count*, which says nothing about where the rows are.
const PARALLEL_GROUP_LEN: usize = 1 << 16;

/// Group length at or below which insertion sort beats pdqsort's setup cost.
/// Grouped trajectory data is overwhelmingly made of short per-user runs, so
/// this is the common case, not the corner case.
const INSERTION_SORT_LEN: usize = 24;

/// Group count above which ordering the per-group slices longest-first is
/// skipped. The ordering helps rayon schedule a few uneven groups, but it is
/// itself a sort over the group list -- at 500k groups it cost more than the
/// scheduling it bought.
const MAX_GROUPS_TO_ORDER_BY_LENGTH: usize = 1 << 13;

/// Rough cap on the per-chunk histogram tables used by the parallel scatter.
/// They are `chunks * num_groups * 4` bytes, so a column with very many groups
/// gets fewer chunks rather than an unbounded allocation.
const SCATTER_HISTOGRAM_BUDGET: usize = 64 << 20;

/// Minimum rows per scatter chunk; below this the histogram bookkeeping costs
/// more than the parallelism returns.
const MIN_SCATTER_CHUNK: usize = 1 << 14;

/// Exact divisors worth testing, coarsest first -- the unit conversions between
/// Arrow's second/milli/micro/nanosecond timestamp types. See [`TimeKeyPlan`].
const CANDIDATE_DIVISORS: [i64; 4] = [1_000_000_000, 1_000_000, 1_000, 1];

pub fn split_ordered_index_ranges((indices, ranges): OrderedIndexRanges) -> (Vec<u64>, Vec<u64>) {
    (indices, ranges.into_iter().map(|(_, end)| end).collect())
}

/// Start/end offsets of each maximal run of equal values.
///
/// Generic over the element type so a caller can find the run structure of a
/// uid column directly, without dense-coding it first: `pyarrow`'s
/// `run_end_encode` answers the same question but measured ~15ms per 4M rows
/// against well under 1ms here.
pub fn run_boundaries<T: PartialEq + Sync>(values: &[T]) -> (Vec<u64>, Vec<u64>) {
    let n = values.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let boundaries: Vec<u64> = values
        .par_windows(2)
        .enumerate()
        .filter_map(|(idx, window)| (window[0] != window[1]).then_some((idx + 1) as u64))
        .collect();

    let mut starts = Vec::with_capacity(boundaries.len() + 1);
    starts.push(0);
    starts.extend_from_slice(&boundaries);

    let mut ends = boundaries;
    ends.push(n as u64);
    (starts, ends)
}

/// SIMD capability level, detected once: `Level::new` probes the CPU, which is
/// far too slow to repeat on every call.
static SIMD_LEVEL: OnceLock<Level> = OnceLock::new();

/// Rows per rayon task in `run_boundaries_i64`. Large enough that the per-task
/// result vector and dispatch cost vanish, small enough to spread 4M rows across
/// every core.
const SIMD_SCAN_CHUNK: usize = 1 << 16;

/// Push every position `j` in `[lo, hi)` where `values[j - 1] != values[j]`.
/// Requires `lo >= 1`.
///
/// Compares a block of adjacent pairs at once and only drops to a scalar scan
/// for blocks that contain a change, which are rare (about one per user).
#[simd]
fn chunk_boundaries<S: Simd>(simd: S, values: &[i64], lo: usize, hi: usize, out: &mut Vec<u64>) {
    let lanes = S::i64s::LEN;
    let mut j = lo;
    while j + lanes <= hi {
        let previous = S::i64s::from_slice(simd, &values[j - 1..j - 1 + lanes]);
        let current = S::i64s::from_slice(simd, &values[j..j + lanes]);
        if previous.simd_ne(current).any_true() {
            for k in j..j + lanes {
                if values[k - 1] != values[k] {
                    out.push(k as u64);
                }
            }
        }
        j += lanes;
    }
    for k in j..hi {
        if values[k - 1] != values[k] {
            out.push(k as u64);
        }
    }
}

/// SIMD variant of `run_boundaries` for `i64` columns; same output.
pub fn run_boundaries_i64(values: &[i64]) -> (Vec<u64>, Vec<u64>) {
    let n = values.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let level = *SIMD_LEVEL.get_or_init(Level::new);
    let chunks: Vec<Vec<u64>> = (0..n.div_ceil(SIMD_SCAN_CHUNK))
        .into_par_iter()
        .map(|chunk| {
            // Position 0 is never a boundary: it has no predecessor.
            let lo = (chunk * SIMD_SCAN_CHUNK).max(1);
            let hi = ((chunk + 1) * SIMD_SCAN_CHUNK).min(n);
            let mut boundaries = Vec::new();
            if lo < hi {
                dispatch!(level, simd => chunk_boundaries(simd, values, lo, hi, &mut boundaries));
            }
            boundaries
        })
        .collect();

    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut starts = Vec::with_capacity(total + 1);
    starts.push(0);
    for chunk in &chunks {
        starts.extend_from_slice(chunk);
    }
    let mut ends = starts[1..].to_vec();
    ends.push(n as u64);
    (starts, ends)
}

/// True when `values` is grouped: no value leads two runs. `starts` are the run
/// starts from `run_boundaries`. Exits at the first repeated leading value.
pub fn runs_are_grouped<T: std::hash::Hash + Eq>(values: &[T], starts: &[u64]) -> bool {
    let mut seen = FxHashSet::with_capacity_and_hasher(starts.len(), Default::default());
    starts
        .iter()
        .all(|&start| seen.insert(&values[start as usize]))
}

pub fn presorted_ranges_for_u32_codes(codes: &[u32]) -> (Vec<u64>, Vec<u64>) {
    run_boundaries(codes)
}

/// Row count below which validation stays on one thread: the rayon dispatch
/// costs more than it saves until roughly this size.
const VALIDATE_SEQUENTIAL_BELOW: usize = 1 << 15;

/// Smallest validation chunk. Below this the per-chunk summary bookkeeping
/// starts to show against the few rows it covers.
const VALIDATE_MIN_CHUNK: usize = 1 << 13;

/// Chunks handed to rayon per thread. Oversubscribing this way keeps the
/// schedule's tail short without making the chunks so small that the reduce
/// tree dominates; between 8 and 64 the difference measured as noise, so this
/// is the middle of a flat region rather than a sharp optimum.
const VALIDATE_CHUNKS_PER_THREAD: usize = 16;

/// Half-open row range covered by chunk `index`. Row 0 has no predecessor, so
/// every chunk's scan starts at 1 at the earliest.
#[inline]
fn validate_chunk_bounds(n: usize, chunk: usize, index: usize) -> (usize, usize) {
    ((index * chunk).max(1), ((index + 1) * chunk).min(n))
}

/// Are timestamps non-decreasing across the whole column?
///
/// The no-uid-column case: every row belongs to one individual, so there is no
/// grouping to establish and time order is all that is left to check.
pub fn validate_non_decreasing_timestamps(timestamps: &[i64]) -> bool {
    let n = timestamps.len();
    if n < 2 {
        return true;
    }
    if n < VALIDATE_SEQUENTIAL_BELOW {
        return non_decreasing(timestamps, 1, n);
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk = (n / (threads * VALIDATE_CHUNKS_PER_THREAD).max(1)).max(VALIDATE_MIN_CHUNK);
    (0..n.div_ceil(chunk)).into_par_iter().all(|index| {
        let (from, to) = validate_chunk_bounds(n, chunk, index);
        non_decreasing(timestamps, from, to)
    })
}

/// Are timestamps non-decreasing inside every run delimited by `ends`?
///
/// Pairs that straddle a run boundary are unconstrained -- a new user may start
/// at any time. `ends` comes from [`run_boundaries`] over the uid column, so
/// establishing this needs no dense-coded uid codes.
pub fn validate_non_decreasing_within_ends(timestamps: &[i64], ends: &[u64]) -> bool {
    let n = timestamps.len();
    if ends.last().is_some_and(|&last| last as usize > n) {
        return false;
    }
    ends.par_iter().enumerate().all(|(position, &end)| {
        let start = if position == 0 {
            0
        } else {
            ends[position - 1] as usize
        };
        let end = end as usize;
        start >= end || non_decreasing(timestamps, start + 1, end)
    })
}

/// Branchless, so it vectorizes to an OR-reduction of compares.
#[inline]
fn non_decreasing(timestamps: &[i64], from: usize, to: usize) -> bool {
    if from >= to {
        return true;
    }
    let (previous, next) = (&timestamps[from - 1..to - 1], &timestamps[from..to]);
    let mut bad = 0u8;
    for (&a, &b) in previous.iter().zip(next) {
        bad |= (b < a) as u8;
    }
    bad == 0
}

// ---------------------------------------------------------------------------
// Timestamp key planning
// ---------------------------------------------------------------------------

/// Smallest/largest non-null timestamp, and whether any null is present.
#[derive(Clone, Copy, Debug)]
struct TimeRange {
    min: i64,
    max: i64,
    has_null: bool,
}

impl TimeRange {
    fn empty() -> Self {
        Self {
            min: i64::MAX,
            max: i64::MIN,
            has_null: false,
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            has_null: self.has_null || other.has_null,
        }
    }

    fn is_empty(&self) -> bool {
        self.min > self.max
    }
}

/// Branchless min/max so the scan stays vectorizable.
///
/// Deliberately *not* fused with the divisibility test below: integer division
/// by a constant does not vectorize, so folding it in here would slow the
/// common case (a span needing no scaling at all) to serve the uncommon one.
fn scan_time_range(timestamps: &[i64]) -> TimeRange {
    timestamps
        .par_chunks(1 << 14)
        .map(|chunk| {
            let mut range = TimeRange::empty();
            for &value in chunk {
                let is_null = value == NULL_TIMESTAMP;
                range.has_null |= is_null;
                // A null is `i64::MIN`, so it can never win `max`; for `min` it
                // is replaced by `i64::MAX` to keep it out of the range.
                let for_min = if is_null { i64::MAX } else { value };
                range.min = range.min.min(for_min);
                range.max = range.max.max(value);
            }
            range
        })
        .reduce(TimeRange::empty, TimeRange::merge)
}

/// Is every non-null timestamp an exact multiple of `divisor`?
fn all_divisible_by(timestamps: &[i64], divisor: i64) -> bool {
    timestamps.par_chunks(1 << 14).all(|chunk| {
        chunk
            .iter()
            .all(|&value| value == NULL_TIMESTAMP || value % divisor == 0)
    })
}

/// How to turn a timestamp plus its row index into a single sortable `u64`.
///
/// The point is to remove the indirection from the comparator. Sorting row
/// indices with a `timestamps[index]` lookup makes every one of the ~`n log n`
/// comparisons a random read into a buffer far larger than cache; packing key
/// and payload into one word makes the sort read purely sequential memory, and
/// the timestamp buffer is touched exactly once, sequentially, while the keys
/// are built.
///
/// Layout is `(scaled_offset << idx_bits) | row_index`, so the low bits break
/// ties by row index -- reproducing the previous comparator's
/// `.then(left.cmp(&right))` with no explicit tiebreak.
///
/// `idx_bits` is sized to the actual row count rather than fixed at 32: at 4.7M
/// rows only 23 bits are needed for the index, leaving 41 for the timestamp
/// instead of 32.
///
/// `divisor` is the coarsest unit conversion that divides every timestamp
/// exactly. Arrow reports the *declared* unit, which is routinely finer than
/// the data's real resolution -- pandas hands over `timestamp[us]` (or `[ns]`)
/// even when every value is a whole second. Dividing by an exact common divisor
/// is an order isomorphism, so it is free in correctness terms, and it is what
/// lets the key fit for such columns: Brightkite spans ~2.6 years, which is
/// 2^46 microseconds (too wide) but only 2^26 seconds (comfortable).
#[derive(Clone, Copy, Debug)]
struct TimeKeyPlan {
    base: i64,
    idx_bits: u32,
    /// `1` when a null is present, reserving scaled offset `0` for null rows so
    /// they still sort first; `0` otherwise.
    null_offset: u64,
}

impl TimeKeyPlan {
    #[inline(always)]
    fn pack<const DIVISOR: u64>(&self, timestamp: i64, row: usize) -> u64 {
        let offset = if timestamp == NULL_TIMESTAMP {
            0
        } else {
            // Exact: `base` is the minimum non-null timestamp and the span was
            // verified to fit. `wrapping_sub` keeps this at native width rather
            // than widening to i128 per row.
            timestamp.wrapping_sub(self.base) as u64 / DIVISOR + self.null_offset
        };
        (offset << self.idx_bits) | row as u64
    }
}

/// Bits needed to hold every row index in `0..n`.
fn index_bits(n: usize) -> u32 {
    u64::BITS - (n as u64).saturating_sub(1).leading_zeros()
}

/// Build a packing plan, or `None` when no `u64` layout can represent this
/// column. Callers then fall back to sorting row indices through the timestamp
/// buffer, which is what this module did unconditionally before.
fn plan_time_keys(timestamps: &[i64], n: usize) -> Option<(TimeKeyPlan, u64)> {
    let idx_bits = index_bits(n);
    if idx_bits >= u64::BITS {
        return None;
    }
    // A single row needs no index bits at all, leaving the offset all 64 -- a
    // bound no `u64` can hold, and a shift that is undefined rather than merely
    // large. Saturating is exact here: nothing can exceed a 64-bit limit.
    let offset_limit = 1u64.checked_shl(u64::BITS - idx_bits).unwrap_or(u64::MAX);

    let range = scan_time_range(timestamps);
    if range.is_empty() {
        // Every row is null: offsets all collapse to 0, only the index matters.
        return Some((
            TimeKeyPlan {
                base: 0,
                idx_bits,
                null_offset: 0,
            },
            1,
        ));
    }
    let null_offset = u64::from(range.has_null);
    let span = (range.max as i128 - range.min as i128) as u64;

    for &divisor in &CANDIDATE_DIVISORS {
        if (span / divisor as u64) + null_offset >= offset_limit {
            continue;
        }
        // Testing only the coarsest divisor that fits is sufficient: a coarser
        // one dividing the data implies this one does too.
        if divisor == 1 || all_divisible_by(timestamps, divisor) {
            return Some((
                TimeKeyPlan {
                    base: range.min,
                    idx_bits,
                    null_offset,
                },
                divisor as u64,
            ));
        }
    }
    None
}

/// Dispatch on the divisor so the division inside the packing loop is by a
/// compile-time constant (a multiply-high), not a runtime `idiv`.
macro_rules! with_divisor {
    ($divisor:expr, |$name:ident| $body:expr) => {
        match $divisor {
            1_000_000_000 => {
                const $name: u64 = 1_000_000_000;
                $body
            }
            1_000_000 => {
                const $name: u64 = 1_000_000;
                $body
            }
            1_000 => {
                const $name: u64 = 1_000;
                $body
            }
            _ => {
                const $name: u64 = 1;
                $body
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Grouping and the parallel scatter
// ---------------------------------------------------------------------------

/// Reinterpret a zeroed `Vec<u64>` as atomics so the scatter below can write
/// disjoint, data-dependent slots from many threads without raw pointers.
/// Every slot is written exactly once, so `Relaxed` stores suffice and compile
/// to plain stores.
fn zeroed_atomic_u64(len: usize) -> Vec<AtomicU64> {
    let zeros = vec![0u64; len];
    let (pointer, length, capacity) = {
        let mut zeros = std::mem::ManuallyDrop::new(zeros);
        (zeros.as_mut_ptr(), zeros.len(), zeros.capacity())
    };
    // SAFETY: `AtomicU64` has the same size and alignment as `u64` -- the
    // guarantee `AtomicU64::from_mut_slice` rests on -- so the allocation stays
    // valid to use and to free through the new element type.
    unsafe { Vec::from_raw_parts(pointer.cast::<AtomicU64>(), length, capacity) }
}

fn atomics_into_u64(values: Vec<AtomicU64>) -> Vec<u64> {
    let (pointer, length, capacity) = {
        let mut values = std::mem::ManuallyDrop::new(values);
        (values.as_mut_ptr(), values.len(), values.capacity())
    };
    // SAFETY: inverse of `zeroed_atomic_u64` -- same size, alignment and
    // allocation, and every thread that wrote to it has been joined.
    unsafe { Vec::from_raw_parts(pointer.cast::<u64>(), length, capacity) }
}

fn scatter_chunk_len(n: usize, num_groups: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let by_budget = (SCATTER_HISTOGRAM_BUDGET / (num_groups.max(1) * size_of::<u32>())).max(1);
    // The histogram bookkeeping is `chunks * num_groups` work regardless of how
    // few rows each group holds, so a column with very many tiny groups must
    // use fewer chunks or the prefix-sum passes cost more than the parallel
    // scatter saves. Capping at `n / num_groups` keeps that bookkeeping at or
    // below one pass over the rows.
    let by_bookkeeping = (n / num_groups.max(1)).max(1);
    let chunks = threads.min(by_budget).min(by_bookkeeping).max(1);
    n.div_ceil(chunks).max(MIN_SCATTER_CHUNK)
}

/// Group `0..n` by `codes`, placing `value_at(row)` in each row's slot so that
/// every group's values end up contiguous and in ascending row order.
///
/// The scatter used to be one sequential loop, and it measured as the dominant
/// cost of the whole kernel (29.8ms of a 45ms Brightkite call) -- unsurprising,
/// since it is `n` random writes across a buffer far larger than cache with
/// nothing to overlap them against.
///
/// Parallelizing it needs each thread to own disjoint destination slots, which
/// is what the per-chunk histogram buys: counting each chunk's rows per group
/// first gives every (chunk, group) pair its own reserved sub-range, so no two
/// threads ever target the same slot and the writes need no synchronization.
/// The histogram also replaces the sequential counting pass the previous
/// version already needed to build `ranges`, so this adds no pass over `codes`.
fn scatter_by_group<F>(
    codes: &[u32],
    num_groups: usize,
    value_at: F,
) -> Result<(Vec<u64>, IndexRanges), String>
where
    F: Fn(usize) -> u64 + Sync,
{
    let n = codes.len();

    // Validate once, up front, so the hot loops below can index unchecked-ish
    // and so an out-of-range code cannot panic inside a rayon worker.
    if let Some(&highest) = codes.par_iter().max()
        && highest as usize >= num_groups
    {
        return Err("uid code must be less than num_groups".to_string());
    }

    let chunk_len = scatter_chunk_len(n, num_groups);
    let mut histograms: Vec<Vec<u32>> = codes
        .par_chunks(chunk_len)
        .map(|chunk| {
            let mut counts = vec![0u32; num_groups];
            for &code in chunk {
                counts[code as usize] += 1;
            }
            counts
        })
        .collect();

    // Turn per-chunk counts into per-chunk write cursors: for each group, an
    // exclusive prefix sum across chunks. Looping chunk-outer/group-inner keeps
    // both `counts` and `running` sequential in memory.
    let mut running = vec![0u32; num_groups];
    for counts in histograms.iter_mut() {
        for (group, count) in counts.iter_mut().enumerate() {
            let offset = running[group];
            running[group] = offset + *count;
            *count = offset;
        }
    }

    let mut ranges = Vec::with_capacity(num_groups);
    let mut starts = vec![0u32; num_groups];
    let mut current = 0u32;
    for (group, &total) in running.iter().enumerate() {
        starts[group] = current;
        if total != 0 {
            ranges.push((current as u64, (current + total) as u64));
            current += total;
        }
    }
    for counts in histograms.iter_mut() {
        for (group, cursor) in counts.iter_mut().enumerate() {
            *cursor += starts[group];
        }
    }

    let slots = zeroed_atomic_u64(n);
    codes
        .par_chunks(chunk_len)
        .zip(histograms.par_iter_mut())
        .enumerate()
        .for_each(|(chunk_index, (chunk, cursors))| {
            let base = chunk_index * chunk_len;
            for (offset, &code) in chunk.iter().enumerate() {
                let row = base + offset;
                let cursor = &mut cursors[code as usize];
                slots[*cursor as usize].store(value_at(row), Ordering::Relaxed);
                *cursor += 1;
            }
        });

    Ok((atomics_into_u64(slots), ranges))
}

// ---------------------------------------------------------------------------
// Per-group sorting
// ---------------------------------------------------------------------------

/// Split `buf` into one mutable slice per range. `ranges` is contiguous and
/// ascending by construction, so repeated `split_at_mut` covers it exactly --
/// no raw pointers needed.
fn split_groups<'a>(buf: &'a mut [u64], ranges: &[(u64, u64)]) -> Vec<&'a mut [u64]> {
    let mut groups = Vec::with_capacity(ranges.len());
    let mut rest = buf;
    let mut consumed = 0u64;
    for &(start, end) in ranges {
        let tail = std::mem::take(&mut rest);
        let (_, tail) = tail.split_at_mut((start - consumed) as usize);
        let (group, tail) = tail.split_at_mut((end - start) as usize);
        groups.push(group);
        rest = tail;
        consumed = end;
    }
    groups
}

fn sort_group_packed(group: &mut [u64], _solo: bool) {
    // Trajectory data very often arrives already in time order, in which case
    // every group is sorted and this collapses to a linear scan.
    if group.len() <= 1 || group.is_sorted() {
        return;
    }
    if group.len() <= INSERTION_SORT_LEN {
        for position in 1..group.len() {
            let value = group[position];
            let mut hole = position;
            while hole > 0 && group[hole - 1] > value {
                group[hole] = group[hole - 1];
                hole -= 1;
            }
            group[hole] = value;
        }
    } else if group.len() >= PARALLEL_GROUP_LEN {
        group.par_sort_unstable();
    } else {
        group.sort_unstable();
    }
}

/// Fallback ordering for columns whose timestamps cannot be packed: sort row
/// indices through the timestamp buffer, as this module always did.
///
/// `solo` means this group is the entire workload, which decides how to sort a
/// large one. Measured on a 4M-row column: when it is the only group, rayon's
/// stable `par_sort_by` beats `par_sort_unstable_by` (52ms vs 69ms) because a
/// merge sort's predictable access pattern tolerates the comparator's random
/// reads better than pdqsort's random partitioning. But when several large
/// groups sort concurrently, the stable sort's per-sort `O(len)` scratch buffer
/// turns into real allocation and memory pressure, and it loses badly instead
/// (60ms vs 28ms on eight 500k-row groups). Hence the split rather than one
/// blanket choice.
fn sort_group_indirect(group: &mut [u64], timestamps: &[i64], solo: bool) {
    let compare = |&left: &u64, &right: &u64| {
        timestamps[left as usize]
            .cmp(&timestamps[right as usize])
            .then(left.cmp(&right))
    };
    if group.len() <= 1 {
        return;
    }
    if group.len() < PARALLEL_GROUP_LEN {
        group.sort_unstable_by(compare);
    } else if solo {
        group.par_sort_by(compare);
    } else {
        group.par_sort_unstable_by(compare);
    }
}

fn sort_all_groups<F>(buf: &mut [u64], ranges: &[(u64, u64)], sort_one: F)
where
    F: Fn(&mut [u64], bool) + Sync + Send,
{
    let mut groups = split_groups(buf, ranges);
    // Whether a single group is the whole workload -- see `sort_group_indirect`.
    let solo = groups.len() == 1;
    if groups.len() <= MAX_GROUPS_TO_ORDER_BY_LENGTH {
        // Longest first, so rayon starts the expensive groups before the cheap
        // ones and the schedule's tail is made of small tasks. Only worth doing
        // while the group list is short enough that ordering it is negligible.
        groups.sort_unstable_by_key(|group| std::cmp::Reverse(group.len()));
    }
    groups
        .par_iter_mut()
        .for_each(|group| sort_one(group, solo));
}

/// Strip the sort key, leaving the row indices the caller asked for. In place,
/// so the packed path never allocates a second `n`-sized buffer.
fn unpack_rows(keys: &mut [u64], idx_bits: u32) {
    if idx_bits >= u64::BITS {
        return;
    }
    let mask = (1u64 << idx_bits) - 1;
    keys.par_iter_mut().for_each(|key| *key &= mask);
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

pub fn time_ordered_indices_single_user(timestamps: &[i64]) -> OrderedIndexRanges {
    let n = timestamps.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let ranges = vec![(0u64, n as u64)];

    if let Some((plan, divisor)) = plan_time_keys(timestamps, n) {
        let mut keys: Vec<u64> = with_divisor!(divisor, |DIVISOR| timestamps
            .par_iter()
            .enumerate()
            .map(|(row, &timestamp)| plan.pack::<DIVISOR>(timestamp, row))
            .collect());
        sort_all_groups(&mut keys, &ranges, sort_group_packed);
        unpack_rows(&mut keys, plan.idx_bits);
        return (keys, ranges);
    }

    let mut indices: Vec<u64> = (0..n as u64).collect();
    sort_all_groups(&mut indices, &ranges, |group, solo| {
        sort_group_indirect(group, timestamps, solo)
    });
    (indices, ranges)
}

pub fn time_ordered_indices_for_u32_codes(
    codes: &[u32],
    timestamps: &[i64],
    num_groups: usize,
) -> Result<OrderedIndexRanges, String> {
    let n = codes.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if timestamps.len() != n {
        return Err(format!(
            "uid codes and timestamps must have the same length (got {n} and {})",
            timestamps.len()
        ));
    }
    if num_groups == 0 {
        return Err(
            "num_groups must be greater than zero when uid codes are not empty".to_string(),
        );
    }

    match plan_time_keys(timestamps, n) {
        Some((plan, divisor)) => {
            let (mut keys, ranges) = with_divisor!(divisor, |DIVISOR| scatter_by_group(
                codes,
                num_groups,
                |row| plan.pack::<DIVISOR>(timestamps[row], row)
            ))?;
            sort_all_groups(&mut keys, &ranges, sort_group_packed);
            unpack_rows(&mut keys, plan.idx_bits);
            Ok((keys, ranges))
        }
        None => {
            let (mut indices, ranges) = scatter_by_group(codes, num_groups, |row| row as u64)?;
            sort_all_groups(&mut indices, &ranges, |group, solo| {
                sort_group_indirect(group, timestamps, solo)
            });
            Ok((indices, ranges))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_boundaries_of_every_equal_run() {
        assert_eq!(run_boundaries::<u32>(&[]), (vec![], vec![]));
        assert_eq!(run_boundaries(&[7u32]), (vec![0], vec![1]));
        assert_eq!(
            run_boundaries(&[5u32, 5, 9, 9, 9, 1]),
            (vec![0, 2, 5], vec![2, 5, 6])
        );
        // A repeated value in a later run is still its own run: detecting that
        // it is *not* contiguous is the caller's job, not this function's.
        assert_eq!(
            run_boundaries(&[1u32, 2, 1]),
            (vec![0, 1, 2], vec![1, 2, 3])
        );
        // Every element distinct, and all equal -- the two extremes.
        assert_eq!(
            run_boundaries(&[1u32, 2, 3]),
            (vec![0, 1, 2], vec![1, 2, 3])
        );
        assert_eq!(run_boundaries(&[4u32, 4, 4]), (vec![0], vec![3]));
    }

    #[test]
    fn run_boundaries_partition_the_input_exactly() {
        // Long enough to span several rayon chunks, with uneven run lengths.
        let values: Vec<u32> = (0..300_000u32).map(|row| row / (row % 7 + 1)).collect();
        let (starts, ends) = run_boundaries(&values);
        assert_eq!(starts.len(), ends.len());
        assert_eq!(starts[0], 0);
        assert_eq!(*ends.last().unwrap(), values.len() as u64);
        for (position, (&start, &end)) in starts.iter().zip(&ends).enumerate() {
            assert!(start < end);
            if position > 0 {
                assert_eq!(start, ends[position - 1]);
                assert_ne!(values[start as usize], values[start as usize - 1]);
            }
            let run = &values[start as usize..end as usize];
            assert!(run.iter().all(|value| *value == run[0]));
        }
    }

    #[test]
    fn simd_run_boundaries_match_the_scalar_scan_across_chunk_edges() {
        for n in [
            1,
            2,
            7,
            8,
            9,
            SIMD_SCAN_CHUNK - 1,
            SIMD_SCAN_CHUNK,
            SIMD_SCAN_CHUNK + 1,
            3 * SIMD_SCAN_CHUNK + 5,
        ] {
            // Uneven runs, plus a change landing exactly on the chunk edge.
            let mut values: Vec<i64> = (0..n as i64).map(|row| row / (row % 7 + 1)).collect();
            if n > SIMD_SCAN_CHUNK {
                values[SIMD_SCAN_CHUNK] = -1;
            }
            assert_eq!(
                run_boundaries_i64(&values),
                run_boundaries(&values),
                "n = {n}"
            );
        }
        assert_eq!(run_boundaries_i64(&[]), (Vec::new(), Vec::new()));
        assert_eq!(run_boundaries_i64(&[4; 100]), (vec![0], vec![100]));
    }

    #[test]
    fn runs_are_grouped_rejects_a_value_that_leads_two_runs() {
        let grouped = [1i64, 1, 2, 2, 3];
        let (starts, _) = run_boundaries(&grouped);
        assert!(runs_are_grouped(&grouped, &starts));

        let ungrouped = [1i64, 1, 2, 1];
        let (starts, _) = run_boundaries(&ungrouped);
        assert!(!runs_are_grouped(&ungrouped, &starts));

        assert!(runs_are_grouped::<i64>(&[], &[]));
    }

    #[test]
    fn validates_timestamps_against_supplied_run_ends() {
        // Two runs: [0,2) and [2,4). The drop at index 2 is a run boundary.
        assert!(validate_non_decreasing_within_ends(&[1, 2, 0, 5], &[2, 4]));
        // The same drop inside a single run is a violation.
        assert!(!validate_non_decreasing_within_ends(&[1, 2, 0, 5], &[4]));
        assert!(validate_non_decreasing_within_ends(&[], &[]));
        // Ends running past the timestamps are rejected rather than panicking.
        assert!(!validate_non_decreasing_within_ends(&[1, 2], &[5]));
    }

    #[test]
    fn validates_single_group_timestamps() {
        assert!(validate_non_decreasing_timestamps(&[]));
        assert!(validate_non_decreasing_timestamps(&[3]));
        assert!(validate_non_decreasing_timestamps(&[1, 1, 2, 9]));
        assert!(!validate_non_decreasing_timestamps(&[1, 0]));
        // Long enough to cross into the parallel path and its chunk seams.
        let mut rising: Vec<i64> = (0..(VALIDATE_SEQUENTIAL_BELOW as i64 * 4)).collect();
        assert!(validate_non_decreasing_timestamps(&rising));
        for at in [1usize, VALIDATE_MIN_CHUNK, rising.len() - 1] {
            let saved = rising[at];
            rising[at] = -1;
            assert!(
                !validate_non_decreasing_timestamps(&rising),
                "break at {at}"
            );
            rising[at] = saved;
        }
    }
}
