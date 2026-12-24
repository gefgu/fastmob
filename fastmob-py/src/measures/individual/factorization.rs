//! Factorization: turn a column into dense `u32` codes, one per distinct value.
//!
//! Every path returns `(codes, representatives)`: `codes[row]` is the row's code, and
//! `representatives[code]` is the first row holding that value. Codes follow first
//! appearance, or value order (null last) with `sort`. Nulls share one code.
//!
//! [`factorize_array`] picks the path from the Arrow type:
//!
//! - integers, dates and timestamps with a small value range index a table directly
//!   ([`factorize_dense_integers`]);
//! - booleans and string dictionaries have their own short paths;
//! - everything else is hashed ([`factorize_hashed`]).

use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasher, Hash, Hasher};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

use arrow_array::types::*;
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, DictionaryArray, GenericStringArray,
    LargeBinaryArray, LargeStringArray, OffsetSizeTrait, PrimitiveArray, StringArray,
    StringViewArray,
};
use arrow_buffer::{ArrowNativeType, NullBuffer};
use arrow_schema::{DataType, TimeUnit};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::PyArray as ArrowPyArray;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::{extract_arrow_array, u32_results_into_arrow, u64_results_into_arrow};

/// An `f64` that can be hashed and ordered: a `u64` key whose integer order is the float
/// order (`-inf < ... < -0.0 == 0.0 < ... < inf < NaN`), with all NaNs equal.
///
/// Computed once per value, so sorting compares integers instead of calling `total_cmp`.
#[derive(Clone, Copy, Debug)]
struct TotalF64(u64);

impl TotalF64 {
    fn new(value: f64) -> Self {
        let bits = if value == 0.0 {
            0.0f64.to_bits()
        } else if value.is_nan() {
            f64::NAN.to_bits()
        } else {
            value.to_bits()
        };
        let key = if (bits as i64) < 0 {
            !bits
        } else {
            bits | (1u64 << 63)
        };
        Self(key)
    }

    #[cfg(test)]
    fn value(self) -> f64 {
        let bits = if (self.0 as i64) < 0 {
            self.0 & !(1u64 << 63)
        } else {
            !self.0
        };
        f64::from_bits(bits)
    }
}

impl PartialEq for TotalF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for TotalF64 {}
impl Hash for TotalF64 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}
impl PartialOrd for TotalF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TotalF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

/// Rows sampled to guess the number of distinct values.
const CARDINALITY_SAMPLE: usize = 4096;
/// Largest capacity reserved up front for a hash map.
const MAX_INITIAL_CAPACITY: usize = 1 << 22;
/// Rows from which the parallel paths are used. Not tuned against real workloads yet.
const PARALLEL_ROW_THRESHOLD: usize = 100_000;
/// Distinct values from which they are sorted in parallel. Smaller than
/// [`PARALLEL_ROW_THRESHOLD`] because there are far fewer of them than rows.
const SORT_PARALLEL_THRESHOLD: usize = 20_000;
/// Largest lookup table of the dense-integer path, which bounds its memory. Not tuned yet.
const DENSE_SPAN_CEILING: usize = 64 * 1024 * 1024;

#[inline]
fn should_parallelize(len: usize) -> bool {
    len >= PARALLEL_ROW_THRESHOLD && rayon::current_num_threads() > 1
}

fn dense_span_cap(len: usize) -> usize {
    len.saturating_mul(4).min(DENSE_SPAN_CEILING)
}

/// Rayon chunk length for the row scans of the dense-integer path.
///
/// About 8 chunks per thread: the scans are memory-bound and threads run unevenly, so
/// work stealing needs spare chunks.
fn dense_chunk_len(len: usize) -> usize {
    len.div_ceil(rayon::current_num_threads().max(1) * 8)
        .max(8192)
}

/// Build the `len` output codes chunk by chunk, without zero-filling them first.
///
/// The zero-fill of `vec![0u32; len]` was the largest single cost of the dense path
/// (1.28 ms of 3.4 ms on 4.75M rows), only to be overwritten.
///
/// `fill(start_row, out)` **must initialize every element** of `out`.
fn build_row_codes<F>(len: usize, parallel: bool, fill: F) -> Vec<u32>
where
    F: Fn(usize, &mut [MaybeUninit<u32>]) + Send + Sync,
{
    let mut codes: Vec<u32> = Vec::with_capacity(len);
    let chunk_len = dense_chunk_len(len.max(1));
    {
        let spare = &mut codes.spare_capacity_mut()[..len];
        if parallel {
            spare
                .par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_index, out)| fill(chunk_index * chunk_len, out));
        } else {
            spare
                .chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_index, out)| fill(chunk_index * chunk_len, out));
        }
    }
    // SAFETY: the loops above partition `spare[..len]` into chunks and visit
    // each exactly once, and `fill`'s contract is that it initializes every
    // element of the slice it receives -- so all `len` elements are init.
    unsafe { codes.set_len(len) };
    codes
}

/// Run `body(start_row, chunk)` over `values` in [`dense_chunk_len`] chunks.
#[inline]
fn for_each_dense_chunk<V, F>(values: &[V], parallel: bool, body: F)
where
    V: Sync,
    F: Fn(usize, &[V]) + Send + Sync,
{
    let chunk_len = dense_chunk_len(values.len().max(1));
    if parallel {
        values
            .par_chunks(chunk_len)
            .enumerate()
            .for_each(|(chunk_index, chunk)| body(chunk_index * chunk_len, chunk));
    } else {
        values
            .chunks(chunk_len)
            .enumerate()
            .for_each(|(chunk_index, chunk)| body(chunk_index * chunk_len, chunk));
    }
}

/// Integer types of the dense path.
///
/// Offsets are computed in 64 bits: `i128` is not a native width and blocked vectorization.
/// The wrapping difference is exact whenever the true one fits in a `u64`.
trait DenseInt: ArrowNativeType + Ord {
    /// `self - min`, where `min <= self` is guaranteed by construction.
    fn offset_from(self, min: Self) -> u64;
}

macro_rules! impl_dense_int {
    ($($native:ty => $wide:ty),* $(,)?) => {$(
        impl DenseInt for $native {
            #[inline(always)]
            fn offset_from(self, min: Self) -> u64 {
                // Signed types widen with sign extension and unsigned types
                // with zero extension, so the wrapping difference's low 64
                // bits are the true difference in both cases.
                (self as $wide).wrapping_sub(min as $wide) as u64
            }
        }
    )*};
}

impl_dense_int!(
    i8 => i64, i16 => i64, i32 => i64, i64 => i64,
    u8 => u64, u16 => u64, u32 => u64, u64 => u64,
);

/// The dense path's table stores `u32::MAX - row` rather than the row, so that:
///
/// - `0` means "unset", and the table is a zeroed allocation the OS provides lazily (up to
///   256 MB that need not be written);
/// - "smallest row wins" becomes a `fetch_max`, which gives the same result in any order.
#[inline(always)]
fn encode_representative(index: usize) -> u32 {
    u32::MAX - index as u32
}

#[inline(always)]
fn decode_representative(encoded: u32) -> u64 {
    (u32::MAX - encoded) as u64
}

/// Record row `index` in `slot` unless an earlier row is already there.
///
/// The plain load skips the atomic write for every later occurrence, so writes scale with
/// the number of distinct values instead of rows and threads do not contend.
#[inline(always)]
fn observe_representative(slot: &AtomicU32, index: usize) {
    let encoded = encode_representative(index);
    if slot.load(AtomicOrdering::Relaxed) < encoded {
        slot.fetch_max(encoded, AtomicOrdering::Relaxed);
    }
}

/// A zeroed table of `span` atomics, allocated as `vec![0u32; span]` so it is `calloc`-backed.
fn zeroed_atomic_slots(span: usize) -> Vec<AtomicU32> {
    let zeros = vec![0u32; span];
    // SAFETY: `AtomicU32` is `#[repr(C)]` over a `u32` and has identical size
    // and alignment, which is exactly the guarantee `AtomicU32::from_mut_slice`
    // is built on; transmuting the owning `Vec` preserves the allocation's
    // layout, so it stays valid to free through the new element type.
    let (pointer, length, capacity) = {
        let mut zeros = std::mem::ManuallyDrop::new(zeros);
        (zeros.as_mut_ptr(), zeros.len(), zeros.capacity())
    };
    unsafe { Vec::from_raw_parts(pointer.cast::<AtomicU32>(), length, capacity) }
}

/// The code for the `count`-th distinct value.
///
/// Panics rather than wraps past `u32::MAX - 1`; `u32::MAX` means "unset" in the lookup
/// tables.
#[inline]
fn next_code(count: usize) -> u32 {
    assert!(
        count < u32::MAX as usize,
        "factorization codes must fit in u32 (column cardinality exceeded u32::MAX - 1)"
    );
    count as u32
}

/// Seeded PRNG for the sample of [`estimate_cardinality`]. Random rows, because a fixed
/// stride aliases badly on periodic data.
struct SampleRng(u64);
impl SampleRng {
    fn next_index(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) % bound as u64) as usize
    }
}

/// Guess the number of distinct values, to size a hash map.
///
/// 1. Sample [`CARDINALITY_SAMPLE`] random rows.
/// 2. Extrapolate with the Chao1 estimator, `distinct + f1^2 / (2 * f2)`, where `f1`/`f2`
///    count the values seen once/twice.
///
/// Only a capacity hint: a wrong guess costs rehashing or memory, never correctness.
///
/// Chao1 already estimates the whole column, so do **not** scale it by the sampling
/// fraction: that over-allocates by orders of magnitude and pushes small maps out of cache.
fn estimate_cardinality<K, F>(len: usize, value_at: &F) -> usize
where
    K: Eq + Hash,
    F: Fn(usize) -> Option<K>,
{
    if len <= CARDINALITY_SAMPLE {
        return len;
    }
    let mut rng = SampleRng(len as u64 ^ 0x9E37_79B9_7F4A_7C15);
    let mut counts: FxHashMap<Option<K>, u32> =
        FxHashMap::with_capacity_and_hasher(CARDINALITY_SAMPLE, Default::default());
    for _ in 0..CARDINALITY_SAMPLE {
        let index = rng.next_index(len);
        *counts.entry(value_at(index)).or_insert(0) += 1;
    }
    let distinct = counts.len();
    let singletons = counts.values().filter(|&&count| count == 1).count() as f64;
    let doubletons = counts.values().filter(|&&count| count == 2).count() as f64;
    let chao1 = if doubletons > 0.0 {
        distinct as f64 + (singletons * singletons) / (2.0 * doubletons)
    } else {
        distinct as f64 + (singletons * (singletons - 1.0)) / 2.0
    };
    // Floor at `distinct`, which the sample proved, not at the sample size.
    let estimate = chao1.round().max(0.0) as usize;
    estimate.clamp(distinct, MAX_INITIAL_CAPACITY)
}

/// Value-to-code map, with the hasher chosen per key type ([`NumericHasher`], [`BytesHasher`]).
#[allow(clippy::disallowed_types)]
type FactorizeMap<K, S> = std::collections::HashMap<K, u32, S>;

/// Codes handed out in first-seen order over the rows fed to [`Dictionary::code`].
struct Dictionary<K, S> {
    seen: FactorizeMap<K, S>,
    null_code: Option<u32>,
    /// The first row of each code.
    representatives: Vec<u64>,
}

impl<K: Eq + Hash, S: BuildHasher + Default> Dictionary<K, S> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            seen: FactorizeMap::with_capacity_and_hasher(capacity, Default::default()),
            null_code: None,
            representatives: Vec::new(),
        }
    }

    /// The code of `value`, found on row `index`.
    #[inline(always)]
    fn code(&mut self, value: Option<K>, index: usize) -> u32 {
        let representatives = &mut self.representatives;
        let mut new_code = || {
            let code = next_code(representatives.len());
            representatives.push(index as u64);
            code
        };
        match value {
            Some(value) => match self.seen.entry(value) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => *entry.insert(new_code()),
            },
            None => *self.null_code.get_or_insert_with(new_code),
        }
    }
}

/// Sequential hash factorization.
fn factorize_values<K, S, F>(len: usize, sort: bool, value_at: F) -> (Vec<u32>, Vec<u64>)
where
    K: Eq + Hash + Ord + Send,
    S: BuildHasher + Default,
    F: Fn(usize) -> Option<K>,
{
    let mut dictionary = Dictionary::<K, S>::with_capacity(estimate_cardinality(len, &value_at));
    let mut codes = Vec::with_capacity(len);
    for index in 0..len {
        codes.push(dictionary.code(value_at(index), index));
    }
    let mut representatives = dictionary.representatives;
    if sort {
        sort_factorized(&mut codes, &mut representatives, &value_at);
    }
    (codes, representatives)
}

/// Parallel [`factorize_values`], with bit-for-bit the same output.
///
/// 1. One chunk per thread: give each row a chunk-local code.
/// 2. Merge the chunk dictionaries, keeping the smallest representative of each value.
/// 3. Order the values by representative: the order a sequential scan would see them.
/// 4. Translate each chunk's local codes to global ones by array lookup.
///
/// Each row is hashed only once, in stage 1.
fn factorize_values_parallel<K, S, F>(len: usize, sort: bool, value_at: F) -> (Vec<u32>, Vec<u64>)
where
    // `Copy` so stage 2 can route a value to a bucket and still use it as the key.
    K: Eq + Hash + Ord + Copy + Send + Sync,
    S: BuildHasher + Default + Send + Sync,
    F: Fn(usize) -> Option<K> + Sync,
{
    if len == 0 {
        return (Vec::new(), Vec::new());
    }

    let num_chunks = rayon::current_num_threads().max(1);
    let chunk_len = len.div_ceil(num_chunks).max(1);

    let chunk_capacity = estimate_cardinality(len, &value_at)
        .div_ceil(num_chunks)
        .max(64);

    // Not zero-filled: stage 1 writes every element (see `build_row_codes`).
    let mut codes: Vec<u32> = Vec::with_capacity(len);

    // Stage 1.
    let chunk_locals: Vec<(Option<u32>, Vec<u64>)> = {
        let spare = &mut codes.spare_capacity_mut()[..len];
        spare
            .par_chunks_mut(chunk_len)
            .enumerate()
            .map(|(chunk_index, slots)| {
                let base = chunk_index * chunk_len;
                let mut local = Dictionary::<K, S>::with_capacity(chunk_capacity);
                for (offset, slot) in slots.iter_mut().enumerate() {
                    let index = base + offset;
                    slot.write(local.code(value_at(index), index));
                }
                (local.null_code, local.representatives)
            })
            .collect()
    };
    // SAFETY: `par_chunks_mut` partitions `spare[..len]` and the loop above
    // writes every element of every chunk exactly once.
    unsafe { codes.set_len(len) };

    // Stage 2: merge the chunk dictionaries in parallel. Each value goes to a bucket chosen
    // by its hash, so one thread owns all its occurrences: no locks, and keeping the smallest
    // representative does not depend on merge order.
    let bucket_hasher = S::default();
    let bucket_of = |value: &K| (bucket_hasher.hash_one(value) as usize) % num_chunks;

    let scattered: Vec<Vec<Vec<(K, u64)>>> = chunk_locals
        .par_iter()
        .map(|(_, local_representatives)| {
            let mut buckets: Vec<Vec<(K, u64)>> = (0..num_chunks).map(|_| Vec::new()).collect();
            for &representative in local_representatives {
                if let Some(value) = value_at(representative as usize) {
                    buckets[bucket_of(&value)].push((value, representative));
                }
            }
            buckets
        })
        .collect();

    // Per bucket: `value -> slot within this bucket`, plus `slot ->
    // representative`. Slots become global by adding the bucket's offset.
    let buckets: Vec<(FactorizeMap<K, S>, Vec<u64>)> = (0..num_chunks)
        .into_par_iter()
        .map(|bucket_index| {
            let mut map: FactorizeMap<K, S> = FactorizeMap::default();
            let mut bucket_representatives: Vec<u64> = Vec::new();
            for chunk in &scattered {
                for &(value, representative) in &chunk[bucket_index] {
                    match map.entry(value) {
                        Entry::Occupied(entry) => {
                            let slot = *entry.get() as usize;
                            bucket_representatives[slot] =
                                bucket_representatives[slot].min(representative);
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(next_code(bucket_representatives.len()));
                            bucket_representatives.push(representative);
                        }
                    }
                }
            }
            (map, bucket_representatives)
        })
        .collect();

    let mut bucket_offsets: Vec<u32> = Vec::with_capacity(num_chunks + 1);
    let mut distinct_count: usize = 0;
    for (_, bucket_representatives) in &buckets {
        bucket_offsets.push(next_code(distinct_count));
        distinct_count += bucket_representatives.len();
    }
    bucket_offsets.push(next_code(distinct_count));

    let global_null = chunk_locals
        .iter()
        .filter_map(|(local_null, local_representatives)| {
            local_null.map(|code| local_representatives[code as usize])
        })
        .min();

    // Stage 3: final codes are the rank of each representative row.
    const NULL_SLOT: u32 = u32::MAX;
    let mut ordered: Vec<(u64, u32)> = buckets
        .par_iter()
        .enumerate()
        .flat_map(|(bucket_index, (_, bucket_representatives))| {
            let base = bucket_offsets[bucket_index];
            bucket_representatives
                .par_iter()
                .enumerate()
                .map(move |(slot, &representative)| (representative, base + slot as u32))
        })
        .collect();
    if let Some(representative) = global_null {
        ordered.push((representative, NULL_SLOT));
    }
    if ordered.len() > SORT_PARALLEL_THRESHOLD {
        ordered.par_sort_unstable_by_key(|&(representative, _)| representative);
    } else {
        ordered.sort_unstable_by_key(|&(representative, _)| representative);
    }

    // Representatives are distinct, so the null's code is its rank among them.
    let null_code = global_null.map(|representative| {
        next_code(ordered.partition_point(|&(other, _)| other < representative))
    });
    let representatives: Vec<u64> = ordered
        .iter()
        .map(|&(representative, _)| representative)
        .collect();

    // Each slot is written by one thread, so relaxed stores are enough.
    let code_by_slot = zeroed_atomic_slots(distinct_count);
    ordered
        .par_iter()
        .enumerate()
        .for_each(|(code, &(_, global_slot))| {
            if global_slot != NULL_SLOT {
                code_by_slot[global_slot as usize].store(next_code(code), AtomicOrdering::Relaxed);
            }
        });

    // Stage 4: translate local codes to global ones, one lookup per chunk-local value.
    codes
        .par_chunks_mut(chunk_len)
        .zip(chunk_locals.into_par_iter())
        .for_each(|(slots, (local_null, local_representatives))| {
            let translation: Vec<u32> = local_representatives
                .iter()
                .enumerate()
                .map(|(local_code, &representative)| {
                    if local_null == Some(local_code as u32) {
                        null_code.expect("a null local code must have a global null code")
                    } else {
                        let value = value_at(representative as usize)
                            .expect("non-null local code must have a value");
                        let bucket = bucket_of(&value);
                        let (map, _) = &buckets[bucket];
                        let global_slot = map[&value] + bucket_offsets[bucket];
                        code_by_slot[global_slot as usize].load(AtomicOrdering::Relaxed)
                    }
                })
                .collect();
            for slot in slots.iter_mut() {
                *slot = translation[*slot as usize];
            }
        });

    let mut representatives = representatives;
    if sort {
        sort_factorized(&mut codes, &mut representatives, &value_at);
    }
    (codes, representatives)
}

/// Renumber first-seen codes into value order (null last) without hashing again.
fn sort_factorized<K, F>(codes: &mut [u32], representatives: &mut Vec<u64>, value_at: &F)
where
    K: Ord + Send,
    F: Fn(usize) -> Option<K>,
{
    // The null is set aside rather than compared inside the sort.
    let mut non_null: Vec<(usize, K)> = Vec::with_capacity(representatives.len());
    let mut null_old_code: Option<usize> = None;
    for (old_code, &representative) in representatives.iter().enumerate() {
        match value_at(representative as usize) {
            Some(value) => non_null.push((old_code, value)),
            None => null_old_code = Some(old_code),
        }
    }

    if non_null.len() > SORT_PARALLEL_THRESHOLD {
        non_null.par_sort_unstable_by(|(_, left), (_, right)| left.cmp(right));
    } else {
        non_null.sort_unstable_by(|(_, left), (_, right)| left.cmp(right));
    }

    let mut ranks = vec![0u32; representatives.len()];
    let mut new_representatives = Vec::with_capacity(representatives.len());
    for (old_code, _) in &non_null {
        ranks[*old_code] = next_code(new_representatives.len());
        new_representatives.push(representatives[*old_code]);
    }
    if let Some(old_code) = null_old_code {
        ranks[old_code] = next_code(new_representatives.len());
        new_representatives.push(representatives[old_code]);
    }

    if should_parallelize(codes.len()) {
        codes
            .par_iter_mut()
            .for_each(|code| *code = ranks[*code as usize]);
    } else {
        codes
            .iter_mut()
            .for_each(|code| *code = ranks[*code as usize]);
    }
    *representatives = new_representatives;
}

/// Hasher for string and binary keys. On 4M strings (50 to 500,000 distinct values) `ahash`
/// beat `FxHash` by 5-12%, and `foldhash` lost to `FxHash` by 5-15%.
type BytesHasher = ahash::RandomState;

/// Hasher for short fixed-size keys (integers, dates, floats).
type NumericHasher = rustc_hash::FxBuildHasher;

/// Hash factorization, in parallel from [`PARALLEL_ROW_THRESHOLD`] rows.
fn factorize_hashed<K, S, F>(len: usize, sort: bool, value_at: F) -> (Vec<u32>, Vec<u64>)
where
    K: Eq + Hash + Ord + Copy + Send + Sync,
    S: BuildHasher + Default + Send + Sync,
    F: Fn(usize) -> Option<K> + Sync,
{
    if should_parallelize(len) {
        factorize_values_parallel::<K, S, F>(len, sort, value_at)
    } else {
        factorize_values::<K, S, F>(len, sort, value_at)
    }
}

fn factorize_bytes<'a, F>(len: usize, sort: bool, value_at: F) -> (Vec<u32>, Vec<u64>)
where
    F: Fn(usize) -> Option<&'a [u8]> + Sync,
{
    factorize_hashed::<_, BytesHasher, _>(len, sort, value_at)
}

/// Strings are factorized as their bytes, which order the same way.
fn factorize_strings<'a, F>(len: usize, sort: bool, value_at: F) -> (Vec<u32>, Vec<u64>)
where
    F: Fn(usize) -> Option<&'a str> + Sync,
{
    factorize_bytes(len, sort, move |index| value_at(index).map(str::as_bytes))
}

/// Hash path for integers, dates and timestamps.
///
/// The null-free case has its own closure to drop the per-row validity test.
fn factorize_primitive_values<T>(array: &PrimitiveArray<T>, sort: bool) -> (Vec<u32>, Vec<u64>)
where
    T: ArrowPrimitiveType,
    T::Native: Eq + Hash + Ord + Send + Sync,
{
    if array.null_count() == 0 {
        factorize_hashed::<_, NumericHasher, _>(array.len(), sort, |index| Some(array.value(index)))
    } else {
        factorize_hashed::<_, NumericHasher, _>(array.len(), sort, |index| {
            array.is_valid(index).then(|| array.value(index))
        })
    }
}

/// Hash path for floats, keyed by [`TotalF64`].
fn factorize_float_values<T>(array: &PrimitiveArray<T>, sort: bool) -> (Vec<u32>, Vec<u64>)
where
    T: ArrowPrimitiveType,
    T::Native: Into<f64>,
{
    if array.null_count() == 0 {
        factorize_hashed::<_, NumericHasher, _>(array.len(), sort, |index| {
            Some(TotalF64::new(array.value(index).into()))
        })
    } else {
        factorize_hashed::<_, NumericHasher, _>(array.len(), sort, |index| {
            array
                .is_valid(index)
                .then(|| TotalF64::new(array.value(index).into()))
        })
    }
}

/// Smallest and largest non-null value, or `None` when every row is null.
fn dense_min_max<N>(values: &[N], nulls: Option<&NullBuffer>, parallel: bool) -> Option<(N, N)>
where
    N: DenseInt,
{
    if values.is_empty() {
        return None;
    }
    let combine = |(left_min, left_max): (N, N), (right_min, right_max): (N, N)| {
        (left_min.min(right_min), left_max.max(right_max))
    };
    let chunk_len = dense_chunk_len(values.len());

    let Some(nulls) = nulls else {
        // No validity bitmap: a branchless fold the compiler can vectorize.
        let fold = |chunk: &[N]| {
            let first = chunk[0];
            chunk
                .iter()
                .copied()
                .fold((first, first), |(low, high), value| {
                    (low.min(value), high.max(value))
                })
        };
        return if parallel {
            values.par_chunks(chunk_len).map(fold).reduce_with(combine)
        } else {
            Some(fold(values))
        };
    };

    let fold = |base: usize, chunk: &[N]| -> Option<(N, N)> {
        let mut range: Option<(N, N)> = None;
        for (offset, &value) in chunk.iter().enumerate() {
            if nulls.is_valid(base + offset) {
                range = Some(match range {
                    Some((low, high)) => (low.min(value), high.max(value)),
                    None => (value, value),
                });
            }
        }
        range
    };
    if parallel {
        values
            .par_chunks(chunk_len)
            .enumerate()
            .filter_map(|(chunk_index, chunk)| fold(chunk_index * chunk_len, chunk))
            .reduce_with(combine)
    } else {
        fold(0, values)
    }
}

/// Marks the null entry among the offsets. Real offsets are below [`DENSE_SPAN_CEILING`].
const DENSE_NULL_OFFSET: u32 = u32::MAX;

/// Factorize integers by indexing a table with `value - min`, without hashing.
///
/// 1. Find the min and max.
/// 2. Record the first row of every value present.
/// 3. Turn those rows into codes, stored back in the same table.
/// 4. Look up every row's code.
///
/// Returns `None` when the value range is too wide for a table, unless `always_dense`
/// (8- and 16-bit types, whose range is small by construction).
fn factorize_dense_integers<T>(
    array: &PrimitiveArray<T>,
    sort: bool,
    always_dense: bool,
) -> Option<(Vec<u32>, Vec<u64>)>
where
    T: ArrowPrimitiveType,
    T::Native: DenseInt,
{
    let len = array.len();
    if len == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    // The table stores row indices as `u32`.
    if len >= u32::MAX as usize {
        return None;
    }

    let values: &[T::Native] = array.values();
    let nulls = array.nulls();
    let parallel = should_parallelize(len);

    let Some((min, max)) = dense_min_max(values, nulls, parallel) else {
        return Some((vec![0; len], vec![0]));
    };
    let max_offset = max.offset_from(min);
    if max_offset == u64::MAX {
        return None;
    }
    let span = usize::try_from(max_offset + 1).ok()?;
    if !always_dense && span > dense_span_cap(len) {
        return None;
    }

    // One table for both the representative rows and, later, the codes.
    let slots = zeroed_atomic_slots(span);
    let null_slot = AtomicU32::new(0);

    match nulls {
        None => for_each_dense_chunk(values, parallel, |base, chunk| {
            for (offset, &value) in chunk.iter().enumerate() {
                observe_representative(&slots[value.offset_from(min) as usize], base + offset);
            }
        }),
        Some(nulls) => for_each_dense_chunk(values, parallel, |base, chunk| {
            for (offset, &value) in chunk.iter().enumerate() {
                let index = base + offset;
                if nulls.is_valid(index) {
                    observe_representative(&slots[value.offset_from(min) as usize], index);
                } else {
                    observe_representative(&null_slot, index);
                }
            }
        }),
    }

    // `(representative row, offset)` of every value present, in ascending value order.
    let read_slot = |(offset, slot): (usize, &AtomicU32)| match slot.load(AtomicOrdering::Relaxed) {
        0 => None,
        encoded => Some((decode_representative(encoded), offset as u32)),
    };
    let mut candidates: Vec<(u64, u32)> = if parallel && span >= PARALLEL_ROW_THRESHOLD {
        slots.par_iter().enumerate().filter_map(read_slot).collect()
    } else {
        // Capped: reserving a whole sparse span would waste memory.
        let mut candidates = Vec::with_capacity(span.min(1 << 20));
        candidates.extend(slots.iter().enumerate().filter_map(read_slot));
        candidates
    };
    let null_representative = match null_slot.load(AtomicOrdering::Relaxed) {
        0 => None,
        encoded => Some(decode_representative(encoded)),
    };

    let mut representatives: Vec<u64> = Vec::with_capacity(candidates.len() + 1);
    let null_code;
    if sort {
        // Offsets are already in value order: no sort needed.
        for &(representative, offset) in &candidates {
            representatives.push(representative);
            let code = next_code(representatives.len() - 1);
            slots[offset as usize].store(code, AtomicOrdering::Relaxed);
        }
        null_code = null_representative.map(|representative| {
            let code = next_code(representatives.len());
            representatives.push(representative);
            code
        });
    } else {
        // First-seen order: sort by representative row. All of them are in `candidates`
        // already, so writing codes back into the table loses nothing.
        if let Some(representative) = null_representative {
            candidates.push((representative, DENSE_NULL_OFFSET));
        }
        if parallel && candidates.len() > SORT_PARALLEL_THRESHOLD {
            candidates.par_sort_unstable_by_key(|&(representative, _)| representative);
        } else {
            candidates.sort_unstable_by_key(|&(representative, _)| representative);
        }

        let mut assigned_null_code = None;
        for (representative, offset) in candidates {
            let code = next_code(representatives.len());
            representatives.push(representative);
            if offset == DENSE_NULL_OFFSET {
                assigned_null_code = Some(code);
            } else {
                slots[offset as usize].store(code, AtomicOrdering::Relaxed);
            }
        }
        null_code = assigned_null_code;
    }

    let null_code = null_code.unwrap_or(0);
    let codes = build_row_codes(len, parallel, |base, out| match nulls {
        None => {
            for (offset, code) in out.iter_mut().enumerate() {
                let value = values[base + offset];
                code.write(slots[value.offset_from(min) as usize].load(AtomicOrdering::Relaxed));
            }
        }
        Some(nulls) => {
            for (offset, code) in out.iter_mut().enumerate() {
                let index = base + offset;
                code.write(if nulls.is_valid(index) {
                    slots[values[index].offset_from(min) as usize].load(AtomicOrdering::Relaxed)
                } else {
                    null_code
                });
            }
        }
    });

    Some((codes, representatives))
}

fn factorize_boolean(array: &BooleanArray, sort: bool) -> (Vec<u32>, Vec<u64>) {
    let state_at = |index: usize| match array.is_valid(index) {
        false => 2usize,
        true if array.value(index) => 1,
        true => 0,
    };
    let mut codes_by_state = [u32::MAX; 3];
    let mut representatives = Vec::new();
    // Both branches stop as soon as all three states (false, true, null) have been seen.
    if sort {
        let mut representatives_by_state = [usize::MAX; 3];
        let mut found = 0;
        for index in 0..array.len() {
            let state = state_at(index);
            if representatives_by_state[state] == usize::MAX {
                representatives_by_state[state] = index;
                found += 1;
                if found == 3 {
                    break;
                }
            }
        }
        for state in [0, 1, 2] {
            if representatives_by_state[state] != usize::MAX {
                codes_by_state[state] = next_code(representatives.len());
                representatives.push(representatives_by_state[state] as u64);
            }
        }
    } else {
        let mut found = 0;
        for index in 0..array.len() {
            let state = state_at(index);
            if codes_by_state[state] == u32::MAX {
                codes_by_state[state] = next_code(representatives.len());
                representatives.push(index as u64);
                found += 1;
                if found == 3 {
                    break;
                }
            }
        }
    }
    let codes = if array.null_count() == 0 {
        (0..array.len())
            .map(|index| codes_by_state[usize::from(array.value(index))])
            .collect()
    } else {
        (0..array.len())
            .map(|index| codes_by_state[state_at(index)])
            .collect()
    };
    (codes, representatives)
}

/// Factorize a string dictionary through its keys.
///
/// The dictionary values (which may repeat) are factorized once; rows are then integer
/// lookups instead of string hashes.
fn factorize_string_dictionary<K, O>(array: &DictionaryArray<K>, sort: bool) -> (Vec<u32>, Vec<u64>)
where
    K: ArrowDictionaryKeyType,
    K::Native: ArrowNativeType,
    O: OffsetSizeTrait,
{
    let values = array
        .values()
        .as_any()
        .downcast_ref::<GenericStringArray<O>>()
        .expect("dictionary dispatch and values must agree");
    let (dictionary_codes, dictionary_representatives) =
        factorize_strings(values.len(), sort, |index| {
            values.is_valid(index).then(|| values.value(index))
        });
    let dictionary_null_code = (0..values.len())
        .find(|&index| !values.is_valid(index))
        .map(|index| dictionary_codes[index] as usize);
    let virtual_null_code = dictionary_representatives.len();
    let null_code = dictionary_null_code.unwrap_or(virtual_null_code);
    let logical_code_count =
        dictionary_representatives.len() + usize::from(dictionary_null_code.is_none());

    // Taken once: `array.keys()` rebuilds the key array on every call.
    let keys = array.keys();

    let logical_code_at = |index: usize| -> usize {
        if array.is_valid(index) {
            dictionary_codes[keys.value(index).as_usize()] as usize
        } else {
            null_code
        }
    };

    let mut output_code_by_value = vec![u32::MAX; logical_code_count];
    let mut representatives = Vec::new();
    if sort {
        let mut representatives_by_value = vec![usize::MAX; logical_code_count];
        for index in 0..array.len() {
            let code = logical_code_at(index);
            if representatives_by_value[code] == usize::MAX {
                representatives_by_value[code] = index;
            }
        }
        for code in 0..dictionary_representatives.len() {
            if code == null_code {
                continue;
            }
            if representatives_by_value[code] != usize::MAX {
                output_code_by_value[code] = next_code(representatives.len());
                representatives.push(representatives_by_value[code] as u64);
            }
        }
        if representatives_by_value[null_code] != usize::MAX {
            output_code_by_value[null_code] = next_code(representatives.len());
            representatives.push(representatives_by_value[null_code] as u64);
        }
    } else {
        for index in 0..array.len() {
            let code = logical_code_at(index);
            if output_code_by_value[code] == u32::MAX {
                output_code_by_value[code] = next_code(representatives.len());
                representatives.push(index as u64);
            }
        }
    }
    // Compose the two small tables into key -> output code: one load per row, not two
    // dependent ones.
    let output_code_by_key: Vec<u32> = dictionary_codes
        .iter()
        .map(|&code| output_code_by_value[code as usize])
        .collect();
    let null_output_code = output_code_by_value[null_code];

    let parallel = should_parallelize(array.len());
    let codes = build_row_codes(array.len(), parallel, |base, out| {
        if array.null_count() == 0 {
            for (offset, code) in out.iter_mut().enumerate() {
                code.write(output_code_by_key[keys.value(base + offset).as_usize()]);
            }
        } else {
            for (offset, code) in out.iter_mut().enumerate() {
                let index = base + offset;
                code.write(if array.is_valid(index) {
                    output_code_by_key[keys.value(index).as_usize()]
                } else {
                    null_output_code
                });
            }
        }
    });
    (codes, representatives)
}

/// Downcast to `$type`, then take the dense path, or hash when the range is too wide.
macro_rules! factorize_integer {
    ($array:expr, $type:ty, $sort:expr, $always_dense:expr) => {{
        let array = $array
            .as_any()
            .downcast_ref::<PrimitiveArray<$type>>()
            .expect("Arrow data type and primitive array must agree");
        factorize_dense_integers(array, $sort, $always_dense)
            .unwrap_or_else(|| factorize_primitive_values(array, $sort))
    }};
}

/// Downcast to the array type `$array_type` and factorize it with `$factorize`.
macro_rules! factorize_text {
    ($array:expr, $array_type:ty, $factorize:ident, $sort:expr) => {{
        let array = $array.as_any().downcast_ref::<$array_type>().unwrap();
        $factorize(array.len(), $sort, |index| {
            array.is_valid(index).then(|| array.value(index))
        })
    }};
}

/// [`factorize_string_dictionary`] for whichever integer type the keys have.
fn factorize_dictionary<O: OffsetSizeTrait>(
    array: &dyn Array,
    key_type: &DataType,
    sort: bool,
) -> Result<(Vec<u32>, Vec<u64>), String> {
    macro_rules! keyed_by {
        ($key_type:ty) => {{
            let array = array
                .as_any()
                .downcast_ref::<DictionaryArray<$key_type>>()
                .expect("Arrow data type and dictionary array must agree");
            factorize_string_dictionary::<$key_type, O>(array, sort)
        }};
    }
    Ok(match key_type {
        DataType::Int8 => keyed_by!(Int8Type),
        DataType::Int16 => keyed_by!(Int16Type),
        DataType::Int32 => keyed_by!(Int32Type),
        DataType::Int64 => keyed_by!(Int64Type),
        DataType::UInt8 => keyed_by!(UInt8Type),
        DataType::UInt16 => keyed_by!(UInt16Type),
        DataType::UInt32 => keyed_by!(UInt32Type),
        DataType::UInt64 => keyed_by!(UInt64Type),
        key_type => {
            return Err(format!(
                "unsupported dictionary key dtype for factorization: {key_type}"
            ));
        }
    })
}

/// Factorize an Arrow array into `(codes, representatives)` (see the module docs).
///
/// Shared by the kernels that need categorical codes without going through a dataframe.
/// The output does not depend on whether a parallel path ran.
///
/// Supported: all integer widths, `Float32`/`Float64`, `Boolean`, `Date32`/`Date64`,
/// `Timestamp`, `Utf8`/`LargeUtf8`/`Utf8View`, `Binary`/`LargeBinary`/`BinaryView`, and
/// integer-keyed dictionaries of `Utf8`/`LargeUtf8`.
pub(crate) fn factorize_array(
    array: &dyn Array,
    sort: bool,
) -> Result<(Vec<u32>, Vec<u64>), String> {
    let result = match array.data_type() {
        DataType::Int8 => factorize_integer!(array, Int8Type, sort, true),
        DataType::Int16 => factorize_integer!(array, Int16Type, sort, true),
        DataType::Int32 => factorize_integer!(array, Int32Type, sort, false),
        DataType::Int64 => factorize_integer!(array, Int64Type, sort, false),
        DataType::UInt8 => factorize_integer!(array, UInt8Type, sort, true),
        DataType::UInt16 => factorize_integer!(array, UInt16Type, sort, true),
        DataType::UInt32 => factorize_integer!(array, UInt32Type, sort, false),
        DataType::UInt64 => factorize_integer!(array, UInt64Type, sort, false),
        // Dates and timestamps are usually day buckets or a narrow time window, so they
        // try the dense path too. When it gives up it has cost one min/max scan.
        DataType::Date32 => factorize_integer!(array, Date32Type, sort, false),
        DataType::Date64 => factorize_integer!(array, Date64Type, sort, false),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => factorize_integer!(array, TimestampSecondType, sort, false),
            TimeUnit::Millisecond => {
                factorize_integer!(array, TimestampMillisecondType, sort, false)
            }
            TimeUnit::Microsecond => {
                factorize_integer!(array, TimestampMicrosecondType, sort, false)
            }
            TimeUnit::Nanosecond => {
                factorize_integer!(array, TimestampNanosecondType, sort, false)
            }
        },
        DataType::Float32 => {
            let array = array
                .as_any()
                .downcast_ref::<PrimitiveArray<Float32Type>>()
                .unwrap();
            factorize_float_values(array, sort)
        }
        DataType::Float64 => {
            let array = array
                .as_any()
                .downcast_ref::<PrimitiveArray<Float64Type>>()
                .unwrap();
            factorize_float_values(array, sort)
        }
        DataType::Boolean => {
            let array = array.as_any().downcast_ref::<BooleanArray>().unwrap();
            factorize_boolean(array, sort)
        }
        DataType::Utf8 => factorize_text!(array, StringArray, factorize_strings, sort),
        DataType::LargeUtf8 => factorize_text!(array, LargeStringArray, factorize_strings, sort),
        DataType::Utf8View => factorize_text!(array, StringViewArray, factorize_strings, sort),
        DataType::Binary => factorize_text!(array, BinaryArray, factorize_bytes, sort),
        DataType::LargeBinary => factorize_text!(array, LargeBinaryArray, factorize_bytes, sort),
        DataType::BinaryView => factorize_text!(array, BinaryViewArray, factorize_bytes, sort),
        DataType::Dictionary(key_type, value_type)
            if matches!(value_type.as_ref(), DataType::Utf8) =>
        {
            factorize_dictionary::<i32>(array, key_type, sort)?
        }
        DataType::Dictionary(key_type, value_type)
            if matches!(value_type.as_ref(), DataType::LargeUtf8) =>
        {
            factorize_dictionary::<i64>(array, key_type, sort)?
        }
        data_type => {
            return Err(format!(
                "unsupported Arrow dtype for factorization: {data_type}"
            ));
        }
    };
    Ok(result)
}

/// Factorize any supported Arrow array into `(codes: uint32, representatives: uint64)`.
///
/// `representatives[code]` is the first row holding that value. Codes follow first
/// appearance, or value order with `sort=True`; nulls share one code.
#[pyfunction]
#[pyo3(signature = (values, sort = false))]
pub fn factorize_arrow(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    sort: bool,
) -> PyResult<(ArrowPyArray, ArrowPyArray)> {
    let values = extract_arrow_array(values, "values")?;
    let (array, _field) = values.into_inner();
    let (codes, representatives) = py
        .detach(|| factorize_array(array.as_ref(), sort))
        .map_err(PyValueError::new_err)?;
    Ok((
        u32_results_into_arrow(codes),
        u64_results_into_arrow(representatives),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int32Array;
    use std::sync::Arc;

    /// Seeded PRNG for reproducible random inputs.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.0 >> 33
        }
        fn range(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn total_f64_matches_ieee_total_order() {
        let neg_inf = TotalF64::new(f64::NEG_INFINITY);
        let neg_one = TotalF64::new(-1.0);
        let neg_zero = TotalF64::new(-0.0);
        let pos_zero = TotalF64::new(0.0);
        let pos_one = TotalF64::new(1.0);
        let pos_inf = TotalF64::new(f64::INFINITY);
        let nan = TotalF64::new(f64::NAN);

        assert!(neg_inf < neg_one);
        assert!(neg_one < neg_zero);
        assert_eq!(neg_zero, pos_zero);
        assert!(pos_zero < pos_one);
        assert!(pos_one < pos_inf);
        assert!(pos_inf < nan);

        assert_eq!(TotalF64::new(3.5).value(), 3.5);
        assert_eq!(TotalF64::new(-3.5).value(), -3.5);
        assert!(TotalF64::new(f64::NAN).value().is_nan());
    }

    #[test]
    fn should_parallelize_respects_row_threshold() {
        assert!(!should_parallelize(0));
        assert!(!should_parallelize(PARALLEL_ROW_THRESHOLD - 1));
        // Whether the >= threshold case actually parallelizes also depends
        // on `rayon::current_num_threads() > 1`, which is environment
        // dependent (e.g. a single-core CI runner) -- only assert the part
        // of the contract that's not environment dependent.
        if rayon::current_num_threads() > 1 {
            assert!(should_parallelize(PARALLEL_ROW_THRESHOLD));
        }
    }

    #[test]
    fn parallel_matches_sequential_exactly_across_random_inputs() {
        let mut rng = Lcg(0xFACD_u64);
        for trial in 0..300 {
            let len = 1 + (rng.range(500) as usize);
            let vocab = 1 + (rng.range(20) as usize); // low-to-moderate cardinality
            let null_rate_pct = rng.range(4); // 0 => no nulls, else ~1-in-N nulls
            let values: Vec<Option<u64>> = (0..len)
                .map(|_| {
                    if null_rate_pct > 0 && rng.range(null_rate_pct * 5 + 1) == 0 {
                        None
                    } else {
                        Some(1_000_000 + rng.range(vocab as u64))
                    }
                })
                .collect();
            let value_at = |index: usize| values[index];

            let (seq_codes, seq_reps) =
                factorize_values::<_, NumericHasher, _>(len, false, value_at);
            let (par_codes, par_reps) =
                factorize_values_parallel::<_, NumericHasher, _>(len, false, value_at);

            assert_eq!(
                seq_codes, par_codes,
                "trial {trial}: codes mismatch (values={values:?})"
            );
            assert_eq!(
                seq_reps, par_reps,
                "trial {trial}: representatives mismatch (values={values:?})"
            );
        }
    }

    #[test]
    fn parallel_matches_sequential_with_sort_enabled() {
        let mut rng = Lcg(0xB0BA_u64);
        for trial in 0..100 {
            let len = 1 + (rng.range(300) as usize);
            let vocab = 1 + (rng.range(15) as usize);
            let values: Vec<Option<u64>> =
                (0..len).map(|_| Some(rng.range(vocab as u64))).collect();
            let value_at = |index: usize| values[index];

            let (seq_codes, seq_reps) =
                factorize_values::<_, NumericHasher, _>(len, true, value_at);
            let (par_codes, par_reps) =
                factorize_values_parallel::<_, NumericHasher, _>(len, true, value_at);

            assert_eq!(seq_codes, par_codes, "trial {trial}: sorted codes mismatch");
            assert_eq!(
                seq_reps, par_reps,
                "trial {trial}: sorted representatives mismatch"
            );
        }
    }

    #[test]
    fn parallel_handles_empty_and_single_element_input() {
        let empty: Vec<Option<u64>> = Vec::new();
        let (codes, reps) =
            factorize_values_parallel::<_, NumericHasher, _>(0, false, |i| empty[i]);
        assert!(codes.is_empty());
        assert!(reps.is_empty());

        let single = [Some(42u64)];
        let (codes, reps) =
            factorize_values_parallel::<_, NumericHasher, _>(1, false, |i| single[i]);
        assert_eq!(codes, vec![0]);
        assert_eq!(reps, vec![0]);
    }

    #[test]
    fn factorize_values_null_free_matches_nullable_equivalent() {
        let values: Vec<u64> = vec![7, 3, 7, 1, 3, 9];
        let nullable: Vec<Option<u64>> = values.iter().map(|&v| Some(v)).collect();
        for sort in [false, true] {
            let (no_null_codes, no_null_reps) =
                factorize_values::<_, NumericHasher, _>(values.len(), sort, |i| Some(values[i]));
            let (nullable_codes, nullable_reps) =
                factorize_values::<_, NumericHasher, _>(nullable.len(), sort, |i| nullable[i]);
            assert_eq!(no_null_codes, nullable_codes);
            assert_eq!(no_null_reps, nullable_reps);
        }
    }

    #[test]
    fn factorize_bytes_preserves_first_seen_order_and_groups_nulls() {
        let values: Vec<Option<&[u8]>> = vec![Some(b"b"), None, Some(b"a"), Some(b"b"), None];
        let (codes, reps) = factorize_bytes(values.len(), false, |i| values[i]);
        assert_eq!(codes, vec![0, 1, 2, 0, 1]);
        assert_eq!(reps, vec![0, 1, 2]);
    }

    #[test]
    fn factorize_bytes_sorted_puts_null_last() {
        let values: Vec<Option<&[u8]>> = vec![Some(b"b"), None, Some(b"a")];
        let (codes, _) = factorize_bytes(values.len(), true, |i| values[i]);
        // sorted order: "a" (0), "b" (1), null (2)
        assert_eq!(codes, vec![1, 2, 0]);
    }

    #[test]
    fn factorize_boolean_null_free_matches_nullable_equivalent() {
        let values = [true, false, true, true, false];
        let nullable: Vec<Option<bool>> = values.iter().map(|&v| Some(v)).collect();
        let no_null_array = BooleanArray::from(values.to_vec());
        let nullable_array = BooleanArray::from(nullable);
        for sort in [false, true] {
            let (no_null_codes, no_null_reps) = factorize_boolean(&no_null_array, sort);
            let (nullable_codes, nullable_reps) = factorize_boolean(&nullable_array, sort);
            assert_eq!(no_null_codes, nullable_codes);
            assert_eq!(no_null_reps, nullable_reps);
        }
    }

    #[test]
    fn factorize_dense_integers_null_free_matches_nullable_equivalent() {
        let values: Vec<i32> = vec![5, 2, 5, 9, 2];
        let no_null_array = PrimitiveArray::<Int32Type>::from(values.clone());
        let nullable_array =
            PrimitiveArray::<Int32Type>::from(values.into_iter().map(Some).collect::<Vec<_>>());
        for sort in [false, true] {
            let no_null = factorize_dense_integers(&no_null_array, sort, false).unwrap();
            let nullable = factorize_dense_integers(&nullable_array, sort, false).unwrap();
            assert_eq!(no_null, nullable);
        }
    }

    #[test]
    fn factorize_dense_integers_always_dense_skips_span_check() {
        // Span (256) would exceed a tiny array's `dense_span_cap`, but
        // `always_dense` (used for Int8/UInt8/Int16/UInt16) bypasses that.
        let values: Vec<i8> = vec![i8::MIN, 0, i8::MAX, 0];
        let array = PrimitiveArray::<Int8Type>::from(values);
        assert!(factorize_dense_integers(&array, false, false).is_none());
        let (codes, reps) = factorize_dense_integers(&array, false, true).unwrap();
        assert_eq!(codes, vec![0, 1, 2, 1]);
        assert_eq!(reps, vec![0, 1, 2]);
    }

    #[test]
    fn factorize_string_dictionary_utf8_and_large_utf8_agree() {
        let keys = Int32Array::from(vec![Some(1i32), Some(0), None, Some(1)]);
        let utf8_values = StringArray::from(vec![Some("a"), Some("b")]);
        let utf8_dict =
            DictionaryArray::<Int32Type>::try_new(keys.clone(), Arc::new(utf8_values)).unwrap();
        let large_utf8_values = LargeStringArray::from(vec![Some("a"), Some("b")]);
        let large_utf8_dict =
            DictionaryArray::<Int32Type>::try_new(keys, Arc::new(large_utf8_values)).unwrap();

        for sort in [false, true] {
            let utf8_result = factorize_string_dictionary::<Int32Type, i32>(&utf8_dict, sort);
            let large_utf8_result =
                factorize_string_dictionary::<Int32Type, i64>(&large_utf8_dict, sort);
            assert_eq!(utf8_result, large_utf8_result);
        }
    }
}
