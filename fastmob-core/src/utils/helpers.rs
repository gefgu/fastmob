use rayon::prelude::*;

pub fn validate_coord_ranges(
    latitudes: &[f64],
    longitudes: &[f64],
    ranges: &[(usize, usize)],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }

    let n = latitudes.len();
    for &(start, end) in ranges {
        if start > end {
            return Err("range start must be less than or equal to range end".to_string());
        }
        if end > n {
            return Err("range end must be within coordinate array bounds".to_string());
        }
    }

    Ok(())
}

pub fn validate_ranges(n: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
    for &(start, end) in ranges {
        if start > end {
            return Err("range start must be less than or equal to range end".to_string());
        }
        if end > n {
            return Err("range end must be within array bounds".to_string());
        }
    }
    Ok(())
}

pub fn validate_ends(n: usize, ends: &[usize]) -> Result<(), String> {
    let mut previous = 0usize;
    for &end in ends {
        if end < previous {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        if end > n {
            return Err("range end must be within array bounds".to_string());
        }
        previous = end;
    }
    Ok(())
}

pub fn validate_coord_ends(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_ends(latitudes.len(), ends)
}

pub fn validate_indexed_ranges(
    value_len: usize,
    indices: &[usize],
    ranges: &[(usize, usize)],
) -> Result<(), String> {
    let n_indices = indices.len();
    for &(start, end) in ranges {
        if start > end {
            return Err("range start must be less than or equal to range end".to_string());
        }
        if end > n_indices {
            return Err("range end must be within index array bounds".to_string());
        }
    }

    for &idx in indices {
        if idx >= value_len {
            return Err("index must be within coordinate array bounds".to_string());
        }
    }

    Ok(())
}

pub fn validate_indexed_ends(
    value_len: usize,
    indices: &[usize],
    ends: &[usize],
) -> Result<(), String> {
    let n_indices = indices.len();
    let mut previous = 0usize;
    for &end in ends {
        if end < previous {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        if end > n_indices {
            return Err("range end must be within index array bounds".to_string());
        }
        previous = end;
    }

    for &idx in indices {
        if idx >= value_len {
            return Err("index must be within coordinate array bounds".to_string());
        }
    }

    Ok(())
}

pub fn validate_indexed_coord_ranges(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ranges: &[(usize, usize)],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_indexed_ranges(latitudes.len(), indices, ranges)
}

pub fn validate_indexed_coord_ends(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_indexed_ends(latitudes.len(), indices, ends)
}

pub fn validate_indexed_ends_u64(
    value_len: usize,
    indices: &[u64],
    ends: &[u64],
) -> Result<(), String> {
    let n_indices = u64::try_from(indices.len())
        .map_err(|_| "index array exceeds the UInt64 limit".to_string())?;
    let value_len = u64::try_from(value_len)
        .map_err(|_| "value array exceeds the UInt64 index limit".to_string())?;
    let mut previous = 0u64;
    for &end in ends {
        if end < previous {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        if end > n_indices {
            return Err("range end must be within index array bounds".to_string());
        }
        previous = end;
    }
    if indices.iter().any(|&idx| idx >= value_len) {
        return Err("index must be within coordinate array bounds".to_string());
    }
    Ok(())
}

pub fn validate_indexed_coord_ends_u64(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[u64],
    ends: &[u64],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_indexed_ends_u64(latitudes.len(), indices, ends)
}

pub fn ranges_from_starts_ends(
    starts: &[usize],
    ends: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    if starts.len() != ends.len() {
        return Err("range starts and ends must have the same length".to_string());
    }

    starts
        .iter()
        .zip(ends)
        .map(|(&start, &end)| {
            if start > end {
                Err("range start must be less than or equal to range end".to_string())
            } else {
                Ok((start, end))
            }
        })
        .collect()
}

pub fn ranges_from_ends(ends: &[usize]) -> Result<Vec<(usize, usize)>, String> {
    let mut ranges = Vec::with_capacity(ends.len());
    let mut start = 0usize;
    for &end in ends {
        if end < start {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        ranges.push((start, end));
        start = end;
    }
    Ok(ranges)
}

pub fn ends_from_ranges(ranges: &[(usize, usize)]) -> Vec<usize> {
    ranges.iter().map(|&(_, end)| end).collect()
}

pub type UserIndexRanges = (Vec<u64>, Vec<(u64, u64)>);

pub fn split_user_index_ranges((indices, ranges): UserIndexRanges) -> (Vec<u64>, Vec<u64>) {
    (indices, ranges.into_iter().map(|(_, end)| end).collect())
}

pub fn user_indices_for_u32_codes(
    codes: &[u32],
    num_groups: usize,
) -> Result<UserIndexRanges, String> {
    if codes.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if num_groups == 0 {
        return Err(
            "num_groups must be greater than zero when uid codes are not empty".to_string(),
        );
    }

    let mut offsets = vec![0usize; num_groups];
    for &code in codes {
        let group_id =
            usize::try_from(code).map_err(|_| "uid code must fit into usize".to_string())?;
        let count = offsets
            .get_mut(group_id)
            .ok_or_else(|| "uid code must be less than num_groups".to_string())?;
        *count += 1;
    }

    let mut ranges = Vec::with_capacity(num_groups);
    let mut current_offset = 0usize;
    for count in offsets.iter_mut() {
        if *count == 0 {
            continue;
        }
        let start = current_offset;
        let end = current_offset + *count;
        ranges.push((start as u64, end as u64));
        *count = start;
        current_offset = end;
    }

    let mut indices = vec![0u64; codes.len()];
    for (row_idx, &code) in codes.iter().enumerate() {
        let group_id = code as usize;
        let pos = offsets[group_id];
        indices[pos] = row_idx as u64;
        offsets[group_id] += 1;
    }

    Ok((indices, ranges))
}

/// Splits a `Vec<(usize, usize)>` of ranges into two parallel `Vec<usize>` of starts and ends.
pub fn split_ranges(ranges: Vec<(usize, usize)>) -> (Vec<usize>, Vec<usize>) {
    ranges.into_iter().unzip()
}

/// Extracts each element of a slice as `Option<T>`, mapping NaN f64 values to `None`.
pub fn f64_option_values(values: &[f64]) -> Vec<Option<f64>> {
    values
        .iter()
        .map(|&v| if v.is_nan() { None } else { Some(v) })
        .collect()
}

/// Builds contiguous `(start, end)` ranges from a slice of values that has been sorted by an
/// index permutation, grouping consecutive equal values.
pub fn ranges_from_sorted_values<T: PartialEq>(
    values: &[T],
    indices: &[usize],
) -> Vec<(usize, usize)> {
    if indices.is_empty() {
        return Vec::new();
    }

    let mut ranges = Vec::new();
    let mut start = 0usize;
    for pos in 1..indices.len() {
        if values[indices[pos]] != values[indices[pos - 1]] {
            ranges.push((start, pos));
            start = pos;
        }
    }
    ranges.push((start, indices.len()));
    ranges
}

/// Computes the median of a mutable slice in-place using quickselect (O(n) average).
pub fn median_slice_in_place(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n.is_multiple_of(2) {
        let left_max = v[..mid].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (left_max + v[mid]) / 2.0
    } else {
        v[mid]
    }
}

pub fn validate_uid_len(n: usize, uid_len: usize) -> Result<(), String> {
    if n != uid_len {
        return Err(
            "uids, latitudes, longitudes, and timestamps must have the same length".to_string(),
        );
    }
    Ok(())
}

/// Are all values finite -- no NaN, no infinity?
///
/// This is the precondition the `presorted` kernels rely on. They sum
/// coordinates directly, with no per-row validity test, so a single NaN
/// silently poisons a whole group's result; the `indexed` kernels instead skip
/// invalid rows. Callers choosing between the two must therefore establish this
/// first, and it has to be cheap enough not to eat the fast path's winnings:
/// `pyarrow`'s `any(is_nan(...))` materializes an `n`-element boolean array and
/// measured ~11ms across two 4M-row columns, against ~0.3ms here.
///
/// Branchless, so it vectorizes to an OR-reduction of compares, and chunked so
/// a column that fails does not read to the end.
pub fn all_finite(values: &[f64]) -> bool {
    const CHUNK: usize = 1 << 13;
    values.par_chunks(CHUNK).all(|chunk| {
        let mut bad = 0u8;
        for &value in chunk {
            bad |= !value.is_finite() as u8;
        }
        bad == 0
    })
}

#[cfg(test)]
mod tests {
    use super::all_finite;

    #[test]
    fn all_finite_accepts_only_real_numbers() {
        assert!(all_finite(&[]));
        assert!(all_finite(&[0.0, -1.5, 1e300]));
        assert!(!all_finite(&[0.0, f64::NAN]));
        assert!(!all_finite(&[f64::INFINITY]));
        assert!(!all_finite(&[f64::NEG_INFINITY, 1.0]));
    }

    #[test]
    fn all_finite_finds_a_late_value_across_chunks() {
        let mut values = vec![1.0f64; 200_000];
        assert!(all_finite(&values));
        let last = values.len() - 1;
        values[last] = f64::NAN;
        assert!(!all_finite(&values));
    }
}

/// Debug-build check for kernels that write results through raw pointers from several threads:
/// every row index may appear at most once and must be in bounds, otherwise two users would
/// write to the same slot (a data race).
pub fn debug_assert_unique_indices(n: usize, indices: &[usize]) {
    if cfg!(debug_assertions) {
        let mut seen = vec![false; n];
        for &idx in indices {
            assert!(idx < n, "row index {idx} is out of bounds for {n} rows");
            assert!(
                !seen[idx],
                "row index {idx} appears more than once; per-user writes would overlap"
            );
            seen[idx] = true;
        }
    }
}

/// Debug-build check that per-user ranges are in bounds and do not overlap.
pub fn debug_assert_disjoint_ranges(n: usize, ranges: &[(usize, usize)]) {
    if cfg!(debug_assertions) {
        let mut sorted: Vec<(usize, usize)> = ranges.to_vec();
        sorted.sort_unstable();
        let mut previous_end = 0usize;
        for (start, end) in sorted {
            assert!(
                start <= end && end <= n,
                "range ({start}, {end}) is invalid for {n} rows"
            );
            assert!(
                start >= previous_end,
                "range ({start}, {end}) overlaps a previous range"
            );
            previous_end = end;
        }
    }
}
