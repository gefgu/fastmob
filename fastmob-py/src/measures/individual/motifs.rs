use arrow_array::{Array, ArrayRef, LargeStringArray, StringArray, StringViewArray, UInt16Array};
use fastmob_core::measures::individual::motifs::{
    DailyMotifOptions, canonical_adjacency_form as core_canonical_adjacency_form,
    compute_daily_motifs_indexed_joined_with_options as core_compute_daily_motifs_indexed_joined,
    compute_daily_motifs_indexed_with_options as core_compute_daily_motifs_indexed,
    compute_daily_motifs_presorted_joined_with_options as core_compute_daily_motifs_presorted_joined,
    compute_daily_motifs_presorted_with_options as core_compute_daily_motifs_presorted,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::{PyArray as ArrowPyArray, PyChunkedArray};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::{
    arrow_usize_values, arrow_values, as_f64_array, as_timestamp_us_array, as_u16_array,
    as_u32_array, as_u64_array, i32_results_into_arrow, i64_results_into_arrow, into_arrow,
    u64_from_usize, u64_results_into_arrow,
};

/// Canonical integer id of a small directed graph, equal for isomorphic graphs.
#[pyfunction]
pub fn canonical_adjacency_form(n_nodes: u32, edges: Vec<(u32, u32)>) -> PyResult<i64> {
    core_canonical_adjacency_form(n_nodes, edges).map_err(PyValueError::new_err)
}

/// `(user_indices, dates, motifs)`, one row per user and day.
type DailyMotifsPy = (ArrowPyArray, ArrowPyArray, ArrowPyArray);

fn motif_result(
    result: Result<(Vec<usize>, Vec<i32>, Vec<i64>), String>,
) -> PyResult<DailyMotifsPy> {
    let (users, dates, motifs) = result.map_err(PyValueError::new_err)?;
    Ok((
        u64_results_into_arrow(u64_from_usize(users)),
        i32_results_into_arrow(dates),
        i64_results_into_arrow(motifs),
    ))
}

// ---------------------------------------------------------------------------
// Purpose labels to `u16` codes
// ---------------------------------------------------------------------------

/// One chunk of the purpose column, in any of Arrow's three string layouts.
enum PurposeChunk {
    Utf8(StringArray),
    LargeUtf8(LargeStringArray),
    Utf8View(StringViewArray),
}

/// Run `$body` with `$values` bound to the concrete array inside a [`PurposeChunk`].
macro_rules! with_strings {
    ($chunk:expr, $values:ident => $body:expr) => {
        match $chunk {
            PurposeChunk::Utf8($values) => $body,
            PurposeChunk::LargeUtf8($values) => $body,
            PurposeChunk::Utf8View($values) => $body,
        }
    };
}

impl PurposeChunk {
    fn try_new(array: &ArrayRef) -> PyResult<Self> {
        if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
            return Ok(Self::Utf8(values.clone()));
        }
        if let Some(values) = array.as_any().downcast_ref::<LargeStringArray>() {
            return Ok(Self::LargeUtf8(values.clone()));
        }
        if let Some(values) = array.as_any().downcast_ref::<StringViewArray>() {
            return Ok(Self::Utf8View(values.clone()));
        }
        Err(PyValueError::new_err(format!(
            "expected string Arrow chunks for purposes, got {}",
            array.data_type()
        )))
    }

    fn len(&self) -> usize {
        with_strings!(self, values => values.len())
    }

    /// Each distinct label (and null) with the first row it appears on.
    fn discover(&self, offset: usize) -> FirstSeen {
        with_strings!(self, values => discover_purposes(values.len(), offset, |index| {
            values.is_valid(index).then(|| values.value(index))
        }))
    }

    fn encode(&self, mapping: &FxHashMap<String, u16>, null_code: Option<u16>) -> Vec<u16> {
        with_strings!(self, values => encode_purpose_chunk(values.len(), mapping, null_code, |index| {
            values.is_valid(index).then(|| values.value(index))
        }))
    }
}

/// The first row of each distinct label, and of the first null if there is one.
#[derive(Default)]
struct FirstSeen {
    labels: FxHashMap<String, usize>,
    null: Option<usize>,
}

impl FirstSeen {
    fn see_label(&mut self, label: String, row: usize) {
        self.labels
            .entry(label)
            .and_modify(|first| *first = (*first).min(row))
            .or_insert(row);
    }

    fn see_null(&mut self, row: usize) {
        self.null = Some(self.null.map_or(row, |first| first.min(row)));
    }

    fn merge(mut self, other: Self) -> Self {
        for (label, row) in other.labels {
            self.see_label(label, row);
        }
        if let Some(row) = other.null {
            self.see_null(row);
        }
        self
    }
}

fn discover_purposes<'a, F>(len: usize, offset: usize, value_at: F) -> FirstSeen
where
    F: Fn(usize) -> Option<&'a str> + Sync,
{
    (0..len)
        .into_par_iter()
        .fold(FirstSeen::default, |mut seen, index| {
            match value_at(index) {
                Some(label) => seen.see_label(label.to_owned(), offset + index),
                None => seen.see_null(offset + index),
            }
            seen
        })
        .reduce(FirstSeen::default, FirstSeen::merge)
}

fn encode_purpose_chunk<'a, F>(
    len: usize,
    mapping: &FxHashMap<String, u16>,
    null_code: Option<u16>,
    value_at: F,
) -> Vec<u16>
where
    F: Fn(usize) -> Option<&'a str> + Sync,
{
    (0..len)
        .into_par_iter()
        .map(|index| match value_at(index) {
            Some(value) => mapping[value],
            None => null_code.expect("null purpose code must exist"),
        })
        .collect()
}

/// Encode purpose labels as `u16` codes in first-seen order (null gets its own code).
///
/// Returns `(codes, home_code, unmatched_code)`:
///
/// - `home_code` is the code of `"HOME"`, or `u16::MAX` when no row has it.
/// - `unmatched_code` is one past the last assigned code, for the joined kernels to use
///   when a location has no purpose.
#[pyfunction]
pub fn encode_motif_purposes(values: PyChunkedArray) -> PyResult<(ArrowPyArray, u16, u16)> {
    let chunks: Vec<PurposeChunk> = values
        .chunks()
        .iter()
        .map(PurposeChunk::try_new)
        .collect::<PyResult<_>>()?;
    let mut seen = FirstSeen::default();
    let mut offset = 0;
    for chunk in &chunks {
        seen = seen.merge(chunk.discover(offset));
        offset += chunk.len();
    }

    let mut groups: Vec<(Option<String>, usize)> = seen
        .labels
        .into_iter()
        .map(|(label, row)| (Some(label), row))
        .collect();
    if let Some(row) = seen.null {
        groups.push((None, row));
    }
    groups.sort_unstable_by_key(|(_, row)| *row);
    if groups.len() >= u16::MAX as usize {
        return Err(PyValueError::new_err(
            "motif purpose encoding supports at most 65,534 distinct values",
        ));
    }
    // At most 65,534, so it never collides with `home_code`'s `u16::MAX` "not found".
    let unmatched_code = groups.len() as u16;

    let mut mapping = FxHashMap::default();
    let mut null_code = None;
    for (code, (value, _)) in groups.into_iter().enumerate() {
        if let Some(value) = value {
            mapping.insert(value, code as u16);
        } else {
            null_code = Some(code as u16);
        }
    }
    let home_code = mapping.get("HOME").copied().unwrap_or(u16::MAX);
    let mut codes = Vec::with_capacity(offset);
    for chunk in &chunks {
        codes.extend(chunk.encode(&mapping, null_code));
    }
    Ok((
        into_arrow(UInt16Array::from(codes)),
        home_code,
        unmatched_code,
    ))
}

// ---------------------------------------------------------------------------
// Daily motifs
// ---------------------------------------------------------------------------

/// Daily mobility motif of every user and day, rows reached through `indices`.
///
/// With `carry_over_previous_night`, a day starts at the place of the previous visit if that
/// visit lasted until 23:00 of the day before or later, instead of at the primary home.
#[pyfunction]
#[pyo3(signature = (location_codes, purpose_codes, start_timestamps, end_timestamps, durations, indices, ends, home_purpose_code, carry_over_previous_night=false))]
pub fn daily_motifs_indexed(
    py: Python<'_>,
    location_codes: ArrowPyArray,
    purpose_codes: ArrowPyArray,
    start_timestamps: ArrowPyArray,
    end_timestamps: ArrowPyArray,
    durations: Option<ArrowPyArray>,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    home_purpose_code: u16,
    carry_over_previous_night: bool,
) -> PyResult<DailyMotifsPy> {
    let options = DailyMotifOptions::default().carry_over_previous_night(carry_over_previous_night);
    let location_codes = as_u32_array(location_codes, "location_codes")?;
    let purpose_codes = as_u16_array(purpose_codes, "purpose_codes")?;
    let starts = as_timestamp_us_array(start_timestamps, "start_timestamps")?;
    let ends_ts = as_timestamp_us_array(end_timestamps, "end_timestamps")?;
    let durations = durations
        .map(|d| as_f64_array(d, "durations"))
        .transpose()?;
    let duration_values = durations.as_ref().map(arrow_values);
    let indices = as_u64_array(indices, "indices")?;
    let ends = as_u64_array(ends, "ends")?;
    let index_values = arrow_usize_values(&indices);
    let end_values = arrow_usize_values(&ends);
    let result = py.detach(|| {
        core_compute_daily_motifs_indexed(
            arrow_values(&location_codes),
            arrow_values(&purpose_codes),
            arrow_values(&starts),
            arrow_values(&ends_ts),
            duration_values,
            index_values,
            end_values,
            home_purpose_code,
            options,
        )
    });
    motif_result(result)
}

/// [`daily_motifs_indexed`] when each user's rows are contiguous.
#[pyfunction]
#[pyo3(signature = (location_codes, purpose_codes, start_timestamps, end_timestamps, durations, ends, home_purpose_code, carry_over_previous_night=false))]
pub fn daily_motifs_presorted(
    py: Python<'_>,
    location_codes: ArrowPyArray,
    purpose_codes: ArrowPyArray,
    start_timestamps: ArrowPyArray,
    end_timestamps: ArrowPyArray,
    durations: Option<ArrowPyArray>,
    ends: ArrowPyArray,
    home_purpose_code: u16,
    carry_over_previous_night: bool,
) -> PyResult<DailyMotifsPy> {
    let options = DailyMotifOptions::default().carry_over_previous_night(carry_over_previous_night);
    let location_codes = as_u32_array(location_codes, "location_codes")?;
    let purpose_codes = as_u16_array(purpose_codes, "purpose_codes")?;
    let starts = as_timestamp_us_array(start_timestamps, "start_timestamps")?;
    let ends_ts = as_timestamp_us_array(end_timestamps, "end_timestamps")?;
    let durations = durations
        .map(|d| as_f64_array(d, "durations"))
        .transpose()?;
    let duration_values = durations.as_ref().map(arrow_values);
    let ends = as_u64_array(ends, "ends")?;
    let end_values = arrow_usize_values(&ends);
    let result = py.detach(|| {
        core_compute_daily_motifs_presorted(
            arrow_values(&location_codes),
            arrow_values(&purpose_codes),
            arrow_values(&starts),
            arrow_values(&ends_ts),
            duration_values,
            end_values,
            home_purpose_code,
            options,
        )
    });
    motif_result(result)
}

// ---------------------------------------------------------------------------
// Daily motifs, joining purposes from a Locations table
// ---------------------------------------------------------------------------

/// Build the `(user_idx, location_code) -> purpose_code` lookup from three columns with one
/// row per `(uid, location_id)`. A repeated key keeps its last value.
///
/// Sequential on purpose: this table is far smaller than the visits table it serves.
fn build_purpose_lookup(
    user_idx: ArrowPyArray,
    location_code: ArrowPyArray,
    purpose_code: ArrowPyArray,
) -> PyResult<FxHashMap<(u32, u32), u16>> {
    let user_idx = as_u32_array(user_idx, "user_idx")?;
    let location_code = as_u32_array(location_code, "location_code")?;
    let purpose_code = as_u16_array(purpose_code, "purpose_code")?;
    let user_idx_values = arrow_values(&user_idx);
    let location_code_values = arrow_values(&location_code);
    let purpose_code_values = arrow_values(&purpose_code);
    let mut lookup: FxHashMap<(u32, u32), u16> =
        FxHashMap::with_capacity_and_hasher(user_idx_values.len(), Default::default());
    for i in 0..user_idx_values.len() {
        lookup.insert(
            (user_idx_values[i], location_code_values[i]),
            purpose_code_values[i],
        );
    }
    Ok(lookup)
}

/// [`daily_motifs_indexed`] without a `purpose_codes` column: each row's purpose is looked up
/// by `(user, location_code)` in the three `lookup_*` columns.
#[pyfunction]
#[pyo3(signature = (location_codes, start_timestamps, end_timestamps, durations, lookup_user_idx, lookup_location_code, lookup_purpose_code, indices, ends, home_purpose_code, unmatched_purpose_code, carry_over_previous_night=false))]
pub fn daily_motifs_indexed_joined(
    py: Python<'_>,
    location_codes: ArrowPyArray,
    start_timestamps: ArrowPyArray,
    end_timestamps: ArrowPyArray,
    durations: Option<ArrowPyArray>,
    lookup_user_idx: ArrowPyArray,
    lookup_location_code: ArrowPyArray,
    lookup_purpose_code: ArrowPyArray,
    indices: ArrowPyArray,
    ends: ArrowPyArray,
    home_purpose_code: u16,
    unmatched_purpose_code: u16,
    carry_over_previous_night: bool,
) -> PyResult<DailyMotifsPy> {
    let options = DailyMotifOptions::default().carry_over_previous_night(carry_over_previous_night);
    let location_codes = as_u32_array(location_codes, "location_codes")?;
    let starts = as_timestamp_us_array(start_timestamps, "start_timestamps")?;
    let ends_ts = as_timestamp_us_array(end_timestamps, "end_timestamps")?;
    let durations = durations
        .map(|d| as_f64_array(d, "durations"))
        .transpose()?;
    let duration_values = durations.as_ref().map(arrow_values);
    let indices = as_u64_array(indices, "indices")?;
    let ends = as_u64_array(ends, "ends")?;
    let index_values = arrow_usize_values(&indices);
    let end_values = arrow_usize_values(&ends);
    let lookup = build_purpose_lookup(lookup_user_idx, lookup_location_code, lookup_purpose_code)?;
    let result = py.detach(|| {
        core_compute_daily_motifs_indexed_joined(
            arrow_values(&location_codes),
            arrow_values(&starts),
            arrow_values(&ends_ts),
            duration_values,
            index_values,
            end_values,
            home_purpose_code,
            &lookup,
            unmatched_purpose_code,
            options,
        )
    });
    motif_result(result)
}

/// [`daily_motifs_indexed_joined`] when each user's rows are contiguous.
#[pyfunction]
#[pyo3(signature = (location_codes, start_timestamps, end_timestamps, durations, lookup_user_idx, lookup_location_code, lookup_purpose_code, ends, home_purpose_code, unmatched_purpose_code, carry_over_previous_night=false))]
pub fn daily_motifs_presorted_joined(
    py: Python<'_>,
    location_codes: ArrowPyArray,
    start_timestamps: ArrowPyArray,
    end_timestamps: ArrowPyArray,
    durations: Option<ArrowPyArray>,
    lookup_user_idx: ArrowPyArray,
    lookup_location_code: ArrowPyArray,
    lookup_purpose_code: ArrowPyArray,
    ends: ArrowPyArray,
    home_purpose_code: u16,
    unmatched_purpose_code: u16,
    carry_over_previous_night: bool,
) -> PyResult<DailyMotifsPy> {
    let options = DailyMotifOptions::default().carry_over_previous_night(carry_over_previous_night);
    let location_codes = as_u32_array(location_codes, "location_codes")?;
    let starts = as_timestamp_us_array(start_timestamps, "start_timestamps")?;
    let ends_ts = as_timestamp_us_array(end_timestamps, "end_timestamps")?;
    let durations = durations
        .map(|d| as_f64_array(d, "durations"))
        .transpose()?;
    let duration_values = durations.as_ref().map(arrow_values);
    let ends = as_u64_array(ends, "ends")?;
    let end_values = arrow_usize_values(&ends);
    let lookup = build_purpose_lookup(lookup_user_idx, lookup_location_code, lookup_purpose_code)?;
    let result = py.detach(|| {
        core_compute_daily_motifs_presorted_joined(
            arrow_values(&location_codes),
            arrow_values(&starts),
            arrow_values(&ends_ts),
            duration_values,
            end_values,
            home_purpose_code,
            &lookup,
            unmatched_purpose_code,
            options,
        )
    });
    motif_result(result)
}
