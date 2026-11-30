//! Reduction of segmented cell coverage into ordinal revisit statistics.

use std::collections::HashMap;
use std::mem::size_of;
use std::ops::Range;

use rayon::prelude::*;

use crate::error::{NativeError, NativeResult};
use crate::ring;

fn validate_run_sources(
    cell_arrays: &[&[u64]],
    offset_arrays: &[&[u64]],
    resolution: u8,
    minimum_sources: usize,
) -> Result<usize, String> {
    if minimum_sources == 0 {
        return Err("minimum_sources must be at least 1.".to_owned());
    }
    if resolution > ring::MAX_RESOLUTION {
        return Err(format!(
            "resolution must be between 0 and {}.",
            ring::MAX_RESOLUTION
        ));
    }
    if cell_arrays.is_empty() {
        return Err("revisit() requires at least one coverage source.".to_owned());
    }
    // Both the dense and sparse accumulators track segments and source counts
    // in `u32`, so reject anything that would truncate rather than returning a
    // silently wrong result. Reaching either bound needs tens of gigabytes of
    // offsets, so no admissible input is refused here.
    if minimum_sources > u32::MAX as usize {
        return Err("minimum_sources must fit in 32 bits.".to_owned());
    }
    if cell_arrays.len() != offset_arrays.len() {
        return Err(
            "cell_arrays and offset_arrays must contain the same number of sources.".to_owned(),
        );
    }

    // Every source is a `Coverage`, which validates its cells and offsets once
    // at construction, so the per-hit scans have already run. That does not
    // carry over to the native entry point, which any caller can reach with
    // arbitrary arrays, and the offsets are indexed directly by
    // `segment_slices`. Revalidate them: the cost is one pass over the
    // offsets, negligible beside the per-hit work that follows. The far more
    // expensive per-hit cell scan stays skipped, because the accumulators
    // bound-check every cell they touch anyway.
    let mut segment_count = None;
    for (source, (&cells, &offsets)) in cell_arrays.iter().zip(offset_arrays).enumerate() {
        ring::validate_offsets(offsets, cells.len() as u64, &format!("sources[{source}]: "))?;
        let source_segment_count = offsets.len() - 1;
        if segment_count.is_some_and(|expected| expected != source_segment_count) {
            return Err(
                "All coverage sources must contain the same number of segments.".to_owned(),
            );
        }
        segment_count = Some(source_segment_count);
    }
    let segment_count = segment_count.expect("at least one source was validated");
    if segment_count > u32::MAX as usize {
        return Err("coverage sources must contain fewer than 2^32 segments.".to_owned());
    }
    Ok(segment_count)
}

// This cap covers the fixed state array, measured against the accumulator the
// caller actually allocates. Because HEALPix cell counts quadruple, the largest
// admitted grid is resolution 9: 72 MiB of 24-byte statistics state, leaving
// headroom for the touched-cell indices (at most one per cell).
const DENSE_STATE_MAX_BYTES: usize = 128 * 1024 * 1024;
const DENSE_MINIMUM_WORK_DIVISOR: usize = 8;
const MAX_CACHED_ROWS: usize = 1 << 17;

fn dense_state_length(resolution: u8, total_hits: usize, element_bytes: usize) -> Option<usize> {
    let cell_count = usize::try_from(ring::raw_cell_count(resolution)).ok()?;
    let state_bytes = cell_count.checked_mul(element_bytes)?;
    if state_bytes > DENSE_STATE_MAX_BYTES {
        return None;
    }
    // Dense grids only amortize zero-initializing the state array when the
    // call contains enough hit-processing work. Repeated hits still count as
    // work here; this is deliberately not an estimate of spatial density.
    if total_hits < cell_count.div_ceil(DENSE_MINIMUM_WORK_DIVISOR) {
        return None;
    }
    Some(cell_count)
}

fn try_dense_states<S: Copy>(cell_count: usize, empty: S) -> Option<Vec<S>> {
    let mut states = Vec::new();
    states.try_reserve_exact(cell_count).ok()?;
    states.resize(cell_count, empty);
    Some(states)
}

/// The validated coverage sources, addressed one segment at a time.
///
/// Every source shares the segment axis, so a segment is the concatenation of
/// each source's cells between its own consecutive offsets.
#[derive(Clone, Copy)]
struct SegmentedSources<'a> {
    cell_arrays: &'a [&'a [u64]],
    offset_arrays: &'a [&'a [u64]],
}

impl<'a> SegmentedSources<'a> {
    fn new(cell_arrays: &'a [&'a [u64]], offset_arrays: &'a [&'a [u64]]) -> Self {
        Self {
            cell_arrays,
            offset_arrays,
        }
    }

    /// One slice of cell hits per source for `segment`.
    ///
    /// Slices rather than individual cells: callers keep their own plain inner
    /// loop, so a fallible body still propagates straight to their epilogue
    /// and the hot per-hit path carries no closure call or error value.
    fn segment_slices(&self, segment: usize) -> impl Iterator<Item = &'a [u64]> + '_ {
        self.cell_arrays
            .iter()
            .zip(self.offset_arrays)
            .map(move |(&cells, &offsets)| {
                &cells[offsets[segment] as usize..offsets[segment + 1] as usize]
            })
    }
}

/// Reject a cell that no grid at `resolution` can contain.
///
/// `Coverage` validates its cells once and exposes them read-only, so these
/// reductions do not rescan the hits. That read-only flag is not a guarantee:
/// the arrays own their data, so Python can reset it and mutate them
/// afterwards. The bound below is therefore the one the accumulators would
/// enforce anyway, reported as invalid input rather than as a panic.
fn invalid_source_cell(cell: u64, resolution: u8) -> NativeError {
    ring::invalid_cell_message(cell, resolution, "sources").into()
}

/// Fold one segment of every source into the dense interval counters, listing
/// every cell the segment touched.
///
/// This is the hit-rate-bound half of the dense reduction: what a qualifying
/// cell then means is reduction-specific, so the caller walks `touched` itself
/// and clears it. `touched` is caller-owned scratch so a two-pass caller keeps
/// its capacity across passes. The counter stops climbing once the threshold is
/// reached, so it cannot overflow however many sources repeat a cell.
fn accumulate_dense_segment(
    sources: SegmentedSources<'_>,
    segment: usize,
    minimum_sources: u32,
    states: &mut [StatsState],
    touched: &mut Vec<usize>,
    resolution: u8,
    out_of_memory: fn() -> NativeError,
) -> NativeResult<()> {
    for cells in sources.segment_slices(segment) {
        for &cell in cells {
            let index = cell as usize;
            // `states` spans the whole grid, so this is the bounds check the
            // slice index would run regardless; taking it as an `Option` only
            // changes where the failure goes.
            let Some(state) = states.get_mut(index) else {
                return Err(invalid_source_cell(cell, resolution));
            };
            let cell = index;
            let count = state.interval_count;
            if count == 0 {
                if touched.len() == touched.capacity() {
                    touched.try_reserve(1).map_err(|_| out_of_memory())?;
                }
                touched.push(cell);
            }
            if count < minimum_sources {
                state.interval_count = count + 1;
            }
        }
    }
    Ok(())
}

/// Count, for one segment, how many sources contain each observed cell.
///
/// The map only grows for a genuinely new key, so a repeated cell never
/// enlarges it. Each source contributes a cell at most once per segment, so a
/// count cannot exceed the number of sources; saturating keeps the counter
/// inside `u32` without a bound that any admissible input could reach.
///
/// A map-keyed accumulator has no bound of its own to lean on, so unlike the
/// dense path it must compare against the grid explicitly. One comparison per
/// hit is negligible beside the hash probe that follows it, and without it a
/// mutated `Coverage` would index outside the grid rather than report an error.
///
/// That check bounds the keys, not the counts. A `Coverage` mutated to repeat a
/// cell within one source would inflate that cell's count here, and detecting it
/// would cost a per-source set on every segment. `Coverage` forbids it, so this
/// is where the trust stops: mutation is caught when it would corrupt memory or
/// escape the grid, not when it would only make a count wrong.
fn count_sparse_segment(
    sources: SegmentedSources<'_>,
    segment: usize,
    interval_counts: &mut HashMap<u64, u32>,
    cell_count: u64,
    resolution: u8,
    out_of_memory: fn() -> NativeError,
) -> NativeResult<()> {
    for cells in sources.segment_slices(segment) {
        for &cell in cells {
            if cell >= cell_count {
                return Err(invalid_source_cell(cell, resolution));
            }
            if interval_counts.len() == interval_counts.capacity()
                && !interval_counts.contains_key(&cell)
            {
                interval_counts
                    .try_reserve(1)
                    .map_err(|_| out_of_memory())?;
            }
            let count = interval_counts.entry(cell).or_insert(0);
            *count = count.saturating_add(1);
        }
    }
    Ok(())
}

pub(crate) struct RevisitStats {
    pub(crate) cells: Vec<u64>,
    pub(crate) run_counts: Vec<u64>,
    pub(crate) internal_gap_steps_sum: Vec<u64>,
    pub(crate) maximum_internal_gap_steps: Vec<u64>,
    pub(crate) first_start: Vec<u64>,
    pub(crate) last_stop: Vec<u64>,
}

/// Per-cell accumulator for one streaming pass over the segment axis.
///
/// `last_stop` is the exclusive end of the most recent visit. Zero marks a
/// cell that has not qualified yet.
///
/// Every counter is 32-bit because `validate_run_sources` rejects more than
/// `u32::MAX` segments: a cell cannot hold more runs than there are segments,
/// and its internal gaps are disjoint subintervals of the segment axis, so
/// their total cannot exceed it either. Keeping the accumulator at 24 rather
/// than 32 bytes shrinks both the dense grid and the sparse map.
#[derive(Clone, Copy)]
struct StatsState {
    interval_count: u32,
    last_stop: u32,
    run_count: u32,
    first_start: u32,
    gap_sum: u32,
    max_gap: u32,
}

impl StatsState {
    const EMPTY: Self = Self {
        interval_count: 0,
        last_stop: 0,
        run_count: 0,
        first_start: 0,
        gap_sum: 0,
        max_gap: 0,
    };

    /// Fold one qualifying segment into the cell, opening or extending a run.
    fn observe(&mut self, segment: u32) {
        let stop = segment + 1;
        if self.last_stop == stop {
            return;
        }
        if self.last_stop == 0 {
            self.first_start = segment;
            self.run_count = 1;
        } else if self.last_stop < segment {
            let gap = segment - self.last_stop;
            self.gap_sum += gap;
            self.max_gap = self.max_gap.max(gap);
            self.run_count += 1;
        }
        self.last_stop = stop;
    }
}

/// Per-cell accumulator for union (`minimum_sources == 1`) streaming passes,
/// omitting the unused `interval_count` field. Forms a monoid under
/// chronological merge, allowing workers to process disjoint time slices
/// independently without bounds-caching or binary searches.
trait RunAccumulator: Copy + Send + Sync {
    const EMPTY: Self;
    fn observe(&mut self, segment: u32);
    fn merge(&mut self, next: Self);
    fn is_observed(&self) -> bool;
    fn to_values(&self) -> [u64; 5];
}

#[derive(Clone, Copy)]
struct UnionState16 {
    last_stop: u16,
    run_count: u16,
    first_start: u16,
    gap_sum: u16,
    max_gap: u16,
}

impl RunAccumulator for UnionState16 {
    const EMPTY: Self = Self {
        last_stop: 0,
        run_count: 0,
        first_start: 0,
        gap_sum: 0,
        max_gap: 0,
    };

    #[inline(always)]
    fn observe(&mut self, segment: u32) {
        let segment = segment as u16;
        let stop = segment + 1;
        let last = self.last_stop;
        if last == stop {
            return;
        }
        if last == 0 {
            self.first_start = segment;
            self.run_count = 1;
        } else if last < segment {
            let gap = segment - last;
            self.gap_sum += gap;
            self.max_gap = self.max_gap.max(gap);
            self.run_count += 1;
        }
        self.last_stop = stop;
    }

    #[inline(always)]
    fn merge(&mut self, next: Self) {
        if next.last_stop == 0 {
            return;
        }
        if self.last_stop == 0 {
            *self = next;
            return;
        }
        if next.first_start > self.last_stop {
            let gap = next.first_start - self.last_stop;
            self.gap_sum += gap + next.gap_sum;
            self.max_gap = self.max_gap.max(next.max_gap).max(gap);
            self.run_count += next.run_count;
        } else {
            self.gap_sum += next.gap_sum;
            self.max_gap = self.max_gap.max(next.max_gap);
            self.run_count += next.run_count - 1;
        }
        self.last_stop = next.last_stop;
    }

    #[inline(always)]
    fn is_observed(&self) -> bool {
        self.last_stop != 0
    }

    #[inline(always)]
    fn to_values(&self) -> [u64; 5] {
        [
            u64::from(self.run_count),
            u64::from(self.gap_sum),
            u64::from(self.max_gap),
            u64::from(self.first_start),
            u64::from(self.last_stop),
        ]
    }
}

#[derive(Clone, Copy)]
struct UnionState32 {
    last_stop: u32,
    run_count: u32,
    first_start: u32,
    gap_sum: u32,
    max_gap: u32,
}

impl RunAccumulator for UnionState32 {
    const EMPTY: Self = Self {
        last_stop: 0,
        run_count: 0,
        first_start: 0,
        gap_sum: 0,
        max_gap: 0,
    };

    #[inline(always)]
    fn observe(&mut self, segment: u32) {
        let stop = segment + 1;
        let last = self.last_stop;
        if last == stop {
            return;
        }
        if last == 0 {
            self.first_start = segment;
            self.run_count = 1;
        } else if last < segment {
            let gap = segment - last;
            self.gap_sum += gap;
            self.max_gap = self.max_gap.max(gap);
            self.run_count += 1;
        }
        self.last_stop = stop;
    }

    #[inline(always)]
    fn merge(&mut self, next: Self) {
        if next.last_stop == 0 {
            return;
        }
        if self.last_stop == 0 {
            *self = next;
            return;
        }
        if next.first_start > self.last_stop {
            let gap = next.first_start - self.last_stop;
            self.gap_sum += gap + next.gap_sum;
            self.max_gap = self.max_gap.max(next.max_gap).max(gap);
            self.run_count += next.run_count;
        } else {
            self.gap_sum += next.gap_sum;
            self.max_gap = self.max_gap.max(next.max_gap);
            self.run_count += next.run_count - 1;
        }
        self.last_stop = next.last_stop;
    }

    #[inline(always)]
    fn is_observed(&self) -> bool {
        self.last_stop != 0
    }

    #[inline(always)]
    fn to_values(&self) -> [u64; 5] {
        [
            u64::from(self.run_count),
            u64::from(self.gap_sum),
            u64::from(self.max_gap),
            u64::from(self.first_start),
            u64::from(self.last_stop),
        ]
    }
}

impl RunAccumulator for StatsState {
    const EMPTY: Self = Self::EMPTY;

    #[inline(always)]
    fn observe(&mut self, segment: u32) {
        StatsState::observe(self, segment);
    }

    #[inline(always)]
    fn merge(&mut self, next: Self) {
        if next.last_stop == 0 {
            return;
        }
        if self.last_stop == 0 {
            *self = next;
            return;
        }
        if next.first_start > self.last_stop {
            let gap = next.first_start - self.last_stop;
            self.gap_sum += gap + next.gap_sum;
            self.max_gap = self.max_gap.max(next.max_gap).max(gap);
            self.run_count += next.run_count;
        } else {
            self.gap_sum += next.gap_sum;
            self.max_gap = self.max_gap.max(next.max_gap);
            self.run_count += next.run_count - 1;
        }
        self.last_stop = next.last_stop;
    }

    #[inline(always)]
    fn is_observed(&self) -> bool {
        self.run_count != 0
    }

    #[inline(always)]
    fn to_values(&self) -> [u64; 5] {
        [
            u64::from(self.run_count),
            u64::from(self.gap_sum),
            u64::from(self.max_gap),
            u64::from(self.first_start),
            u64::from(self.last_stop),
        ]
    }
}

fn stats_out_of_memory_error() -> NativeError {
    NativeError::out_of_memory("Revisit statistics are too large to fit in memory.")
}

fn push_stats(out: &mut RevisitStats, cell: u64, state: &StatsState) {
    out.cells.push(cell);
    out.run_counts.push(u64::from(state.run_count));
    out.internal_gap_steps_sum.push(u64::from(state.gap_sum));
    out.maximum_internal_gap_steps
        .push(u64::from(state.max_gap));
    out.first_start.push(u64::from(state.first_start));
    out.last_stop.push(u64::from(state.last_stop));
}

/// Statistics output sized for the exact number of observed cells, so the
/// per-cell pushes cannot allocate and cannot fail late.
fn stats_with_capacity(cell_count: usize) -> NativeResult<RevisitStats> {
    let mut out = empty_stats();
    for vector in [
        &mut out.cells,
        &mut out.run_counts,
        &mut out.internal_gap_steps_sum,
        &mut out.maximum_internal_gap_steps,
        &mut out.first_start,
        &mut out.last_stop,
    ] {
        vector
            .try_reserve_exact(cell_count)
            .map_err(|_| stats_out_of_memory_error())?;
    }
    Ok(out)
}

const STATS_BAND_CELLS: usize = 1 << 14;
// Keep per-worker monoid copies small enough to stay inside L3 cache and avoid
// multi-megabyte OS page-fault and merge overhead on each call.
const MONOID_MAX_BYTES: usize = 8 * 1024 * 1024;

fn write_dense_stats<S: RunAccumulator>(
    states: &[S],
    counts: &[usize],
    parallel: bool,
) -> NativeResult<RevisitStats> {
    let total = counts.iter().sum();
    let mut out = stats_with_capacity(total)?;
    let mut rest = [
        &mut out.cells,
        &mut out.run_counts,
        &mut out.internal_gap_steps_sum,
        &mut out.maximum_internal_gap_steps,
        &mut out.first_start,
        &mut out.last_stop,
    ]
    .map(|values| &mut values.spare_capacity_mut()[..total]);
    let mut pieces = Vec::new();
    pieces
        .try_reserve_exact(counts.len())
        .map_err(|_| stats_out_of_memory_error())?;
    for (band, (states, &count)) in states.chunks(STATS_BAND_CELLS).zip(counts).enumerate() {
        let outputs = rest.each_mut().map(|values| {
            let (head, tail) = std::mem::take(values).split_at_mut(count);
            *values = tail;
            head
        });
        pieces.push((band * STATS_BAND_CELLS, states, outputs));
    }
    let write = |(first, states, outputs): (usize, &[S], [&mut [_]; 6])| {
        if outputs[0].len() == states.len() {
            for (slot, s) in states.iter().enumerate() {
                let [run_count, gap_sum, max_gap, first_start, last_stop] = s.to_values();
                outputs[0][slot] = std::mem::MaybeUninit::new((first + slot) as u64);
                outputs[1][slot] = std::mem::MaybeUninit::new(run_count);
                outputs[2][slot] = std::mem::MaybeUninit::new(gap_sum);
                outputs[3][slot] = std::mem::MaybeUninit::new(max_gap);
                outputs[4][slot] = std::mem::MaybeUninit::new(first_start);
                outputs[5][slot] = std::mem::MaybeUninit::new(last_stop);
            }
            return;
        }
        let observed = states.iter().enumerate().filter(|(_, s)| s.is_observed());
        for (slot, (offset, s)) in observed.enumerate() {
            let [run_count, gap_sum, max_gap, first_start, last_stop] = s.to_values();
            outputs[0][slot] = std::mem::MaybeUninit::new((first + offset) as u64);
            outputs[1][slot] = std::mem::MaybeUninit::new(run_count);
            outputs[2][slot] = std::mem::MaybeUninit::new(gap_sum);
            outputs[3][slot] = std::mem::MaybeUninit::new(max_gap);
            outputs[4][slot] = std::mem::MaybeUninit::new(first_start);
            outputs[5][slot] = std::mem::MaybeUninit::new(last_stop);
        }
    };
    if parallel {
        pieces.into_par_iter().for_each(write);
    } else {
        pieces.into_iter().for_each(write);
    }
    for values in [
        &mut out.cells,
        &mut out.run_counts,
        &mut out.internal_gap_steps_sum,
        &mut out.maximum_internal_gap_steps,
        &mut out.first_start,
        &mut out.last_stop,
    ] {
        // SAFETY: each band wrote one value per observed cell to its own
        // disjoint piece, and the pieces tile the `total` reserved slots.
        unsafe { values.set_len(total) };
    }
    Ok(out)
}

/// Gather the observed cells of a dense grid, one band of cells per task.
/// The six outputs are fresh memory, so most of the cost is first-touch page
/// faults, which only overlap when the bands are written in parallel.
fn dense_stats<S: RunAccumulator>(states: &[S], parallel: bool) -> NativeResult<RevisitStats> {
    let observed = |band: &[S]| band.iter().filter(|s| s.is_observed()).count();
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(states.len().div_ceil(STATS_BAND_CELLS))
        .map_err(|_| stats_out_of_memory_error())?;
    if parallel {
        counts.par_extend(states.par_chunks(STATS_BAND_CELLS).map(observed));
    } else {
        counts.extend(states.chunks(STATS_BAND_CELLS).map(observed));
    }
    write_dense_stats(states, &counts, parallel)
}

/// Merge chronological per-worker grids into `parts[0]` and gather observed
/// cells in parallel bands without an extra full-grid pass.
fn merge_and_dense_stats<S: RunAccumulator>(
    mut parts: Vec<Vec<S>>,
    parallel: bool,
) -> NativeResult<RevisitStats> {
    let mut first = parts.remove(0);
    if parts.is_empty() {
        return dense_stats(&first, parallel);
    }
    let band_count = first.len().div_ceil(STATS_BAND_CELLS);
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(band_count)
        .map_err(|_| stats_out_of_memory_error())?;
    let merge_band = |(band_index, dst_band): (usize, &mut [S])| {
        let start = band_index * STATS_BAND_CELLS;
        let end = start + dst_band.len();
        for src in &parts {
            for (dst, &other) in dst_band.iter_mut().zip(&src[start..end]) {
                dst.merge(other);
            }
        }
        dst_band.iter().filter(|s| s.is_observed()).count()
    };
    if parallel {
        counts.par_extend(
            first
                .par_chunks_mut(STATS_BAND_CELLS)
                .enumerate()
                .map(merge_band),
        );
    } else {
        counts.extend(
            first
                .chunks_mut(STATS_BAND_CELLS)
                .enumerate()
                .map(merge_band),
        );
    }
    drop(parts);
    write_dense_stats(&first, &counts, parallel)
}

fn empty_stats() -> RevisitStats {
    RevisitStats {
        cells: Vec::new(),
        run_counts: Vec::new(),
        internal_gap_steps_sum: Vec::new(),
        maximum_internal_gap_steps: Vec::new(),
        first_start: Vec::new(),
        last_stop: Vec::new(),
    }
}

/// Cache row endpoints together so workers can skip distant footprints
/// without reading two cache lines from their cell lists.
fn cache_sorted_row_bounds(
    sources: SegmentedSources<'_>,
    start_segment: usize,
    cell_count: u32,
    bounds: &mut [(u32, u32)],
) -> bool {
    let source_count = sources.cell_arrays.len();
    bounds
        .par_chunks_mut(source_count)
        .enumerate()
        .all(|(i, rows)| {
            for (bounds, cells) in rows
                .iter_mut()
                .zip(sources.segment_slices(start_segment + i))
            {
                if let (Some(&first), Some(&last)) = (cells.first(), cells.last()) {
                    if last >= u64::from(cell_count) || !cells.is_sorted() {
                        return false;
                    }
                    *bounds = (first as u32, last as u32);
                } else {
                    *bounds = (u32::MAX, 0);
                }
            }
            true
        })
}

/// Replay the timeline in order on one thread, over the whole grid.
fn observe_all<S: RunAccumulator>(
    sources: SegmentedSources<'_>,
    segments: Range<usize>,
    states: &mut [S],
    resolution: u8,
) -> NativeResult<()> {
    let limit = states.len() as u64;
    for segment in segments {
        let bin = segment as u32;
        for (&cells, &offsets) in sources.cell_arrays.iter().zip(sources.offset_arrays) {
            let slice = &cells[offsets[segment] as usize..offsets[segment + 1] as usize];
            for &cell in slice {
                if cell >= limit {
                    return Err(invalid_source_cell(cell, resolution));
                }
                states[cell as usize].observe(bin);
            }
        }
    }
    Ok(())
}

/// Replay the timeline in order, giving each worker a disjoint band of cells.
fn observe_dense_union<S: RunAccumulator>(
    sources: SegmentedSources<'_>,
    segment_count: usize,
    states: &mut [S],
    resolution: u8,
    workers: usize,
) -> NativeResult<()> {
    let source_count = sources.cell_arrays.len();
    let fill = |first: u64,
                states: &mut [S],
                segments: Range<usize>,
                bounds: &[(u32, u32)]|
     -> NativeResult<()> {
        let stop = first + states.len() as u64;
        for (row, segment) in segments.enumerate() {
            let row_bounds = &bounds[row * source_count..(row + 1) * source_count];
            let bin = segment as u32;
            for (source, &(low, high)) in row_bounds.iter().enumerate() {
                if u64::from(high) < first || u64::from(low) >= stop {
                    continue;
                }
                let offsets = sources.offset_arrays[source];
                let mut cells = &sources.cell_arrays[source]
                    [offsets[segment] as usize..offsets[segment + 1] as usize];
                if u64::from(low) < first {
                    cells = &cells[cells.partition_point(|&c| c < first)..];
                }
                if u64::from(high) >= stop {
                    cells = &cells[..cells.partition_point(|&c| c < stop)];
                }
                for &cell in cells {
                    states[(cell - first) as usize].observe(bin);
                }
            }
        }
        Ok(())
    };
    // Native footprints are ordered. Imported rows may be unsorted, and an
    // out-of-grid hit must reach the validating loop rather than be trimmed.
    if workers <= 1 || segment_count == 0 {
        return observe_all(sources, 0..segment_count, states, resolution);
    }
    // Limit the endpoint cache to 1 MiB, or one segment for very many sources.
    let block_size = (MAX_CACHED_ROWS / source_count).max(1).min(segment_count);
    let Some(mut bounds) = try_dense_states(block_size * source_count, (0, 0)) else {
        return observe_all(sources, 0..segment_count, states, resolution);
    };
    let cell_count = u32::try_from(states.len()).expect("dense grid fits in u32");
    let chunk_size = states.len().div_ceil(workers);
    for start in (0..segment_count).step_by(block_size) {
        let segments = start..start.saturating_add(block_size).min(segment_count);
        let rows = &mut bounds[..segments.len() * source_count];
        if cache_sorted_row_bounds(sources, start, cell_count, rows) {
            states
                .par_chunks_mut(chunk_size)
                .enumerate()
                .try_for_each(|(i, states)| {
                    fill((i * chunk_size) as u64, states, segments.clone(), rows)
                })?;
        } else {
            observe_all(sources, segments, states, resolution)?;
        }
    }
    Ok(())
}

fn revisit_dense_union<S: RunAccumulator>(
    sources: SegmentedSources<'_>,
    segment_count: usize,
    total_hits: usize,
    cell_count: usize,
    resolution: u8,
) -> NativeResult<Option<RevisitStats>> {
    let state_bytes = cell_count.saturating_mul(size_of::<S>());
    let max_monoid = MONOID_MAX_BYTES / state_bytes.max(1);
    let parallel_worthwhile = total_hits >= 1 << 18 && segment_count >= 16;
    ring::run_with_parallelism(
        segment_count.div_ceil(64).max(1),
        parallel_worthwhile,
        None,
        |parallel| {
            let threads = if parallel {
                rayon::current_num_threads()
            } else {
                1
            };
            if parallel && max_monoid >= threads.clamp(2, 4) {
                let workers = threads.min(max_monoid).min(segment_count / 4).max(1);
                if workers >= 2 {
                    let chunk = segment_count.div_ceil(workers);
                    let count = segment_count.div_ceil(chunk);
                    let parts = ring::try_collect_indexed(count, true, |worker| {
                        let start = worker * chunk;
                        let end = (start + chunk).min(segment_count);
                        let mut states = Vec::new();
                        states
                            .try_reserve_exact(cell_count)
                            .map_err(|_| stats_out_of_memory_error())?;
                        states.resize(cell_count, S::EMPTY);
                        observe_all(sources, start..end, &mut states, resolution)?;
                        Ok::<_, NativeError>(states)
                    })?;
                    let parts = parts.into_iter().collect::<NativeResult<Vec<_>>>()?;
                    return merge_and_dense_stats(parts, true).map(Some);
                }
            }
            let mut states = Vec::new();
            if states.try_reserve_exact(cell_count).is_err() {
                return Ok(None);
            }
            let hits_per_row = total_hits / segment_count / sources.cell_arrays.len();
            let band_workers = if parallel && total_hits >= 1 << 20 && hits_per_row >= 8 {
                states.par_extend(rayon::iter::repeat_n(S::EMPTY, cell_count));
                threads.min(hits_per_row)
            } else {
                states.resize(cell_count, S::EMPTY);
                1
            };
            observe_dense_union(
                sources,
                segment_count,
                &mut states,
                resolution,
                band_workers,
            )?;
            let bands = cell_count.div_ceil(STATS_BAND_CELLS);
            dense_stats(&states, parallel && bands >= 4).map(Some)
        },
    )
}

pub(crate) fn revisit_stats(
    cell_arrays: &[&[u64]],
    offset_arrays: &[&[u64]],
    resolution: u8,
    minimum_sources: usize,
) -> NativeResult<RevisitStats> {
    let segment_count =
        validate_run_sources(cell_arrays, offset_arrays, resolution, minimum_sources)?;
    if minimum_sources > cell_arrays.len() || segment_count == 0 {
        return Ok(empty_stats());
    }
    let total_hits = cell_arrays
        .iter()
        .fold(0usize, |total, cells| total.saturating_add(cells.len()));
    if total_hits == 0 {
        return Ok(empty_stats());
    }
    let minimum_sources = minimum_sources as u32;
    let sources = SegmentedSources::new(cell_arrays, offset_arrays);

    // Dense state is a flat grid; sparse state is keyed by observed cell. Both
    // hold one accumulator per cell, never one per run.
    if minimum_sources == 1 {
        if segment_count < u16::MAX as usize {
            if let Some(cell_count) =
                dense_state_length(resolution, total_hits, size_of::<UnionState16>())
            {
                if let Some(stats) = revisit_dense_union::<UnionState16>(
                    sources,
                    segment_count,
                    total_hits,
                    cell_count,
                    resolution,
                )? {
                    return Ok(stats);
                }
            }
        } else if let Some(cell_count) =
            dense_state_length(resolution, total_hits, size_of::<UnionState32>())
        {
            if let Some(stats) = revisit_dense_union::<UnionState32>(
                sources,
                segment_count,
                total_hits,
                cell_count,
                resolution,
            )? {
                return Ok(stats);
            }
        }
    } else if let Some(cell_count) =
        dense_state_length(resolution, total_hits, size_of::<StatsState>())
    {
        let mut states = Vec::new();
        if states.try_reserve_exact(cell_count).is_ok() {
            states.resize(cell_count, StatsState::EMPTY);
            let mut touched: Vec<usize> = Vec::new();
            for segment in 0..segment_count {
                accumulate_dense_segment(
                    sources,
                    segment,
                    minimum_sources,
                    &mut states,
                    &mut touched,
                    resolution,
                    stats_out_of_memory_error,
                )?;
                let segment = segment as u32;
                for &cell in &touched {
                    let state = &mut states[cell];
                    if state.interval_count >= minimum_sources {
                        state.observe(segment);
                    }
                    state.interval_count = 0;
                }
                touched.clear();
            }
            let bands = states.len().div_ceil(STATS_BAND_CELLS);
            return ring::run_with_parallelism(bands, bands >= 4, None, |parallel| {
                dense_stats(&states, parallel)
            });
        }
    }

    let grid_cell_count = ring::raw_cell_count(resolution);
    let mut states: HashMap<u64, StatsState> = HashMap::new();
    if minimum_sources == 1 {
        for segment_index in 0..segment_count {
            let segment = segment_index as u32;
            for cells in sources.segment_slices(segment_index) {
                for &cell in cells {
                    if cell >= grid_cell_count {
                        return Err(invalid_source_cell(cell, resolution));
                    }
                    if states.len() == states.capacity() && !states.contains_key(&cell) {
                        states
                            .try_reserve(1)
                            .map_err(|_| stats_out_of_memory_error())?;
                    }
                    let state = states.entry(cell).or_insert(StatsState::EMPTY);
                    state.observe(segment);
                }
            }
        }
    } else {
        let mut interval_counts: HashMap<u64, u32> = HashMap::new();
        for segment in 0..segment_count {
            count_sparse_segment(
                sources,
                segment,
                &mut interval_counts,
                grid_cell_count,
                resolution,
                stats_out_of_memory_error,
            )?;
            let segment = segment as u32;
            for (cell, count) in interval_counts.drain() {
                if count < minimum_sources {
                    continue;
                }
                if states.len() == states.capacity() && !states.contains_key(&cell) {
                    states
                        .try_reserve(1)
                        .map_err(|_| stats_out_of_memory_error())?;
                }
                states
                    .entry(cell)
                    .or_insert(StatsState::EMPTY)
                    .observe(segment);
            }
        }
    }
    sparse_stats(states)
}

fn sparse_stats(states: HashMap<u64, StatsState>) -> NativeResult<RevisitStats> {
    let mut observed: Vec<(u64, StatsState)> = Vec::new();
    observed
        .try_reserve_exact(states.len())
        .map_err(|_| stats_out_of_memory_error())?;
    observed.extend(states);
    observed.sort_unstable_by_key(|(cell, _)| *cell);
    let mut out = stats_with_capacity(observed.len())?;
    for (cell, state) in &observed {
        push_stats(&mut out, *cell, state);
    }
    Ok(out)
}

struct SoaStates16 {
    last_stop: Vec<u16>,
    run_count: Vec<u16>,
    first_start: Vec<u16>,
    gap_sum: Vec<u16>,
    max_gap: Vec<u16>,
}

impl SoaStates16 {
    fn new(cell_count: usize, parallel: bool) -> NativeResult<Self> {
        let alloc = || -> NativeResult<Vec<u16>> {
            let mut v = Vec::new();
            v.try_reserve_exact(cell_count)
                .map_err(|_| stats_out_of_memory_error())?;
            if parallel && cell_count >= STATS_BAND_CELLS * 4 {
                v.par_extend(rayon::iter::repeat_n(0_u16, cell_count));
            } else {
                v.resize(cell_count, 0);
            }
            Ok(v)
        };
        Ok(Self {
            last_stop: alloc()?,
            run_count: alloc()?,
            first_start: alloc()?,
            gap_sum: alloc()?,
            max_gap: alloc()?,
        })
    }

    #[inline(always)]
    fn observe_run(&mut self, start: usize, end: usize, segment: u16, use_avx2: bool) {
        observe_run_u16_slices(
            &mut self.last_stop[start..end],
            &mut self.run_count[start..end],
            &mut self.first_start[start..end],
            &mut self.gap_sum[start..end],
            &mut self.max_gap[start..end],
            segment,
            use_avx2,
        );
    }

    fn write_stats(&self, counts: &[usize], parallel: bool) -> NativeResult<RevisitStats> {
        let total: usize = counts.iter().sum();
        let mut out = stats_with_capacity(total)?;
        let mut rest = [
            &mut out.cells,
            &mut out.run_counts,
            &mut out.internal_gap_steps_sum,
            &mut out.maximum_internal_gap_steps,
            &mut out.first_start,
            &mut out.last_stop,
        ]
        .map(|values| &mut values.spare_capacity_mut()[..total]);
        let mut pieces = Vec::new();
        pieces
            .try_reserve_exact(counts.len())
            .map_err(|_| stats_out_of_memory_error())?;
        for (band, &count) in counts.iter().enumerate() {
            let first = band * STATS_BAND_CELLS;
            let end = (first + STATS_BAND_CELLS).min(self.last_stop.len());
            let outputs = rest.each_mut().map(|values| {
                let (head, tail) = std::mem::take(values).split_at_mut(count);
                *values = tail;
                head
            });
            pieces.push((
                first,
                &self.last_stop[first..end],
                &self.run_count[first..end],
                &self.first_start[first..end],
                &self.gap_sum[first..end],
                &self.max_gap[first..end],
                outputs,
            ));
        }
        type BandWrite<'a> = (
            usize,
            &'a [u16],
            &'a [u16],
            &'a [u16],
            &'a [u16],
            &'a [u16],
            [&'a mut [std::mem::MaybeUninit<u64>]; 6],
        );
        let write =
            |(first, last_stop, run_count, first_start, gap_sum, max_gap, outputs): BandWrite<
                '_,
            >| {
                let len = last_stop.len();
                if outputs[0].len() == len {
                    for i in 0..len {
                        outputs[0][i] = std::mem::MaybeUninit::new((first + i) as u64);
                        outputs[1][i] = std::mem::MaybeUninit::new(u64::from(run_count[i]));
                        outputs[2][i] = std::mem::MaybeUninit::new(u64::from(gap_sum[i]));
                        outputs[3][i] = std::mem::MaybeUninit::new(u64::from(max_gap[i]));
                        outputs[4][i] = std::mem::MaybeUninit::new(u64::from(first_start[i]));
                        outputs[5][i] = std::mem::MaybeUninit::new(u64::from(last_stop[i]));
                    }
                    return;
                }
                let mut slot = 0;
                for i in 0..len {
                    let ls = last_stop[i];
                    if ls != 0 {
                        outputs[0][slot] = std::mem::MaybeUninit::new((first + i) as u64);
                        outputs[1][slot] = std::mem::MaybeUninit::new(u64::from(run_count[i]));
                        outputs[2][slot] = std::mem::MaybeUninit::new(u64::from(gap_sum[i]));
                        outputs[3][slot] = std::mem::MaybeUninit::new(u64::from(max_gap[i]));
                        outputs[4][slot] = std::mem::MaybeUninit::new(u64::from(first_start[i]));
                        outputs[5][slot] = std::mem::MaybeUninit::new(u64::from(ls));
                        slot += 1;
                    }
                }
            };
        if parallel {
            pieces.into_par_iter().for_each(write);
        } else {
            pieces.into_iter().for_each(write);
        }
        for values in [
            &mut out.cells,
            &mut out.run_counts,
            &mut out.internal_gap_steps_sum,
            &mut out.maximum_internal_gap_steps,
            &mut out.first_start,
            &mut out.last_stop,
        ] {
            // SAFETY: each band initialized all `count` slots in its disjoint
            // slice, and the slices tile `0..total`.
            unsafe { values.set_len(total) };
        }
        Ok(out)
    }

    fn dense_stats(&self, parallel: bool) -> NativeResult<RevisitStats> {
        let count_band = |band: &[u16]| band.iter().filter(|&&ls| ls != 0).count();
        let mut counts = Vec::new();
        counts
            .try_reserve_exact(self.last_stop.len().div_ceil(STATS_BAND_CELLS))
            .map_err(|_| stats_out_of_memory_error())?;
        if parallel {
            counts.par_extend(self.last_stop.par_chunks(STATS_BAND_CELLS).map(count_band));
        } else {
            counts.extend(self.last_stop.chunks(STATS_BAND_CELLS).map(count_band));
        }
        self.write_stats(&counts, parallel)
    }

    fn merge_and_dense_stats(mut parts: Vec<Self>, parallel: bool) -> NativeResult<RevisitStats> {
        let mut first = parts.remove(0);
        if parts.is_empty() {
            return first.dense_stats(parallel);
        }
        let band_count = first.last_stop.len().div_ceil(STATS_BAND_CELLS);
        let mut counts = Vec::new();
        counts
            .try_reserve_exact(band_count)
            .map_err(|_| stats_out_of_memory_error())?;
        let merge_band = |band_index: usize,
                          dst_ls: &mut [u16],
                          dst_rc: &mut [u16],
                          dst_fs: &mut [u16],
                          dst_gs: &mut [u16],
                          dst_mg: &mut [u16]|
         -> usize {
            let start = band_index * STATS_BAND_CELLS;
            let end = start + dst_ls.len();
            for src in &parts {
                let s_ls = &src.last_stop[start..end];
                let s_rc = &src.run_count[start..end];
                let s_fs = &src.first_start[start..end];
                let s_gs = &src.gap_sum[start..end];
                let s_mg = &src.max_gap[start..end];
                for i in 0..dst_ls.len() {
                    let next_ls = s_ls[i];
                    if next_ls == 0 {
                        continue;
                    }
                    let cur_ls = dst_ls[i];
                    if cur_ls == 0 {
                        dst_ls[i] = next_ls;
                        dst_rc[i] = s_rc[i];
                        dst_fs[i] = s_fs[i];
                        dst_gs[i] = s_gs[i];
                        dst_mg[i] = s_mg[i];
                        continue;
                    }
                    let next_fs = s_fs[i];
                    if next_fs > cur_ls {
                        let gap = next_fs - cur_ls;
                        dst_gs[i] += gap + s_gs[i];
                        dst_mg[i] = dst_mg[i].max(s_mg[i]).max(gap);
                        dst_rc[i] += s_rc[i];
                    } else {
                        dst_gs[i] += s_gs[i];
                        dst_mg[i] = dst_mg[i].max(s_mg[i]);
                        dst_rc[i] += s_rc[i] - 1;
                    }
                    dst_ls[i] = next_ls;
                }
            }
            dst_ls.iter().filter(|&&ls| ls != 0).count()
        };
        if parallel {
            counts.par_extend(
                first
                    .last_stop
                    .par_chunks_mut(STATS_BAND_CELLS)
                    .zip(first.run_count.par_chunks_mut(STATS_BAND_CELLS))
                    .zip(first.first_start.par_chunks_mut(STATS_BAND_CELLS))
                    .zip(first.gap_sum.par_chunks_mut(STATS_BAND_CELLS))
                    .zip(first.max_gap.par_chunks_mut(STATS_BAND_CELLS))
                    .enumerate()
                    .map(|(band, ((((ls, rc), fs), gs), mg))| merge_band(band, ls, rc, fs, gs, mg)),
            );
        } else {
            counts.extend(
                first
                    .last_stop
                    .chunks_mut(STATS_BAND_CELLS)
                    .zip(first.run_count.chunks_mut(STATS_BAND_CELLS))
                    .zip(first.first_start.chunks_mut(STATS_BAND_CELLS))
                    .zip(first.gap_sum.chunks_mut(STATS_BAND_CELLS))
                    .zip(first.max_gap.chunks_mut(STATS_BAND_CELLS))
                    .enumerate()
                    .map(|(band, ((((ls, rc), fs), gs), mg))| merge_band(band, ls, rc, fs, gs, mg)),
            );
        }
        drop(parts);
        first.write_stats(&counts, parallel)
    }
}

#[inline(always)]
fn observe_run_u16_scalar(
    last_stop: &mut [u16],
    run_count: &mut [u16],
    first_start: &mut [u16],
    gap_sum: &mut [u16],
    max_gap: &mut [u16],
    segment: u16,
) {
    let stop = segment + 1;
    for i in 0..last_stop.len() {
        let last = last_stop[i];
        let unseen = last == 0;
        let gap = if unseen {
            0
        } else {
            segment.saturating_sub(last)
        };
        if unseen {
            first_start[i] = segment;
        }
        gap_sum[i] += gap;
        max_gap[i] = max_gap[i].max(gap);
        run_count[i] += u16::from(unseen || gap != 0);
        last_stop[i] = stop;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn observe_run_u16_avx2(
    last_stop: &mut [u16],
    run_count: &mut [u16],
    first_start: &mut [u16],
    gap_sum: &mut [u16],
    max_gap: &mut [u16],
    segment: u16,
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi16, _mm256_andnot_si256, _mm256_blendv_epi8,
        _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_max_epu16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_subs_epu16,
        _mm256_testz_si256, _mm256_xor_si256, _mm_add_epi16, _mm_andnot_si128, _mm_blendv_epi8,
        _mm_cmpeq_epi16, _mm_loadl_epi64, _mm_loadu_si128, _mm_max_epu16, _mm_set1_epi16,
        _mm_setzero_si128, _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16, _mm_subs_epu16,
        _mm_testz_si128, _mm_xor_si128,
    };
    let len = last_stop.len();
    let stop = segment + 1;
    let mut i = 0_usize;

    if len >= 16 {
        let vseg = _mm256_set1_epi16(segment as i16);
        let vstop = _mm256_set1_epi16(stop as i16);
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(-1);
        while i + 16 <= len {
            let p_last = last_stop.as_mut_ptr().add(i) as *mut __m256i;
            let p_run = run_count.as_mut_ptr().add(i) as *mut __m256i;
            let p_first = first_start.as_mut_ptr().add(i) as *mut __m256i;
            let p_sum = gap_sum.as_mut_ptr().add(i) as *mut __m256i;
            let p_max = max_gap.as_mut_ptr().add(i) as *mut __m256i;

            let last = _mm256_loadu_si256(p_last);
            let unseen = _mm256_cmpeq_epi16(last, zero);
            let raw_gap = _mm256_subs_epu16(vseg, last);
            let gap = _mm256_andnot_si256(unseen, raw_gap);

            let sum = _mm256_add_epi16(_mm256_loadu_si256(p_sum), gap);
            _mm256_storeu_si256(p_sum, sum);

            let mx = _mm256_max_epu16(_mm256_loadu_si256(p_max), gap);
            _mm256_storeu_si256(p_max, mx);

            let no_gap = _mm256_cmpeq_epi16(gap, zero);
            let keep_run = _mm256_andnot_si256(unseen, no_gap);
            let inc_mask = _mm256_xor_si256(keep_run, ones);
            let rc = _mm256_sub_epi16(_mm256_loadu_si256(p_run), inc_mask);
            _mm256_storeu_si256(p_run, rc);

            if _mm256_testz_si256(unseen, unseen) == 0 {
                let fs = _mm256_blendv_epi8(_mm256_loadu_si256(p_first), vseg, unseen);
                _mm256_storeu_si256(p_first, fs);
            }
            _mm256_storeu_si256(p_last, vstop);
            i += 16;
        }
    }

    if i + 8 <= len {
        let vseg = _mm_set1_epi16(segment as i16);
        let vstop = _mm_set1_epi16(stop as i16);
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi16(-1);

        let p_last = last_stop.as_mut_ptr().add(i) as *mut __m128i;
        let p_run = run_count.as_mut_ptr().add(i) as *mut __m128i;
        let p_first = first_start.as_mut_ptr().add(i) as *mut __m128i;
        let p_sum = gap_sum.as_mut_ptr().add(i) as *mut __m128i;
        let p_max = max_gap.as_mut_ptr().add(i) as *mut __m128i;

        let last = _mm_loadu_si128(p_last);
        let unseen = _mm_cmpeq_epi16(last, zero);
        let raw_gap = _mm_subs_epu16(vseg, last);
        let gap = _mm_andnot_si128(unseen, raw_gap);

        let sum = _mm_add_epi16(_mm_loadu_si128(p_sum), gap);
        _mm_storeu_si128(p_sum, sum);

        let mx = _mm_max_epu16(_mm_loadu_si128(p_max), gap);
        _mm_storeu_si128(p_max, mx);

        let no_gap = _mm_cmpeq_epi16(gap, zero);
        let keep_run = _mm_andnot_si128(unseen, no_gap);
        let inc_mask = _mm_xor_si128(keep_run, ones);
        let rc = _mm_sub_epi16(_mm_loadu_si128(p_run), inc_mask);
        _mm_storeu_si128(p_run, rc);

        if _mm_testz_si128(unseen, unseen) == 0 {
            let fs = _mm_blendv_epi8(_mm_loadu_si128(p_first), vseg, unseen);
            _mm_storeu_si128(p_first, fs);
        }
        _mm_storeu_si128(p_last, vstop);
        i += 8;
    }

    if i + 4 <= len {
        let vseg = _mm_set1_epi16(segment as i16);
        let vstop = _mm_set1_epi16(stop as i16);
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi16(-1);

        let p_last = last_stop.as_mut_ptr().add(i) as *mut __m128i;
        let p_run = run_count.as_mut_ptr().add(i) as *mut __m128i;
        let p_first = first_start.as_mut_ptr().add(i) as *mut __m128i;
        let p_sum = gap_sum.as_mut_ptr().add(i) as *mut __m128i;
        let p_max = max_gap.as_mut_ptr().add(i) as *mut __m128i;

        let last = _mm_loadl_epi64(p_last);
        let unseen = _mm_cmpeq_epi16(last, zero);
        let raw_gap = _mm_subs_epu16(vseg, last);
        let gap = _mm_andnot_si128(unseen, raw_gap);

        let sum = _mm_add_epi16(_mm_loadl_epi64(p_sum), gap);
        _mm_storel_epi64(p_sum, sum);

        let mx = _mm_max_epu16(_mm_loadl_epi64(p_max), gap);
        _mm_storel_epi64(p_max, mx);

        let no_gap = _mm_cmpeq_epi16(gap, zero);
        let keep_run = _mm_andnot_si128(unseen, no_gap);
        let inc_mask = _mm_xor_si128(keep_run, ones);
        let rc = _mm_sub_epi16(_mm_loadl_epi64(p_run), inc_mask);
        _mm_storel_epi64(p_run, rc);

        let fs = _mm_blendv_epi8(_mm_loadl_epi64(p_first), vseg, unseen);
        _mm_storel_epi64(p_first, fs);
        _mm_storel_epi64(p_last, vstop);
        i += 4;
    }

    if i < len {
        observe_run_u16_scalar(
            &mut last_stop[i..],
            &mut run_count[i..],
            &mut first_start[i..],
            &mut gap_sum[i..],
            &mut max_gap[i..],
            segment,
        );
    }
}

#[inline(always)]
fn observe_run_u16_slices(
    last_stop: &mut [u16],
    run_count: &mut [u16],
    first_start: &mut [u16],
    gap_sum: &mut [u16],
    max_gap: &mut [u16],
    segment: u16,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && last_stop.len() >= 4 {
        // SAFETY: caller verified AVX2 support and all five slices have equal length.
        unsafe {
            observe_run_u16_avx2(last_stop, run_count, first_start, gap_sum, max_gap, segment);
        }
        return;
    }
    let _ = use_avx2;
    observe_run_u16_scalar(last_stop, run_count, first_start, gap_sum, max_gap, segment);
}

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn revisit_sweep_dense_u16(
    left: &[f64],
    right: &[f64],
    segments: usize,
    sources: usize,
    cell_count: usize,
    resolution: u8,
    threads: Option<usize>,
) -> NativeResult<RevisitStats> {
    let rows = segments * sources;
    let state_bytes = cell_count.saturating_mul(size_of::<UnionState16>());
    let max_monoid = MONOID_MAX_BYTES / state_bytes.max(1);
    let use_avx2 = has_avx2();
    ring::run_with_parallelism(
        segments.div_ceil(64).max(1),
        rows >= 256,
        threads,
        |parallel| {
            if !parallel {
                let mut states = SoaStates16::new(cell_count, false)?;
                ring::visit_sweep_runs(
                    left,
                    right,
                    sources,
                    0..segments,
                    resolution,
                    |bin, run| {
                        states.observe_run(
                            run.start as usize,
                            run.end as usize,
                            bin as u16,
                            use_avx2,
                        );
                        Ok(())
                    },
                )?;
                return states.dense_stats(false);
            }

            let threads_avail = rayon::current_num_threads();
            if max_monoid >= threads_avail.clamp(2, 4) && segments >= 4 {
                let workers = threads_avail.min(max_monoid).min(segments).max(1);
                let chunk = segments.div_ceil(workers);
                let count = segments.div_ceil(chunk);
                let parts = ring::try_collect_indexed(count, true, |worker| {
                    let start = worker * chunk;
                    let end = (start + chunk).min(segments);
                    let mut states = SoaStates16::new(cell_count, false)?;
                    ring::visit_sweep_runs(
                        left,
                        right,
                        sources,
                        start..end,
                        resolution,
                        |bin, run| {
                            states.observe_run(
                                run.start as usize,
                                run.end as usize,
                                bin as u16,
                                use_avx2,
                            );
                            Ok(())
                        },
                    )?;
                    Ok::<_, NativeError>(states)
                })?;
                let parts = parts.into_iter().collect::<NativeResult<Vec<_>>>()?;
                return SoaStates16::merge_and_dense_stats(parts, true);
            }

            // Large dense grids (e.g. resolution 8/9): keep one shared SoA grid
            // and replay bounded blocks of compact runs across disjoint cell bands.
            let mut states = SoaStates16::new(cell_count, true)?;
            let band_size = cell_count
                .div_ceil(threads_avail)
                .min(STATS_BAND_CELLS)
                .next_power_of_two();
            let shift = band_size.trailing_zeros();
            let bands = cell_count.div_ceil(band_size);
            let block_segments = (16_384 / sources.max(1)).max(1).min(u16::MAX as usize);
            let tile_count = threads_avail.min(block_segments).max(1);
            let mut worker_bands: Vec<Vec<Vec<(u16, u16, u16)>>> =
                ring::try_collect_indexed(tile_count, false, |_| {
                    ring::try_collect_indexed(bands, false, |_| Vec::new())
                })?
                .into_iter()
                .collect::<NativeResult<Vec<_>>>()?;

            for start in (0..segments).step_by(block_segments) {
                let stop = (start + block_segments).min(segments);
                let span = stop - start;
                let chunk = span.div_ceil(tile_count);
                let active = span.div_ceil(chunk);
                worker_bands[..active]
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(tile, by_band)| {
                        for runs in by_band.iter_mut() {
                            runs.clear();
                        }
                        let first = start + tile * chunk;
                        let last = (first + chunk).min(stop);
                        ring::visit_sweep_runs(
                            left,
                            right,
                            sources,
                            first..last,
                            resolution,
                            |bin, run| {
                                let bin_offset = (bin as usize - start) as u16;
                                let mut cell = run.start as usize;
                                while cell < run.end as usize {
                                    let band = cell >> shift;
                                    let base = band * band_size;
                                    let next = (run.end as usize).min(base + band_size);
                                    let runs = &mut by_band[band];
                                    if runs.len() == runs.capacity() {
                                        runs.try_reserve(1)
                                            .map_err(|_| stats_out_of_memory_error())?;
                                    }
                                    runs.push((
                                        bin_offset,
                                        (cell - base) as u16,
                                        (next - base) as u16,
                                    ));
                                    cell = next;
                                }
                                Ok(())
                            },
                        )
                    })?;
                let active_tiles = &worker_bands[..active];
                states
                    .last_stop
                    .par_chunks_mut(band_size)
                    .zip(states.run_count.par_chunks_mut(band_size))
                    .zip(states.first_start.par_chunks_mut(band_size))
                    .zip(states.gap_sum.par_chunks_mut(band_size))
                    .zip(states.max_gap.par_chunks_mut(band_size))
                    .enumerate()
                    .for_each(|(band, ((((ls, rc), fs), gs), mg))| {
                        for tile in active_tiles {
                            for &(bin_offset, first, stop) in &tile[band] {
                                let bin = (start + usize::from(bin_offset)) as u16;
                                let s = usize::from(first);
                                let e = usize::from(stop);
                                observe_run_u16_slices(
                                    &mut ls[s..e],
                                    &mut rc[s..e],
                                    &mut fs[s..e],
                                    &mut gs[s..e],
                                    &mut mg[s..e],
                                    bin,
                                    use_avx2,
                                );
                            }
                        }
                    });
            }
            states.dense_stats(true)
        },
    )
}

fn revisit_sweep_dense<S: RunAccumulator>(
    left: &[f64],
    right: &[f64],
    segments: usize,
    sources: usize,
    cell_count: usize,
    resolution: u8,
    threads: Option<usize>,
) -> NativeResult<RevisitStats> {
    let rows = segments * sources;
    let state_bytes = cell_count.saturating_mul(size_of::<S>());
    let max_monoid = MONOID_MAX_BYTES / state_bytes.max(1);
    ring::run_with_parallelism(
        segments.div_ceil(64).max(1),
        rows >= 256,
        threads,
        |parallel| {
            if !parallel {
                let mut states =
                    try_dense_states(cell_count, S::EMPTY).ok_or_else(stats_out_of_memory_error)?;
                ring::visit_sweep_runs(
                    left,
                    right,
                    sources,
                    0..segments,
                    resolution,
                    |bin, run| {
                        for state in &mut states[run.start as usize..run.end as usize] {
                            state.observe(bin);
                        }
                        Ok(())
                    },
                )?;
                return dense_stats(&states, false);
            }

            let threads_avail = rayon::current_num_threads();
            if max_monoid >= threads_avail && segments >= 4 {
                let workers = threads_avail.min(max_monoid).min(segments).max(1);
                let chunk = segments.div_ceil(workers);
                let count = segments.div_ceil(chunk);
                let parts = ring::try_collect_indexed(count, true, |worker| {
                    let start = worker * chunk;
                    let end = (start + chunk).min(segments);
                    let mut states = Vec::new();
                    states
                        .try_reserve_exact(cell_count)
                        .map_err(|_| stats_out_of_memory_error())?;
                    states.resize(cell_count, S::EMPTY);
                    ring::visit_sweep_runs(
                        left,
                        right,
                        sources,
                        start..end,
                        resolution,
                        |bin, run| {
                            for state in &mut states[run.start as usize..run.end as usize] {
                                state.observe(bin);
                            }
                            Ok(())
                        },
                    )?;
                    Ok::<_, NativeError>(states)
                })?;
                let parts = parts.into_iter().collect::<NativeResult<Vec<_>>>()?;
                return merge_and_dense_stats(parts, true);
            }

            // Large dense grids (e.g. resolution 9): keep one shared grid and
            // replay bounded blocks of compact runs across disjoint cell bands.
            let mut states = Vec::new();
            states
                .try_reserve_exact(cell_count)
                .map_err(|_| stats_out_of_memory_error())?;
            states.par_extend(rayon::iter::repeat_n(S::EMPTY, cell_count));

            let band_size = cell_count
                .div_ceil(threads_avail)
                .min(STATS_BAND_CELLS)
                .next_power_of_two();
            let shift = band_size.trailing_zeros();
            let bands = cell_count.div_ceil(band_size);
            let block_segments = (16_384 / sources.max(1)).max(1).min(u16::MAX as usize);
            let tile_count = threads_avail.min(block_segments).max(1);
            let mut worker_bands: Vec<Vec<Vec<(u16, u16, u16)>>> =
                ring::try_collect_indexed(tile_count, false, |_| {
                    ring::try_collect_indexed(bands, false, |_| Vec::new())
                })?
                .into_iter()
                .collect::<NativeResult<Vec<_>>>()?;

            for start in (0..segments).step_by(block_segments) {
                let stop = (start + block_segments).min(segments);
                let span = stop - start;
                let chunk = span.div_ceil(tile_count);
                let active = span.div_ceil(chunk);
                worker_bands[..active]
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(tile, by_band)| {
                        for runs in by_band.iter_mut() {
                            runs.clear();
                        }
                        let first = start + tile * chunk;
                        let last = (first + chunk).min(stop);
                        ring::visit_sweep_runs(
                            left,
                            right,
                            sources,
                            first..last,
                            resolution,
                            |bin, run| {
                                let bin_offset = (bin as usize - start) as u16;
                                let mut cell = run.start as usize;
                                while cell < run.end as usize {
                                    let band = cell >> shift;
                                    let base = band * band_size;
                                    let next = (run.end as usize).min(base + band_size);
                                    let runs = &mut by_band[band];
                                    runs.try_reserve(1)
                                        .map_err(|_| stats_out_of_memory_error())?;
                                    runs.push((
                                        bin_offset,
                                        (cell - base) as u16,
                                        (next - base) as u16,
                                    ));
                                    cell = next;
                                }
                                Ok(())
                            },
                        )
                    })?;
                let active_tiles = &worker_bands[..active];
                states
                    .par_chunks_mut(band_size)
                    .enumerate()
                    .for_each(|(band, states)| {
                        for tile in active_tiles {
                            for &(bin_offset, first, stop) in &tile[band] {
                                let bin = (start + usize::from(bin_offset)) as u32;
                                for state in &mut states[usize::from(first)..usize::from(stop)] {
                                    state.observe(bin);
                                }
                            }
                        }
                    });
            }
            dense_stats(&states, true)
        },
    )
}

/// Rasterize footprints in parallel and reduce their runs into per-cell revisit
/// statistics without materializing a full `Coverage`.
pub(crate) fn revisit_sweep(
    left: &[f64],
    right: &[f64],
    samples: usize,
    sources: usize,
    resolution: u8,
    threads: Option<usize>,
) -> NativeResult<RevisitStats> {
    let segments = samples.saturating_sub(1);
    if segments > u32::MAX as usize {
        return Err("sweeps must contain fewer than 2^32 segments."
            .to_owned()
            .into());
    }
    if segments == 0 {
        for (edge, name) in [(left, "left_edge_xyz"), (right, "right_edge_xyz")] {
            for (index, point) in edge.chunks_exact(3).enumerate() {
                let sample = index / sources;
                let source = index % sources;
                crate::geometry::vector_scale([point[0], point[1], point[2]]).map_err(|error| {
                    if sources == 1 {
                        format!("{name}[{sample}] {error}")
                    } else {
                        format!("{name}[{sample}, {source}] {error}")
                    }
                })?;
            }
        }
        return Ok(empty_stats());
    }
    let rows = segments * sources;
    if segments < u16::MAX as usize {
        if let Some(cell_count) = dense_state_length(
            resolution,
            rows.saturating_mul(64),
            size_of::<UnionState16>(),
        ) {
            return revisit_sweep_dense_u16(
                left, right, segments, sources, cell_count, resolution, threads,
            );
        }
    } else if let Some(cell_count) = dense_state_length(
        resolution,
        rows.saturating_mul(64),
        size_of::<UnionState32>(),
    ) {
        return revisit_sweep_dense::<UnionState32>(
            left, right, segments, sources, cell_count, resolution, threads,
        );
    }
    let mut states = HashMap::new();
    ring::visit_sweep_runs(left, right, sources, 0..segments, resolution, |bin, run| {
        for cell in run {
            if states.len() == states.capacity() && !states.contains_key(&cell) {
                states
                    .try_reserve(1)
                    .map_err(|_| stats_out_of_memory_error())?;
            }
            states.entry(cell).or_insert(StatsState::EMPTY).observe(bin);
        }
        Ok(())
    })?;
    sparse_stats(states)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::mem::size_of;

    use super::{dense_state_length, revisit_stats, RevisitStats, StatsState};
    use crate::ring;

    #[test]
    fn sparse_work_does_not_initialize_a_dense_grid() {
        for resolution in 4..=9 {
            assert_eq!(
                dense_state_length(resolution, 1, size_of::<StatsState>()),
                None
            );
        }
        assert_eq!(
            dense_state_length(6, 921_600, size_of::<StatsState>()),
            Some(49_152)
        );
    }

    fn assert_stats(actual: &RevisitStats, expected: &RevisitStats) {
        assert_eq!(actual.cells, expected.cells);
        assert_eq!(actual.run_counts, expected.run_counts);
        assert_eq!(
            actual.internal_gap_steps_sum,
            expected.internal_gap_steps_sum
        );
        assert_eq!(
            actual.maximum_internal_gap_steps,
            expected.maximum_internal_gap_steps
        );
        assert_eq!(actual.first_start, expected.first_start);
        assert_eq!(actual.last_stop, expected.last_stop);
    }

    fn error_message(
        cell_arrays: &[&[u64]],
        offset_arrays: &[&[u64]],
        resolution: u8,
        minimum_sources: usize,
    ) -> String {
        match revisit_stats(cell_arrays, offset_arrays, resolution, minimum_sources) {
            Ok(_) => panic!("expected revisit() to reject the input"),
            Err(error) => error.to_string(),
        }
    }

    /// Independent statistics, built from qualifying segments rather than from
    /// the accumulator under test.
    fn reference_stats(
        cell_arrays: &[&[u64]],
        offset_arrays: &[&[u64]],
        minimum_sources: usize,
    ) -> RevisitStats {
        let segment_count = offset_arrays[0].len() - 1;
        let mut qualifying: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for segment in 0..segment_count {
            let mut counts = HashMap::new();
            for (&cells, &offsets) in cell_arrays.iter().zip(offset_arrays) {
                for &cell in &cells[offsets[segment] as usize..offsets[segment + 1] as usize] {
                    *counts.entry(cell).or_insert(0usize) += 1;
                }
            }
            for (cell, count) in counts {
                if count >= minimum_sources {
                    qualifying.entry(cell).or_default().push(segment as u64);
                }
            }
        }

        let mut out = RevisitStats {
            cells: Vec::new(),
            run_counts: Vec::new(),
            internal_gap_steps_sum: Vec::new(),
            maximum_internal_gap_steps: Vec::new(),
            first_start: Vec::new(),
            last_stop: Vec::new(),
        };
        for (cell, segments) in qualifying {
            let mut runs: Vec<(u64, u64)> = Vec::new();
            let mut start = segments[0];
            let mut last = start;
            for segment in segments.into_iter().skip(1) {
                if segment != last + 1 {
                    runs.push((start, last + 1));
                    start = segment;
                }
                last = segment;
            }
            runs.push((start, last + 1));

            let gaps: Vec<u64> = runs.windows(2).map(|pair| pair[1].0 - pair[0].1).collect();
            out.cells.push(cell);
            out.run_counts.push(runs.len() as u64);
            out.internal_gap_steps_sum.push(gaps.iter().sum());
            out.maximum_internal_gap_steps
                .push(gaps.into_iter().max().unwrap_or(0));
            out.first_start.push(runs[0].0);
            out.last_stop.push(runs[runs.len() - 1].1);
        }
        out
    }

    fn performance_shaped_sources() -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        const SOURCE_COUNT: usize = 4;
        const SEGMENT_COUNT: usize = 384;
        const HITS_PER_SEGMENT: usize = 48;
        const SHARED_HITS: usize = 8;

        let mut cell_arrays = Vec::with_capacity(SOURCE_COUNT);
        let mut offset_arrays = Vec::with_capacity(SOURCE_COUNT);
        for source in 0..SOURCE_COUNT {
            let mut cells = Vec::with_capacity(SEGMENT_COUNT * HITS_PER_SEGMENT);
            let mut offsets = Vec::with_capacity(SEGMENT_COUNT + 1);
            offsets.push(0);
            for segment in 0..SEGMENT_COUNT {
                let mut segment_cells = Vec::with_capacity(HITS_PER_SEGMENT);
                for hit in 0..SHARED_HITS {
                    segment_cells.push(((segment * 17 + hit) % 8_192) as u64);
                }
                for hit in SHARED_HITS..HITS_PER_SEGMENT {
                    segment_cells.push(
                        (8_192 + source * 8_192 + (segment * 53 + hit - SHARED_HITS) % 8_192)
                            as u64,
                    );
                }
                segment_cells.sort_unstable();
                cells.extend(segment_cells);
                offsets.push(cells.len() as u64);
            }
            cell_arrays.push(cells);
            offset_arrays.push(offsets);
        }
        (cell_arrays, offset_arrays)
    }

    #[test]
    fn dense_union_bands_match_serial_for_ordered_and_imported_rows() {
        let offsets: &[&[u64]] = &[&[0, 4, 4, 6], &[0, 1, 3, 4]];
        let second = [4, 0, 11, 4];
        for first in [[0, 3, 4, 11, 3, 4], [11, 3, 0, 4, 4, 3]] {
            let cells: &[&[u64]] = &[&first, &second];
            let sources = super::SegmentedSources::new(cells, offsets);
            let expected = reference_stats(cells, offsets, 1);
            for workers in [1, 3] {
                let mut states = [StatsState::EMPTY; 12];
                super::observe_dense_union(sources, 3, &mut states, 0, workers).unwrap();
                let mut out = super::empty_stats();
                for (cell, state) in states.iter().enumerate() {
                    if state.run_count > 0 {
                        super::push_stats(&mut out, cell as u64, state);
                    }
                }
                assert_stats(&out, &expected);
            }
        }
        let invalid: &[&[u64]] = &[&[0, 3, 4, 12, 3, 4], &second];
        let sources = super::SegmentedSources::new(invalid, offsets);
        assert!(
            super::observe_dense_union(sources, 3, &mut [StatsState::EMPTY; 12], 0, 3).is_err()
        );
    }

    #[test]
    fn dense_union_carries_visits_across_sorted_and_unsorted_blocks() {
        let split = super::MAX_CACHED_ROWS;
        let mut cells = vec![3; split];
        cells.extend([3, 2, 3]);
        let mut offsets: Vec<u64> = (0..=split as u64).collect();
        offsets.extend([split as u64 + 2, split as u64 + 2, split as u64 + 3]);
        let cell_arrays = [cells.as_slice()];
        let offset_arrays = [offsets.as_slice()];
        let sources = super::SegmentedSources::new(&cell_arrays, &offset_arrays);
        let mut states = [StatsState::EMPTY; 12];
        super::observe_dense_union(sources, split + 3, &mut states, 0, 3).unwrap();

        assert_eq!(states[2].first_start, split as u32);
        assert_eq!(states[2].last_stop, split as u32 + 1);
        assert_eq!(states[3].run_count, 2);
        assert_eq!(states[3].gap_sum, 1);
        assert_eq!(states[3].last_stop, split as u32 + 3);
    }

    #[test]
    fn minimum_sources_counts_simultaneous_distinct_sources() {
        let cells_a = [1, 3, 1, 1, 3, 3, 1, 3, 1, 3];
        let offsets_a = [0, 2, 3, 5, 6, 6, 8, 10];
        let cells_b = [3, 3, 1, 3, 1, 1];
        let offsets_b = [0, 0, 1, 2, 4, 5, 6, 6];
        let cells: [&[u64]; 2] = [&cells_a, &cells_b];
        let offsets: [&[u64]; 2] = [&offsets_a, &offsets_b];

        for minimum_sources in [1, 2] {
            let actual = revisit_stats(&cells, &offsets, 0, minimum_sources).unwrap();
            assert_stats(&actual, &reference_stats(&cells, &offsets, minimum_sources));
        }

        // Thresholding is not a filter on the single-source answer: requiring
        // two simultaneous sources splits cell 1 into a later, shorter window.
        let union = revisit_stats(&cells, &offsets, 0, 1).unwrap();
        let both = revisit_stats(&cells, &offsets, 0, 2).unwrap();
        assert_eq!(union.first_start, [0, 0]);
        assert_eq!(both.first_start, [5, 2]);
        assert_eq!(both.last_stop, [6, 4]);
    }

    #[test]
    fn performance_shaped_result_matches_independent_reference() {
        let (cell_arrays, offset_arrays) = performance_shaped_sources();
        let cells: Vec<&[u64]> = cell_arrays.iter().map(Vec::as_slice).collect();
        let offsets: Vec<&[u64]> = offset_arrays.iter().map(Vec::as_slice).collect();

        for minimum_sources in [1, 2] {
            let expected = reference_stats(&cells, &offsets, minimum_sources);
            let actual = revisit_stats(&cells, &offsets, 6, minimum_sources).unwrap();
            assert_stats(&actual, &expected);
        }

        // The two thresholds exercise different shapes, and the workload is
        // only worth its runtime if it reaches both. Unioned, most cells are
        // revisited with gaps between; requiring two simultaneous sources
        // leaves only the shared cells, each occupied in one unbroken run.
        let union = revisit_stats(&cells, &offsets, 6, 1).unwrap();
        assert!(union.run_counts.iter().filter(|&&count| count > 1).count() > 20_000);
        assert!(union.maximum_internal_gap_steps.iter().any(|&gap| gap > 0));

        let both = revisit_stats(&cells, &offsets, 6, 2).unwrap();
        assert!(both.run_counts.iter().all(|&count| count == 1));
        assert!(both.internal_gap_steps_sum.iter().all(|&sum| sum == 0));
    }

    #[test]
    fn dense_stats_bands_keep_cells_and_fields_aligned() {
        // Resolution 7 splits the gather into twelve bands. Hits straddle the
        // first band boundary and fill the last band, with empty bands between.
        let boundary = super::STATS_BAND_CELLS as u64;
        let last = ring::raw_cell_count(7);
        let mut cells = [Vec::new(), Vec::new()];
        let mut offsets = [vec![0], vec![0]];
        for segment in 0..40_u64 {
            cells[0].extend((boundary - 300..boundary + 300).filter(|c| (c + segment) % 4 != 0));
            if segment % 2 == 0 {
                cells[1].extend(last - 500..last);
            }
            for (cells, offsets) in cells.iter().zip(&mut offsets) {
                offsets.push(cells.len() as u64);
            }
        }
        let cells: Vec<&[u64]> = cells.iter().map(Vec::as_slice).collect();
        let offsets: Vec<&[u64]> = offsets.iter().map(Vec::as_slice).collect();
        let actual = revisit_stats(&cells, &offsets, 7, 1).unwrap();
        assert_stats(&actual, &reference_stats(&cells, &offsets, 1));
        assert!(actual.cells.contains(&(boundary - 1)) && actual.cells.contains(&boundary));

        // Run the parallel gather directly, whatever this host's core count.
        let mut states = vec![StatsState::EMPTY; last as usize];
        let observed = [0, boundary - 1, boundary, 3 * boundary + 7, last - 1];
        for (i, &cell) in observed.iter().enumerate() {
            let i = i as u32;
            states[cell as usize] = StatsState {
                interval_count: 0,
                last_stop: 10 * i + 6,
                run_count: 10 * i + 1,
                first_start: 10 * i + 5,
                gap_sum: 10 * i + 2,
                max_gap: 10 * i + 3,
            };
        }
        let gathered = super::dense_stats(&states, true).unwrap();
        let field = |offset: u64| (0..5).map(|i| 10 * i + offset).collect::<Vec<_>>();
        assert_eq!(gathered.cells, observed);
        assert_eq!(gathered.run_counts, field(1));
        assert_eq!(gathered.internal_gap_steps_sum, field(2));
        assert_eq!(gathered.maximum_internal_gap_steps, field(3));
        assert_eq!(gathered.first_start, field(5));
        assert_eq!(gathered.last_stop, field(6));
    }

    #[test]
    fn the_dense_and_sparse_accumulators_agree() {
        // The choice between them is made on resolution and hit count alone,
        // and these cell IDs are valid on both grids, so the two paths must
        // return byte-identical statistics for identical input.
        let (cell_arrays, offset_arrays) = performance_shaped_sources();
        let cells: Vec<&[u64]> = cell_arrays.iter().map(Vec::as_slice).collect();
        let offsets: Vec<&[u64]> = offset_arrays.iter().map(Vec::as_slice).collect();

        let dense = revisit_stats(&cells, &offsets, 6, 1).unwrap();
        let sparse = revisit_stats(&cells, &offsets, ring::MAX_RESOLUTION, 1).unwrap();

        assert_stats(&sparse, &dense);
        assert!(!dense.cells.is_empty());
        assert!(dense.cells.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn returns_canonical_empty_result_when_threshold_cannot_be_met() {
        let cells = [1];
        let offsets = [0, 1];

        let actual = revisit_stats(&[&cells], &[&offsets], 0, 2).unwrap();

        assert!(actual.cells.is_empty());
        assert!(actual.run_counts.is_empty());
        assert!(actual.first_start.is_empty());
        assert!(actual.last_stop.is_empty());
    }

    #[test]
    fn rejects_zero_threshold_and_invalid_source_structure() {
        let cells = [1];
        let offsets = [0, 1];
        assert!(error_message(&[&cells], &[&offsets], 0, 0).contains("at least 1"));

        let empty_cells: [u64; 0] = [];
        let two_segments = [0, 0, 0];
        let one_segment = [0, 0];
        assert!(error_message(
            &[&empty_cells, &empty_cells],
            &[&two_segments, &one_segment],
            0,
            1,
        )
        .contains("same number of segments"));

        let no_offsets: [u64; 0] = [];
        assert!(error_message(&[&empty_cells], &[&no_offsets], 0, 1)
            .contains("at least the initial zero"));
        assert!(
            error_message(&[&empty_cells], &[&[0]], ring::MAX_RESOLUTION + 1, 1)
                .contains("resolution must be between")
        );
    }

    #[test]
    fn malformed_offsets_are_rejected_rather_than_panicking() {
        // `segment_slices` indexes the offsets directly, so a caller reaching
        // the native entry point with arrays no `Coverage` produced must get an
        // error. Every case below either panicked on the slice index or, for a
        // nonzero initial offset, silently dropped the leading hits.
        let cells = [1_u64, 2, 3, 4];
        for (offsets, expected) in [
            (vec![0_u64, 9], "offsets[-1] must equal"),
            (vec![4, 0], "must start at zero"),
            (vec![0, 4, 2], "must be nondecreasing"),
            (vec![2, 4], "must start at zero"),
            (vec![0, 2], "offsets[-1] must equal"),
        ] {
            let message = error_message(&[&cells], &[offsets.as_slice()], 4, 1);
            assert!(
                message.contains(expected) && message.starts_with("sources[0]: "),
                "offsets {offsets:?} produced {message:?}"
            );
        }

        let valid = [0_u64, 2, 4];
        assert!(revisit_stats(&[&cells], &[&valid], 4, 1).is_ok());
    }

    #[test]
    fn a_mutated_source_is_rejected_rather_than_panicking() {
        // `Coverage` arrays own their data, so Python can reset the read-only
        // flag and write a cell that no grid contains. The accumulator must
        // report that as invalid input on both memory profiles.
        for (resolution, label) in [(6_u8, "dense"), (ring::MAX_RESOLUTION, "sparse")] {
            // The first index the grid cannot hold, for that grid.
            let out_of_range = ring::raw_cell_count(resolution);
            let cells: Vec<u64> = vec![0, out_of_range];
            let offsets: Vec<u64> = vec![0, 2];

            let error = error_message(&[cells.as_slice()], &[offsets.as_slice()], resolution, 1);
            assert!(
                error.starts_with("sources must contain"),
                "{label}: {error}"
            );
        }

        // A negative public index arrives as a u64 above 1 << 63 and is named.
        let negative = vec![u64::MAX];
        let offsets = vec![0_u64, 1];
        assert_eq!(
            error_message(&[negative.as_slice()], &[offsets.as_slice()], 6, 1),
            "sources must contain non-negative integers below 2**63."
        );
    }

    #[test]
    fn coverage_construction_owns_the_per_hit_invariants() {
        // `revisit_stats` trusts its sources because every one is a
        // `Coverage`, which rejects duplicate and out-of-range cells when it
        // is built.
        let duplicate = ring::validate_coverage_arrays(&[1, 1], &[0, 2], 0)
            .unwrap_err()
            .to_string();
        assert!(duplicate.contains("must be unique"), "{duplicate}");

        let out_of_range = ring::validate_coverage_arrays(&[12], &[0, 1], 0)
            .unwrap_err()
            .to_string();
        assert!(
            out_of_range.contains("valid RING indices"),
            "{out_of_range}"
        );
    }

    #[test]
    fn bounded_block_revisit_sweep_preserves_visits_across_block_boundary() {
        let resolution = 8;
        let samples = 8_300;
        let sources = 2;
        let segments = samples - 1;
        let cell_count = ring::raw_cell_count(resolution) as usize;
        // Confirm two workers cannot take the independent-grid monoid path and
        // must replay bounded 8,192-segment blocks across the 8191 -> 8192 edge.
        assert_eq!(
            dense_state_length(
                resolution,
                segments * sources * 64,
                size_of::<super::UnionState16>(),
            ),
            Some(cell_count)
        );
        assert!(
            super::MONOID_MAX_BYTES / (cell_count * size_of::<super::UnionState16>()) < 2,
            "resolution 8 must force the bounded-block replay path under threads=2"
        );

        let step = 0.008_f64;
        let mut left = Vec::with_capacity(samples * sources * 3);
        let mut right = Vec::with_capacity(samples * sources * 3);
        for sample in 0..samples {
            let base = sample as f64 * step;
            for lon in [base, base - step] {
                let (sin_lon, cos_lon) = lon.sin_cos();
                left.extend_from_slice(&[cos_lon, sin_lon, 0.006]);
                right.extend_from_slice(&[cos_lon, sin_lon, -0.006]);
            }
        }

        let serial =
            super::revisit_sweep(&left, &right, samples, sources, resolution, Some(1)).unwrap();
        let bounded_parallel =
            super::revisit_sweep(&left, &right, samples, sources, resolution, Some(2)).unwrap();
        assert_stats(&bounded_parallel, &serial);
        assert!(serial.run_counts.iter().any(|&count| count > 2));
        assert!(serial.last_stop.iter().any(|&stop| stop > 8_192));
    }
}
