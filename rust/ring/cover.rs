//! Coverage results: allocation, chunking, and the crate-facing entry points.
//!
//! The only layer that materializes cells. It asks `plan` which strategy to
//! use, asks `shape` to visit the cells, and owns the buffers those cells land
//! in.

use std::borrow::Borrow;
use std::ops::Range;

use rayon::prelude::*;

use crate::error::{NativeError, NativeResult, COVERAGE_OUT_OF_MEMORY};
use crate::geometry::{dot, normalize, vector_scale, Vec3, CONTAINMENT_EPSILON};

use super::grid::{
    self, center, neighboring_cells, raw_cell_count, ring_of_cell, ring_start, validate_cell_range,
    BOUNDARY_PARALLEL_MIN_CELLS, CELL_AT_PARALLEL_MIN_VECTORS, CENTER_PARALLEL_MIN_CELLS,
    MAX_RESOLUTION,
};
use super::parallel::run_with_parallelism;
use super::plan::*;
use super::shape::*;

pub(crate) struct Coverage {
    pub(crate) cells: Vec<u64>,
    pub(crate) offsets: Vec<u64>,
}

// Release measurements on eight workers cross over between 4K and 16K cells;
// keep the threshold at the first measured batch with a clear parallel win.
const NEIGHBOR_PARALLEL_MIN_CELLS: usize = 1 << 14;

// Below about a megabyte of cells the serial copy wins.
const PARALLEL_MERGE_MIN_CELLS: usize = 1 << 17;

/// Map directions to cells, in parallel when the batch is large enough.
pub(crate) fn cells_at(vectors: &[f64], resolution: u8) -> NativeResult<Vec<u64>> {
    let count = vectors.len() / 3;
    run_with_parallelism(
        count,
        count >= CELL_AT_PARALLEL_MIN_VECTORS,
        None,
        |parallel| grid::cells_at(vectors, resolution, parallel),
    )
}

/// Decode cell centers, in parallel when the batch is large enough.
pub(crate) fn centers(cells: &[u64], resolution: u8) -> NativeResult<Vec<f64>> {
    run_with_parallelism(
        cells.len(),
        cells.len() >= CENTER_PARALLEL_MIN_CELLS,
        None,
        |parallel| grid::centers(cells, resolution, parallel),
    )
}

/// Decode cell corners, in parallel when the batch is large enough.
pub(crate) fn corners(cells: &[u64], resolution: u8) -> NativeResult<Vec<f64>> {
    run_with_parallelism(
        cells.len(),
        cells.len() >= BOUNDARY_PARALLEL_MIN_CELLS,
        None,
        |parallel| grid::corners(cells, resolution, parallel),
    )
}

pub(crate) fn cell_neighbors(cells: &[u64], resolution: u8) -> NativeResult<Coverage> {
    validate_cell_range(cells, resolution, "cells")?;
    dispatch_coverage(
        cells.len(),
        cells.len() >= NEIGHBOR_PARALLEL_MIN_CELLS,
        None,
        |range| {
            let oom =
                || NativeError::out_of_memory("Neighbor result is too large to fit in memory.");
            let mut output = Vec::new();
            output
                .try_reserve_exact(range.len() * 8)
                .map_err(|_| oom())?;
            let mut offsets = Vec::new();
            offsets
                .try_reserve_exact(range.len() + 1)
                .map_err(|_| oom())?;
            offsets.push(0);
            for &cell in &cells[range] {
                output.extend(neighboring_cells(cell, resolution).into_iter().flatten());
                offsets.push(output.len() as u64);
            }
            Ok(Coverage {
                cells: output,
                offsets,
            })
        },
    )
}

/// Push a cell onto a materialized result, growing by `batch` when full.
///
/// Scanning pushes many cheap cells in a row and amortizes the reserve check
/// over a batch; the candidate path pushes far fewer and grows exactly.
#[inline]
pub(super) fn push_coverage_cell(
    cells: &mut Vec<u64>,
    cell: u64,
    batch: usize,
) -> NativeResult<()> {
    if cells.len() == cells.capacity() {
        cells
            .try_reserve(batch)
            .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    }
    cells.push(cell);
    Ok(())
}

pub(super) fn merge_coverages(chunks: Vec<Coverage>) -> NativeResult<Coverage> {
    let polygon_count = chunks.iter().try_fold(0_usize, |total, chunk| {
        total.checked_add(chunk.offsets.len().saturating_sub(1))
    });
    let cell_count = chunks
        .iter()
        .try_fold(0_usize, |total, chunk| total.checked_add(chunk.cells.len()));
    let (Some(polygon_count), Some(cell_count)) = (polygon_count, cell_count) else {
        return Err(NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY));
    };
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(cell_count)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    if cell_count >= PARALLEL_MERGE_MIN_CELLS {
        let mut rest = &mut cells.spare_capacity_mut()[..cell_count];
        let mut pieces = Vec::new();
        pieces
            .try_reserve_exact(chunks.len())
            .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
        for chunk in &chunks {
            let (head, tail) = rest.split_at_mut(chunk.cells.len());
            pieces.push((head, &chunk.cells));
            rest = tail;
        }
        pieces.into_par_iter().for_each(|(target, source)| {
            for (out, &cell) in target.iter_mut().zip(source) {
                out.write(cell);
            }
        });
        // SAFETY: the disjoint pieces initialized all cell_count reserved slots.
        unsafe { cells.set_len(cell_count) };
    } else {
        for chunk in &chunks {
            cells.extend_from_slice(&chunk.cells);
        }
    }
    let mut offsets = Vec::new();
    let offset_count = polygon_count
        .checked_add(1)
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    offsets
        .try_reserve_exact(offset_count)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut coverage = Coverage { cells, offsets };
    coverage.offsets.push(0);

    let mut base = 0_u64;
    for chunk in chunks {
        let chunk_base = base;
        base += chunk.cells.len() as u64;
        coverage.offsets.extend(
            chunk
                .offsets
                .into_iter()
                .skip(1)
                .map(|offset| chunk_base + offset),
        );
    }
    Ok(coverage)
}

pub(super) fn compute_coverage_chunks(
    item_count: usize,
    parallel: bool,
    chunk: impl Fn(std::ops::Range<usize>) -> NativeResult<Coverage> + Send + Sync,
) -> NativeResult<Coverage> {
    if !parallel || item_count == 0 {
        return chunk(0..item_count);
    }
    let worker_count = rayon::current_num_threads().min(item_count);
    let active_workers = worker_count.min(item_count);
    let chunk_size = item_count.div_ceil(active_workers.saturating_mul(4)).max(1);
    let ranges = (0..item_count)
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(item_count))
        .collect::<Vec<_>>();
    let chunks = ranges
        .par_iter()
        .map(|range| chunk(range.clone()))
        .collect::<Vec<_>>();
    // Rayon preserves indexed collection order. Resolve errors afterward so
    // multiple invalid chunks always report the lowest input range.
    let chunks = chunks.into_iter().collect::<Result<Vec<_>, _>>()?;
    merge_coverages(chunks)
}

pub(super) fn dispatch_coverage(
    item_count: usize,
    parallel_worthwhile: bool,
    threads: Option<usize>,
    chunk: impl Fn(std::ops::Range<usize>) -> NativeResult<Coverage> + Send + Sync,
) -> NativeResult<Coverage> {
    // The outer result covers pool creation; `?` leaves the chunk computation
    // result returned by the selected execution context.
    run_with_parallelism(item_count, parallel_worthwhile, threads, |parallel| {
        compute_coverage_chunks(item_count, parallel, chunk)
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_candidate_coverage<const WHOLE_CELL_MARGIN: bool, T: Send + Sync>(
    item_count: usize,
    candidates: &[u64],
    resolution: u8,
    threads: Option<usize>,
    prepare: impl Fn(usize) -> Result<T, String> + Send + Sync,
    z_bounds: impl Fn(&T) -> (f64, f64) + Send + Sync,
    matches: impl Fn(&T, u64, Vec3) -> bool + Send + Sync,
    windows: impl Fn(&T) -> Option<LongitudeBounds> + Send + Sync,
) -> NativeResult<Coverage> {
    let prepare_all = |parallel| -> NativeResult<Vec<T>> {
        let prepared = try_collect_indexed(item_count, parallel, &prepare)?;
        // Resolve errors after the indexed collection so the first invalid
        // footprint is stable across thread counts. Unwrapping the results
        // collects in place into the buffer reserved above, so it neither
        // allocates nor touches a second, cold buffer.
        Ok(prepared.into_iter().collect::<Result<Vec<_>, _>>()?)
    };
    let plan_for = |items: &[T], parallel| {
        plan_item_candidates(items, candidates, resolution, parallel, &z_bounds)
    };
    let compute_planned = |items: &[T], plan: &CandidatePlan, parallel| {
        compute_planned_candidates::<WHOLE_CELL_MARGIN>(
            item_count,
            plan,
            candidates,
            resolution,
            parallel,
            |index, cell, point| matches(&items[index], cell, point),
            |index| windows(&items[index]),
        )
    };
    // Footprint preparation happens here too, so it counts toward the decision.
    let preparation_work =
        candidate_preparation_work(item_count, candidates.len(), CANDIDATE_PREPARATION_WORK);
    if threads != Some(1) && preparation_work >= CANDIDATE_PARALLEL_MIN_VISITS {
        return run_with_parallelism(item_count, true, threads, |parallel| {
            let footprints = prepare_all(parallel)?;
            let plan = plan_for(&footprints, parallel)?;
            compute_planned(&footprints, &plan, parallel)
        });
    }

    let footprints = prepare_all(false)?;
    let plan = plan_for(&footprints, false)?;
    run_with_parallelism(
        item_count,
        plan.total_visits >= CANDIDATE_PARALLEL_MIN_VISITS,
        threads,
        |parallel| compute_planned(&footprints, &plan, parallel),
    )
}

pub(super) fn compute_mixed_chunk(
    vertices: &[f64],
    offsets: &[u64],
    range: Range<usize>,
    resolution: u8,
    overlap: bool,
) -> NativeResult<Coverage> {
    let expected_cells = range
        .len()
        .checked_mul(expected_cells_per_footprint(resolution))
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(expected_cells)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut offsets_output = Vec::new();
    let offset_count = range
        .len()
        .checked_add(1)
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    offsets_output
        .try_reserve_exact(offset_count)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut coverage = Coverage {
        cells,
        offsets: offsets_output,
    };
    coverage.offsets.push(0);
    for index in range {
        let start = offsets[index] as usize;
        let end = offsets[index + 1] as usize;
        let raw = &vertices[start * 3..end * 3];
        let footprint = PreparedFootprint::from_raw(raw)
            .map_err(|error| NativeError::from(format!("geometry[{index}]: {error}")))?;
        if overlap {
            footprint.cover_overlap(resolution, &mut coverage.cells)?;
        } else {
            footprint.cover(resolution, &mut coverage.cells)?;
        }
        coverage.offsets.push(coverage.cells.len() as u64);
    }
    Ok(coverage)
}

pub(super) fn compute_mixed_coverage(
    vertices: &[f64],
    offsets: &[u64],
    resolution: u8,
    candidates: Option<&[u64]>,
    restrict_output: bool,
    threads: Option<usize>,
    overlap: bool,
) -> NativeResult<Coverage> {
    debug_assert!(vertices.len().is_multiple_of(3));
    let vertex_count = vertices.len() / 3;
    debug_assert!(!offsets.is_empty());
    debug_assert_eq!(offsets[0], 0);
    debug_assert_eq!(offsets[offsets.len() - 1], vertex_count as u64);
    debug_assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));

    let polygon_count = offsets.len() - 1;
    let estimated_cells = |index: usize| {
        let start = offsets[index] as usize * 3;
        let end = offsets[index + 1] as usize * 3;
        estimated_cap_cells(&vertices[start..end], resolution)
    };
    if let Some(candidates) = candidates.filter(|candidates| {
        should_test_candidates(
            restrict_output,
            sampled_total(polygon_count, estimated_cells) as f64,
            polygon_count,
            candidates.len(),
        )
    }) {
        let prepare = |index| {
            let start = offsets[index] as usize;
            let end = offsets[index + 1] as usize;
            PreparedFootprint::from_raw(&vertices[start * 3..end * 3])
                .map_err(|error| format!("geometry[{index}]: {error}"))
        };
        return if overlap {
            compute_candidate_coverage::<true, _>(
                polygon_count,
                candidates,
                resolution,
                threads,
                |index| {
                    prepare(index)
                        .map(|footprint| PreparedFootprintOverlap::new(footprint, resolution))
                },
                PreparedFootprintOverlap::z_bounds,
                |footprint, cell, point| footprint.overlaps_cell_at(cell, point),
                |footprint| Some(footprint.longitude_bounds()),
            )
        } else {
            compute_candidate_coverage::<false, _>(
                polygon_count,
                candidates,
                resolution,
                threads,
                prepare,
                PreparedFootprint::z_bounds,
                |footprint, _cell, point| footprint.contains(point),
                |footprint| Some(footprint.longitude_bounds()),
            )
        };
    }
    let parallel_work = accumulated_scan_work(polygon_count, threads, estimated_cells);
    dispatch_coverage(
        polygon_count,
        parallel_work >= SCAN_PARALLEL_MIN_WORK,
        threads,
        |range| compute_mixed_chunk(vertices, offsets, range, resolution, overlap),
    )
}

pub(crate) fn cover(
    vertices: &[f64],
    offsets: &[u64],
    resolution: u8,
    raw_candidates: Option<&[u64]>,
    restrict_output: bool,
    threads: Option<usize>,
    overlap: bool,
) -> NativeResult<Coverage> {
    debug_assert!(resolution <= MAX_RESOLUTION);
    let candidates = candidate_cells(raw_candidates, resolution)?;
    compute_mixed_coverage(
        vertices,
        offsets,
        resolution,
        candidates.as_deref(),
        restrict_output,
        threads,
        overlap,
    )
}

pub(crate) struct PreparedRegionPolygon {
    footprint: PreparedFootprint,
    estimated_fraction: f64,
}

impl PreparedRegionPolygon {
    fn z_bounds(&self) -> (f64, f64) {
        self.footprint.z_bounds()
    }

    fn contains(&self, point: Vec3) -> bool {
        self.footprint.contains(point)
    }

    fn cover(&self, resolution: u8, cells: &mut Vec<u64>) -> NativeResult<()> {
        self.footprint.cover(resolution, cells)
    }

    fn cover_overlap(&self, resolution: u8, cells: &mut Vec<u64>) -> NativeResult<()> {
        self.footprint.cover_overlap(resolution, cells)
    }

    fn estimated_cells(&self, resolution: u8) -> usize {
        (self.estimated_fraction * raw_cell_count(resolution) as f64) as usize
    }
}

pub(crate) fn prepare_region_polygon(
    vertices: &[f64],
    ring_offsets: &[u64],
    first_ring: usize,
    last_ring: usize,
) -> Result<PreparedRegionPolygon, String> {
    let rings = (first_ring..last_ring)
        .map(|ring| {
            let start = ring_offsets[ring] as usize * 3;
            let end = ring_offsets[ring + 1] as usize * 3;
            vertices[start..end]
                .chunks_exact(3)
                .map(|value| [value[0], value[1], value[2]])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let outer_start = ring_offsets[first_ring] as usize * 3;
    let outer_end = ring_offsets[first_ring + 1] as usize * 3;
    PreparedFootprint::from_rings(&rings).map(|footprint| PreparedRegionPolygon {
        footprint,
        estimated_fraction: estimated_cap_fraction(&vertices[outer_start..outer_end]),
    })
}

fn region_z_bounds<P: Borrow<PreparedRegionPolygon>>(polygons: &[P]) -> (f64, f64) {
    polygons
        .iter()
        .map(|polygon| polygon.borrow().z_bounds())
        .fold((1.0_f64, -1.0_f64), |bounds, (minimum, maximum)| {
            (bounds.0.min(minimum), bounds.1.max(maximum))
        })
}

fn region_contains<P: Borrow<PreparedRegionPolygon>>(polygons: &[P], point: Vec3) -> bool {
    polygons
        .iter()
        .any(|polygon| polygon.borrow().contains(point))
}

fn cover_prepared_region<P: Borrow<PreparedRegionPolygon>>(
    polygons: &[P],
    resolution: u8,
    cells: &mut Vec<u64>,
    overlap: bool,
) -> NativeResult<()> {
    if let [polygon] = polygons {
        return if overlap {
            polygon.borrow().cover_overlap(resolution, cells)
        } else {
            polygon.borrow().cover(resolution, cells)
        };
    }
    let mut region_cells = Vec::new();
    for polygon in polygons {
        if overlap {
            polygon
                .borrow()
                .cover_overlap(resolution, &mut region_cells)?;
        } else {
            polygon.borrow().cover(resolution, &mut region_cells)?;
        }
    }
    region_cells.sort_unstable();
    region_cells.dedup();
    cells
        .try_reserve(region_cells.len())
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    cells.extend(region_cells);
    Ok(())
}

pub(crate) fn cover_prepared_regions(
    regions: &[&[&PreparedRegionPolygon]],
    resolution: u8,
    raw_candidates: Option<&[u64]>,
    restrict_output: bool,
    threads: Option<usize>,
    overlap: bool,
) -> NativeResult<Coverage> {
    let candidates = candidate_cells(raw_candidates, resolution)?;
    let region_count = regions.len();
    let estimated_cells = |region: usize| {
        regions[region].iter().fold(0_usize, |total, polygon| {
            total.saturating_add(polygon.estimated_cells(resolution))
        })
    };
    if let Some(candidates) = candidates.as_deref().filter(|candidates| {
        should_test_candidates(
            restrict_output,
            sampled_total(region_count, estimated_cells) as f64,
            regions.iter().map(|region| region.len()).sum(),
            candidates.len(),
        )
    }) {
        return if overlap {
            compute_candidate_coverage::<true, _>(
                region_count,
                candidates,
                resolution,
                threads,
                |region| {
                    Ok::<_, String>(
                        regions[region]
                            .iter()
                            .map(|polygon| {
                                PreparedFootprintOverlap::new(&polygon.footprint, resolution)
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                |polygons| {
                    polygons
                        .iter()
                        .map(PreparedFootprintOverlap::z_bounds)
                        .fold((1.0_f64, -1.0_f64), |bounds, (minimum, maximum)| {
                            (bounds.0.min(minimum), bounds.1.max(maximum))
                        })
                },
                |polygons, cell, point| {
                    polygons
                        .iter()
                        .any(|polygon| polygon.overlaps_cell_at(cell, point))
                },
                |polygons| match polygons.as_slice() {
                    [polygon] => Some(polygon.longitude_bounds()),
                    _ => None,
                },
            )
        } else {
            compute_candidate_coverage::<false, _>(
                region_count,
                candidates,
                resolution,
                threads,
                |region| Ok::<_, String>(regions[region]),
                |polygons| region_z_bounds(polygons),
                |polygons, _cell, point| region_contains(polygons, point),
                |polygons| match *polygons {
                    [polygon] => Some(polygon.footprint.longitude_bounds()),
                    _ => None,
                },
            )
        };
    }
    let parallel_work = accumulated_scan_work(region_count, threads, estimated_cells);
    dispatch_coverage(
        region_count,
        parallel_work >= SCAN_PARALLEL_MIN_WORK,
        threads,
        |range| {
            let offset_count = range
                .len()
                .checked_add(1)
                .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
            let mut offsets = Vec::new();
            offsets
                .try_reserve_exact(offset_count)
                .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
            let mut coverage = Coverage {
                cells: Vec::new(),
                offsets,
            };
            coverage.offsets.push(0);
            for region in range {
                cover_prepared_region(regions[region], resolution, &mut coverage.cells, overlap)?;
                coverage.offsets.push(coverage.cells.len() as u64);
            }
            Ok(coverage)
        },
    )
}

pub(super) fn compute_cap_chunk(
    caps: &[Cap],
    range: Range<usize>,
    resolution: u8,
    overlap: bool,
) -> NativeResult<Coverage> {
    let expected_cells = range.clone().fold(0_usize, |total, index| {
        total.saturating_add(expected_cells_for_cap(&caps[index], resolution))
    });
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(expected_cells)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut offsets = Vec::new();
    let offset_count = range
        .len()
        .checked_add(1)
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    offsets
        .try_reserve_exact(offset_count)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut coverage = Coverage { cells, offsets };
    coverage.offsets.push(0);
    for index in range {
        if overlap {
            caps[index].cover_overlap(resolution, &mut coverage.cells)?;
            coverage.offsets.push(coverage.cells.len() as u64);
            continue;
        }
        let mut allocation_error = false;
        visit_cap_ranges(&caps[index], resolution, |cells| {
            if allocation_error {
                return;
            }
            let Ok(additional) = usize::try_from(cells.end - cells.start) else {
                allocation_error = true;
                return;
            };
            if coverage.cells.try_reserve(additional).is_err() {
                allocation_error = true;
                return;
            }
            coverage.cells.extend(cells);
        });
        if allocation_error {
            return Err(NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY));
        }
        coverage.offsets.push(coverage.cells.len() as u64);
    }
    Ok(coverage)
}

pub(crate) fn cover_caps(
    centers: &[f64],
    radii: &[f64],
    resolution: u8,
    raw_candidates: Option<&[u64]>,
    restrict_output: bool,
    threads: Option<usize>,
    overlap: bool,
) -> NativeResult<Coverage> {
    debug_assert!(resolution <= MAX_RESOLUTION);
    let caps = prepare_caps(centers, radii)?;
    let candidates = candidate_cells(raw_candidates, resolution)?;
    // Radii price the batch exactly here, so no sampling is needed.
    if let Some(candidates) = candidates.as_deref().filter(|candidates| {
        should_test_candidates(
            restrict_output,
            expected_total_hits(radii, resolution),
            caps.len(),
            candidates.len(),
        )
    }) {
        let plan_for = |parallel| {
            plan_item_candidates(&caps, candidates, resolution, parallel, |cap: &Cap| {
                (cap.minimum_z, cap.maximum_z)
            })
        };
        if overlap {
            // Bind every cap to the resolution once, rather than relocating
            // each axis cell for every candidate it is tested against.
            let overlaps = try_collect_indexed(caps.len(), false, |index| {
                CapOverlap::new(&caps[index], resolution)
            })?;
            let compute_planned = |plan: &CandidatePlan, parallel| {
                compute_planned_candidates::<true>(
                    caps.len(),
                    plan,
                    candidates,
                    resolution,
                    parallel,
                    |index, cell, point| overlaps[index].overlaps_cell_at(cell, point),
                    |_| None,
                )
            };
            let preparation_work = candidate_preparation_work(caps.len(), candidates.len(), 0);
            if threads != Some(1) && preparation_work >= CANDIDATE_PARALLEL_MIN_VISITS {
                return run_with_parallelism(caps.len(), true, threads, |parallel| {
                    let plan = plan_for(parallel)?;
                    compute_planned(&plan, parallel)
                });
            }

            let plan = plan_for(false)?;
            return run_with_parallelism(
                caps.len(),
                plan.total_visits >= CANDIDATE_PARALLEL_MIN_VISITS,
                threads,
                |parallel| compute_planned(&plan, parallel),
            );
        }
        let compute_planned = |plan: &CandidatePlan, parallel| {
            compute_planned_candidates::<false>(
                caps.len(),
                plan,
                candidates,
                resolution,
                parallel,
                |index, _cell, point| caps[index].contains(point),
                |_| None,
            )
        };
        // Caps arrive prepared, so only planning and the candidate-center cache
        // remain to absorb; the cache alone can reach
        // `CANDIDATE_CENTER_CACHE_MAX_BYTES` of center decoding, which must not
        // be paid serially ahead of a parallel dispatch.
        let preparation_work = candidate_preparation_work(caps.len(), candidates.len(), 0);
        if threads != Some(1) && preparation_work >= CANDIDATE_PARALLEL_MIN_VISITS {
            return run_with_parallelism(caps.len(), true, threads, |parallel| {
                let plan = plan_for(parallel)?;
                compute_planned(&plan, parallel)
            });
        }

        let plan = plan_for(false)?;
        return run_with_parallelism(
            caps.len(),
            plan.total_visits >= CANDIDATE_PARALLEL_MIN_VISITS,
            threads,
            |parallel| compute_planned(&plan, parallel),
        );
    }

    let parallel_work = caps.iter().fold(
        caps.len().saturating_mul(SCAN_PREPARATION_WORK),
        |total, cap| total.saturating_add(expected_cells_for_cap(cap, resolution)),
    );
    dispatch_coverage(
        caps.len(),
        parallel_work >= SCAN_PARALLEL_MIN_WORK,
        threads,
        |range| compute_cap_chunk(&caps, range, resolution, overlap),
    )
}

pub(super) fn zeroed_cap_deltas(cell_count: usize) -> NativeResult<Vec<i64>> {
    let length = cell_count.checked_add(1).ok_or_else(|| {
        NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.")
    })?;
    let mut deltas = Vec::new();
    deltas.try_reserve_exact(length).map_err(|_| {
        NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.")
    })?;
    deltas.resize(length, 0_i64);
    Ok(deltas)
}

pub(super) fn zeroed_cap_deltas_i32(cell_count: usize) -> NativeResult<Vec<i32>> {
    let length = cell_count.checked_add(1).ok_or_else(|| {
        NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.")
    })?;
    let mut deltas = Vec::new();
    deltas.try_reserve_exact(length).map_err(|_| {
        NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.")
    })?;
    deltas.resize(length, 0_i32);
    Ok(deltas)
}

pub(super) fn add_cap_deltas(deltas: &mut [i64], cap: &Cap, resolution: u8) {
    visit_cap_ranges(cap, resolution, |cells| {
        deltas[cells.start as usize] += 1;
        deltas[cells.end as usize] -= 1;
    });
}

pub(super) fn add_cap_deltas_i32(deltas: &mut [i32], cap: &Cap, resolution: u8) {
    visit_cap_ranges(cap, resolution, |cells| {
        deltas[cells.start as usize] += 1;
        deltas[cells.end as usize] -= 1;
    });
}

const MAX_DELTA_ENTRIES_I32: usize = (16 << 20) / size_of::<i32>();

/// Bit i is set when cap i needs the full geometry or input validation.
/// De-interleaving into 32-wide arrays lets the compiler emit wide FMA SIMD.
#[allow(
    clippy::manual_range_contains,
    reason = "Bitwise comparisons let the compiler test cap axes in parallel without short-circuiting."
)]
#[inline(always)]
fn regional_cap_mask_kernel(centers: &[f64], radii: &[f64], anchor: Vec3, reach: f64) -> u32 {
    let n = radii.len();
    let mut xs = [0.0; 32];
    let mut ys = [0.0; 32];
    let mut zs = [0.0; 32];
    let mut rs = [0.0; 32];
    for i in 0..n {
        xs[i] = centers[3 * i];
        ys[i] = centers[3 * i + 1];
        zs[i] = centers[3 * i + 2];
        rs[i] = radii[i];
    }
    let mut need = [false; 32];
    for i in 0..32 {
        let x = xs[i];
        let y = ys[i];
        let z = zs[i];
        let radius = rs[i];
        let length = x * x + y * y + z * z;
        let extent = radius + reach;
        let threshold = 1.0 - 0.5 * extent * extent - 64.0 * f64::EPSILON;
        let projection = (x * anchor[0] + y * anchor[1] + z * anchor[2]).max(0.0);
        let outside = (radius >= 0.0)
            & (radius <= std::f64::consts::PI)
            & (length >= f64::MIN_POSITIVE)
            & (length <= f64::MAX)
            & (threshold > 0.0)
            & (projection * projection < (threshold * threshold) * length);
        need[i] = !outside;
    }
    let mut mask = 0_u32;
    for (i, &flag) in need[..n].iter().enumerate() {
        mask |= u32::from(flag) << i;
    }
    mask
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn regional_cap_mask_avx2_fma(
    centers: &[f64],
    radii: &[f64],
    anchor: Vec3,
    reach: f64,
) -> u32 {
    regional_cap_mask_kernel(centers, radii, anchor, reach)
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
unsafe fn regional_cap_mask_avx512(
    centers: &[f64],
    radii: &[f64],
    anchor: Vec3,
    reach: f64,
) -> u32 {
    regional_cap_mask_kernel(centers, radii, anchor, reach)
}

#[inline]
fn select_regional_cap_mask() -> fn(&[f64], &[f64], Vec3, f64) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(has_avx512)]
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            return |c, r, a, reach| unsafe { regional_cap_mask_avx512(c, r, a, reach) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return |c, r, a, reach| unsafe { regional_cap_mask_avx2_fma(c, r, a, reach) };
        }
    }
    regional_cap_mask_kernel
}

/// Count a dense regional selection by rejecting distant caps before preparing
/// their geometry, then scanning just the latitude rings that reach the region.
fn regional_cap_counts(
    centers: &[f64],
    radii: &[f64],
    cells: &[u64],
    resolution: u8,
    threads: Option<usize>,
) -> NativeResult<Option<Vec<i64>>> {
    if cells.len() < 128 || radii.len() < 128 || resolution > MAX_CACHED_SCAN_RING_RESOLUTION {
        return Ok(None);
    }
    let first = *cells.iter().min().unwrap();
    let last = *cells.iter().max().unwrap();
    // Leave invalid selections to the usual validation and error ordering.
    if last >= raw_cell_count(resolution) {
        return Ok(None);
    }
    let span = first..last + 1;
    let length = span.end - first;
    // Bound the cost of zeroing and prefix-summing scratch, even for sparse
    // selections near a pole or on a very high resolution grid.
    if length > (1 << 20) || length > (radii.len() as u64).saturating_mul(32) {
        return Ok(None);
    }
    let nside = 1 << resolution;
    let rings = ring_of_cell(last, nside) - ring_of_cell(first, nside) + 1;
    if cells.len() as u64 / rings < 16 {
        return Ok(None);
    }

    // Any selected center lies within reach of this anchor. Stop constructing
    // the bound as soon as the selection proves too wide for regional pruning.
    let north = center(first, resolution);
    let south = center(last, resolution);
    let diagonal = std::array::from_fn(|k| north[k] - south[k]);
    if dot(diagonal, diagonal) > 0.25 {
        return Ok(None);
    }
    let anchor = normalize(std::array::from_fn(|k| north[k] + south[k]))?;
    let mut reach_squared: f64 = 0.0;
    for &cell in cells {
        let point = center(cell, resolution);
        let offset = std::array::from_fn(|k| point[k] - anchor[k]);
        reach_squared = reach_squared.max(dot(offset, offset));
        if reach_squared > 0.25 {
            return Ok(None);
        }
    }
    let reach = reach_squared.sqrt() + CONTAINMENT_EPSILON;
    let mask_fn = select_regional_cap_mask();
    let use_i32_deltas = radii.len() <= i32::MAX as usize;
    let chunk = |range: Range<usize>| {
        let mut uniform = 0_i64;
        let caps = centers[3 * range.start..3 * range.end]
            .chunks(3 * 32)
            .zip(radii[range.clone()].chunks(32))
            .enumerate()
            .flat_map(|(block, (xyz, radii))| {
                let mut mask = mask_fn(xyz, radii, anchor, reach);
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let i = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    Some((
                        block * 32 + i,
                        [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]],
                        radii[i],
                    ))
                })
            })
            .filter_map(|(i, axis, radius)| {
                let (axis, radius) = match cap_input(axis, radius, range.start + i) {
                    Ok(input) => input,
                    Err(error) => return Some(Err(NativeError::from(error))),
                };
                // 2 sin(r/2) >= r - r^3/24. The chord triangle inequality
                // then certifies all selected centers with one comparison.
                let inner = radius * (1.0 - radius * radius / 24.0) - reach;
                let d = std::array::from_fn(|k| axis[k] - anchor[k]);
                if inner > 0.0 && dot(d, d) + 64.0 * f64::EPSILON < inner * inner {
                    uniform += 1;
                    return None;
                }
                Some(Ok(scan_cap(axis, radius)))
            });
        let mut counts = if use_i32_deltas {
            count_caps_in_cell_span_i32(caps, resolution, cells, span.clone())?
        } else {
            count_caps_in_cell_span(caps, resolution, cells, span.clone())?
        };
        if uniform != 0 {
            for value in &mut counts {
                *value += uniform;
            }
        }
        Ok(counts)
    };
    // Each worker owns one span and its selected counts. Share the same
    // scratch budget as the dense counter and amortize each new span.
    let entries = length as usize + 1;
    let max_workers = (MAX_DELTA_ENTRIES_I32 / entries.saturating_add(cells.len()))
        .min(radii.len() / (entries / 8).max(4096))
        .max(1);
    run_with_parallelism(max_workers, max_workers > 1, threads, |parallel| {
        let workers = if parallel {
            max_workers.min(rayon::current_num_threads())
        } else {
            1
        };
        sum_cap_chunks(radii.len(), workers, chunk).map(Some)
    })
}

// A cap's axis lies within one chord radius of every site it covers.
const CAP_BINS_PER_AXIS: usize = 8;

fn cap_bin(coordinate: f64) -> usize {
    (((coordinate + 1.0) * (CAP_BINS_PER_AXIS as f64 / 2.0)) as usize).min(CAP_BINS_PER_AXIS - 1)
}

fn count_direct_caps(caps: &[[f64; 4]], point: Vec3) -> i64 {
    caps.iter()
        .filter(|cap| squared_chord_contains([cap[0], cap[1], cap[2]], cap[3], point))
        .count() as i64
}

struct CapBins {
    bins: Vec<Vec<[f64; 4]>>,
    reach: f64,
}

impl CapBins {
    fn count(&self, point: Vec3) -> i64 {
        let [x, y, z] = point
            .map(|coordinate| cap_bin(coordinate - self.reach)..=cap_bin(coordinate + self.reach));
        let mut count = 0;
        for i in x {
            for j in y.clone() {
                let base = (i * CAP_BINS_PER_AXIS + j) * CAP_BINS_PER_AXIS;
                for bin in &self.bins[base + z.start()..=base + z.end()] {
                    count += count_direct_caps(bin, point);
                }
            }
        }
        count
    }
}

/// Count how many caps contain each cell.
///
/// Returns `None` for a selected query when building coverage once and counting
/// it is the cheaper way to get the same answer; the caller does that instead.
pub(crate) fn count_caps_per_cell(
    centers: &[f64],
    radii: &[f64],
    resolution: u8,
    raw_cells: Option<&[u64]>,
    threads: Option<usize>,
) -> NativeResult<Option<Vec<i64>>> {
    debug_assert!(resolution <= MAX_RESOLUTION);
    if radii.len() > i64::MAX as usize {
        return Err("Too many caps to represent overlap counts as int64."
            .to_owned()
            .into());
    }
    // Choose before preparing geometry: a compact selection can accumulate
    // ring spans directly; wider selections can still fall back to coverage.
    let mut selected_span = None;
    if let Some(cells) = raw_cells {
        if let Some(counts) = regional_cap_counts(centers, radii, cells, resolution, threads)? {
            return Ok(Some(counts));
        }
        let expected_hits = expected_total_hits(radii, resolution);
        if scanning_beats_testing(expected_hits, radii.len(), cells.len()) {
            validate_cell_range(cells, resolution, "cells")?;
            let first = cells.iter().copied().min().unwrap_or(0);
            let end = cells.iter().copied().max().map_or(0, |last| last + 1);
            // Only scan a span smaller than the expected hit list it replaces.
            // Cap scratch at about 64 MiB; wider spans use coverage fallback.
            if end - first > (1 << 23) || (end - first) as f64 > expected_hits {
                return Ok(None);
            }
            selected_span = Some(first..end);
        }
    }
    let raw_cells_total = raw_cell_count(resolution);
    let cell_count = usize::try_from(raw_cells_total).map_err(|_| {
        NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.")
    })?;
    if let Some(cells) = raw_cells {
        if let Some(span) = selected_span {
            let mut caps = prepare_caps(centers, radii)?;
            sort_caps_for_deltas(&mut caps, (span.end - span.start) as usize);
            return count_caps_in_cell_span(caps.iter().map(Ok), resolution, cells, span).map(Some);
        }
        if let Err(cell_error) = validate_cell_range(cells, resolution, "cells") {
            // Direct counting has always reported invalid caps before invalid cells.
            cap_inputs(centers, radii, 0).try_for_each(|input| input.map(|_| ()))?;
            return Err(cell_error.into());
        }
        // A regional selection cannot meet caps outside its Cartesian bounds.
        // Only pay for another center decode when enough tests can be saved.
        let mut minimum = [f64::INFINITY; 3];
        let mut maximum = [f64::NEG_INFINITY; 3];
        let prune = radii.len() as f64 > CELL_DECODE_TESTS;
        if prune {
            for point in cells.iter().map(|&cell| center(cell, resolution)) {
                for axis in 0..3 {
                    minimum[axis] = minimum[axis].min(point[axis]);
                    maximum[axis] = maximum[axis].max(point[axis]);
                }
            }
        }
        let memory_error = |_| {
            NativeError::out_of_memory(
                "Selected cap-count working data is too large to fit in memory.",
            )
        };
        // A compact selection already prunes against its bounding box. For
        // scattered sites, bin narrow caps once and reuse the bins at each site.
        let mut bins = None;
        if cells.len() >= 64 && radii.len() >= 1024 && (0..3).any(|k| maximum[k] - minimum[k] > 0.5)
        {
            let radius = radii.iter().copied().fold(0.0, f64::max);
            if radius <= 0.5 {
                bins = Some(CapBins {
                    bins: try_collect_indexed(CAP_BINS_PER_AXIS.pow(3), false, |_| Vec::new())?,
                    // An arc bounds its chord. Include the tolerance applied by cap_input.
                    reach: radius + CONTAINMENT_EPSILON + 32.0 * f64::EPSILON,
                });
            }
        }
        let mut tested_caps = Vec::new();
        if bins.is_none() {
            tested_caps
                .try_reserve_exact(radii.len())
                .map_err(memory_error)?;
        }
        for input in cap_inputs(centers, radii, 0) {
            let (axis, radius) = input?;
            if prune && radius <= std::f64::consts::FRAC_PI_2 {
                let mut distance = 0.0;
                for k in 0..3 {
                    let delta = (minimum[k] - axis[k]).max(axis[k] - maximum[k]).max(0.0);
                    distance += delta * delta;
                }
                // A chord is no longer than its arc.
                if distance > radius * radius + 16.0 * f64::EPSILON {
                    continue;
                }
            }
            let packed = packed_cap_center(axis, radius);
            if let Some(bins) = &mut bins {
                let [x, y, z] = axis.map(cap_bin);
                let bin = &mut bins.bins[(x * CAP_BINS_PER_AXIS + y) * CAP_BINS_PER_AXIS + z];
                bin.try_reserve(1).map_err(memory_error)?;
                bin.push(packed);
            } else {
                tested_caps.push(packed);
            }
        }
        let work = cells.len().saturating_mul(if bins.is_some() {
            radii.len() / CAP_BINS_PER_AXIS
        } else {
            tested_caps.len()
        });
        let all_direct = tested_caps.iter().all(|cap| cap[3] >= 0.0);
        let mut counts = Vec::new();
        counts.try_reserve_exact(cells.len()).map_err(|_| {
            NativeError::out_of_memory("Selected cap-count result is too large to fit in memory.")
        })?;
        counts.resize(cells.len(), 0_i64);
        return Ok(Some(run_with_parallelism(
            cells.len(),
            work >= CANDIDATE_PARALLEL_MIN_VISITS,
            threads,
            |parallel| {
                let count = |cell: u64| {
                    let point = center(cell, resolution);
                    if let Some(bins) = &bins {
                        return bins.count(point);
                    }
                    if all_direct {
                        count_direct_caps(&tested_caps, point)
                    } else {
                        tested_caps
                            .iter()
                            .filter(|cap| packed_center_contains(cap, point))
                            .count() as i64
                    }
                };
                if parallel {
                    counts
                        .par_iter_mut()
                        .zip(cells.par_iter())
                        .for_each(|(output, &cell)| *output = count(cell));
                } else {
                    for (output, &cell) in counts.iter_mut().zip(cells) {
                        *output = count(cell);
                    }
                }
                counts
            },
        )));
    }
    // At resolution 8 (3 MiB i32 grid), tile into disjoint L2-hot latitude
    // bands over a single grid so all threads run the SIMD band kernel without
    // per-worker grid duplication or L3 thrashing.
    if radii.len() <= i32::MAX as usize && resolution == 8 {
        let nside = 1_usize << resolution;
        if radii.len() >= 8 * nside {
            return run_with_parallelism(radii.len(), radii.len() >= 4096, threads, |parallel| {
                let workers = if parallel {
                    rayon::current_num_threads().min(radii.len() / 512).max(1)
                } else {
                    1
                };
                count_caps_tiled(centers, radii, resolution, cell_count, workers).map(Some)
            });
        }
    }
    // For a large batch on a compact grid (resolution <= 7), give each worker
    // its own L2-resident i32 deltas so it consumes each cap once.
    if radii.len() <= i32::MAX as usize {
        let max_workers = (MAX_DELTA_ENTRIES_I32 / (cell_count + 1))
            .min(radii.len() / (cell_count / 64).max(2048));
        if max_workers >= 2 {
            return run_with_parallelism(max_workers, true, threads, |parallel| {
                let workers = if parallel {
                    max_workers.min(rayon::current_num_threads())
                } else {
                    1
                };
                count_caps_by_input(centers, radii, resolution, cell_count, workers).map(Some)
            });
        }
    }
    let mut caps = prepare_caps(centers, radii)?;
    if caps.is_empty() {
        let mut counts = zeroed_cap_deltas(cell_count)?;
        counts.pop();
        return Ok(Some(counts));
    }

    sort_caps_for_deltas(&mut caps, cell_count);
    // Sample the ring visits so planning stays cheap even on a large batch.
    let ring_visits = sampled_total(caps.len(), |index| {
        cap_count_ring_visits(&caps[index], resolution)
    });
    let parallel_worthwhile = ring_visits >= DENSE_ACCUMULATOR_PARALLEL_MIN_RING_VISITS;
    run_with_parallelism(caps.len(), parallel_worthwhile, threads, |parallel| {
        let worker_count = if parallel {
            rayon::current_num_threads().min(caps.len())
        } else {
            1
        };
        count_caps_chunked(&caps, resolution, cell_count, worker_count).map(Some)
    })
}

// Above about 2 MiB of deltas, the +1/-1 writes of caps in input order miss
// cache on nearly every ring. Caps sorted by latitude visit neighbouring rings
// in turn. Counting does not depend on cap order.
const SORTED_CAP_DELTAS_MIN_CELLS: usize = 1 << 18;

fn sort_caps_for_deltas(caps: &mut [Cap], delta_cells: usize) {
    if delta_cells >= SORTED_CAP_DELTAS_MIN_CELLS {
        caps.sort_unstable_by(|a, b| a.minimum_z.total_cmp(&b.minimum_z));
    }
}

/// Count only the bounded RING span containing a selection, without cell hits.
fn count_caps_in_cell_span<T: Borrow<Cap>>(
    caps: impl IntoIterator<Item = NativeResult<T>>,
    resolution: u8,
    cells: &[u64],
    span: Range<u64>,
) -> NativeResult<Vec<i64>> {
    let mut deltas = zeroed_cap_deltas((span.end - span.start) as usize)?;
    if !span.is_empty() {
        let nside = 1_u64 << resolution;
        let first_ring = ring_of_cell(span.start, nside);
        let last_ring = ring_of_cell(span.end - 1, nside);
        for cap in caps {
            let cap = cap?;
            let cap = cap.borrow();
            let mut count_range = |range: Range<u64>| {
                let start = range.start.max(span.start);
                let end = range.end.min(span.end);
                if start < end {
                    deltas[(start - span.start) as usize] += 1;
                    deltas[(end - span.start) as usize] -= 1;
                }
            };
            if cap.full_sphere {
                count_range(span.clone());
            } else {
                let (first, last) = grid::cap_ring_range(nside, cap.minimum_z, cap.maximum_z);
                visit_cap_ranges_in_rings(
                    cap,
                    resolution,
                    first.max(first_ring),
                    last.min(last_ring),
                    count_range,
                );
            }
        }
    }
    let mut running = 0;
    for delta in &mut deltas {
        running += *delta;
        *delta = running;
    }
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(cells.len())
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    counts.extend(
        cells
            .iter()
            .map(|&cell| deltas[(cell - span.start) as usize]),
    );
    Ok(counts)
}

/// Same as `count_caps_in_cell_span` with compact i32 deltas (valid when total
/// caps <= i32::MAX), halving L2/L3 cache traffic during span accumulation.
fn count_caps_in_cell_span_i32<T: Borrow<Cap>>(
    caps: impl IntoIterator<Item = NativeResult<T>>,
    resolution: u8,
    cells: &[u64],
    span: Range<u64>,
) -> NativeResult<Vec<i64>> {
    let mut deltas = zeroed_cap_deltas_i32((span.end - span.start) as usize)?;
    if !span.is_empty() {
        let nside = 1_u64 << resolution;
        let first_ring = ring_of_cell(span.start, nside);
        let last_ring = ring_of_cell(span.end - 1, nside);
        for cap in caps {
            let cap = cap?;
            let cap = cap.borrow();
            let mut count_range = |range: Range<u64>| {
                let start = range.start.max(span.start);
                let end = range.end.min(span.end);
                if start < end {
                    deltas[(start - span.start) as usize] += 1;
                    deltas[(end - span.start) as usize] -= 1;
                }
            };
            if cap.full_sphere {
                count_range(span.clone());
            } else {
                let (first, last) = grid::cap_ring_range(nside, cap.minimum_z, cap.maximum_z);
                visit_cap_ranges_in_rings(
                    cap,
                    resolution,
                    first.max(first_ring),
                    last.min(last_ring),
                    count_range,
                );
            }
        }
    }
    let mut running = 0_i32;
    for delta in &mut deltas {
        running += *delta;
        *delta = running;
    }
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(cells.len())
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    counts.extend(
        cells
            .iter()
            .map(|&cell| i64::from(deltas[(cell - span.start) as usize])),
    );
    Ok(counts)
}

fn count_caps_by_input(
    centers: &[f64],
    radii: &[f64],
    resolution: u8,
    cell_count: usize,
    workers: usize,
) -> NativeResult<Vec<i64>> {
    let oom =
        || NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.");
    if workers == 1 {
        let mut deltas = zeroed_cap_deltas_i32(cell_count)?;
        add_cap_batch(centers, radii, 0, resolution, &mut deltas)?;
        let mut counts = Vec::new();
        counts.try_reserve_exact(cell_count).map_err(|_| oom())?;
        let mut running = 0_i64;
        for &d in &deltas[..cell_count] {
            running += i64::from(d);
            debug_assert!(running >= 0);
            counts.push(running);
        }
        return Ok(counts);
    }
    let cap_count = radii.len();
    let size = cap_count.div_ceil(workers);
    let results = try_collect_indexed(cap_count.div_ceil(size), true, |i| {
        let start = i * size;
        let end = ((i + 1) * size).min(cap_count);
        let mut deltas = zeroed_cap_deltas_i32(cell_count)?;
        add_cap_batch(
            &centers[3 * start..3 * end],
            &radii[start..end],
            start,
            resolution,
            &mut deltas,
        )?;
        Ok::<_, NativeError>(deltas)
    })?;
    let mut parts = Vec::with_capacity(results.len());
    for part in results {
        parts.push(part?);
    }
    let mut counts = Vec::new();
    counts.try_reserve_exact(cell_count).map_err(|_| oom())?;
    if cell_count < (1 << 17) {
        // Single-pass tiled merge + prefix sum keeps all worker delta slices in L1.
        let mut running = 0_i64;
        let mut base = 0;
        while base < cell_count {
            let end = (base + 512).min(cell_count);
            let len = end - base;
            let mut tile = [0_i32; 512];
            for part in &parts {
                let slice = &part[base..end];
                for i in 0..len {
                    tile[i] += slice[i];
                }
            }
            for &delta in &tile[..len] {
                running += i64::from(delta);
                debug_assert!(running >= 0);
                counts.push(running);
            }
            base = end;
        }
        return Ok(counts);
    }
    // Two-pass parallel merge + prefix sum for larger grids (res 7 and 8).
    counts.resize(cell_count, 0_i64);
    let num_chunks = workers.saturating_mul(2).min(cell_count).max(1);
    let chunk_len = cell_count.div_ceil(num_chunks);
    let totals: Vec<i64> = counts
        .par_chunks_mut(chunk_len)
        .enumerate()
        .map(|(chunk_idx, out)| {
            let chunk_start = chunk_idx * chunk_len;
            let mut running = 0_i64;
            let mut local_base = 0;
            while local_base < out.len() {
                let len = (out.len() - local_base).min(512);
                let start = chunk_start + local_base;
                let end = start + len;
                let mut tile = [0_i32; 512];
                for part in &parts {
                    let slice = &part[start..end];
                    for i in 0..len {
                        tile[i] += slice[i];
                    }
                }
                for i in 0..len {
                    running += i64::from(tile[i]);
                    out[local_base + i] = running;
                }
                local_base += len;
            }
            running
        })
        .collect();
    let mut offsets = Vec::with_capacity(totals.len());
    let mut prefix = 0_i64;
    for total in totals {
        offsets.push(prefix);
        prefix += total;
    }
    counts
        .par_chunks_mut(chunk_len)
        .zip(offsets.par_iter())
        .skip(1)
        .for_each(|(out, &offset)| {
            if offset != 0 {
                for value in out {
                    *value += offset;
                    debug_assert!(*value >= 0);
                }
            }
        });
    Ok(counts)
}

/// Stream input caps in cache-friendly batches through disjoint latitude bands.
/// Total delta memory is one grid of `i32`s (`768 KiB` at res 7, `3 MiB` at res 8),
/// partitioned into 16 bands (`48 KiB` / `192 KiB` each) that stay L1/L2-hot
/// during SIMD accumulation and prefix-sum cleanly in a single parallel pass.
fn count_caps_tiled(
    centers: &[f64],
    radii: &[f64],
    resolution: u8,
    cell_count: usize,
    workers: usize,
) -> NativeResult<Vec<i64>> {
    let oom =
        || NativeError::out_of_memory("Dense cap-count result is too large to fit in memory.");
    let nside = 1_u64 << resolution;
    let ring_count = (4 * nside - 1) as usize;
    const BAND_COUNT: usize = 16;
    let band_rings = ring_count.div_ceil(BAND_COUNT);
    let actual_bands = ring_count.div_ceil(band_rings);

    let mut band_meta = Vec::with_capacity(actual_bands);
    let mut band_deltas = Vec::with_capacity(actual_bands);
    for b in 0..actual_bands {
        let first_ring = b * band_rings;
        let end_ring = (first_ring + band_rings).min(ring_count);
        let cell_start = ring_start(nside, first_ring as u64 + 1);
        let cell_end = ring_start(nside, end_ring as u64 + 1);
        band_meta.push((first_ring, end_ring, cell_start, cell_end));
        band_deltas.push(zeroed_cap_deltas_i32((cell_end - cell_start) as usize)?);
    }

    const BATCH_CAPS: usize = 65_536;
    let total_caps = radii.len();
    let parallel = workers > 1;
    // Reuse worker chunk buffers across batches to avoid repeated mmap/munmap churn.
    let mut chunks: Vec<BandedChunk> = (0..workers)
        .map(|_| BandedChunk::with_bands(actual_bands))
        .collect();
    let mut batch_start = 0;
    while batch_start < total_caps {
        let batch_end = (batch_start + BATCH_CAPS).min(total_caps);
        let batch_len = batch_end - batch_start;
        let prep_workers = workers.min(batch_len.div_ceil(1024)).max(1);
        let chunk_size = batch_len.div_ceil(prep_workers);
        let num_chunks = batch_len.div_ceil(chunk_size);
        let active = &mut chunks[..num_chunks];
        if parallel && num_chunks > 1 {
            let results: Vec<NativeResult<()>> = active
                .par_iter_mut()
                .enumerate()
                .map(|(i, chunk)| {
                    let s = batch_start + i * chunk_size;
                    let e = (s + chunk_size).min(batch_end);
                    prepare_cap_chunk_to_bands(
                        &centers[3 * s..3 * e],
                        &radii[s..e],
                        s,
                        resolution,
                        band_rings,
                        chunk,
                    )
                })
                .collect();
            // Preserve global input-order error reporting before accumulating.
            for res in results {
                res?;
            }
        } else {
            for (i, chunk) in active.iter_mut().enumerate() {
                let s = batch_start + i * chunk_size;
                let e = (s + chunk_size).min(batch_end);
                prepare_cap_chunk_to_bands(
                    &centers[3 * s..3 * e],
                    &radii[s..e],
                    s,
                    resolution,
                    band_rings,
                    chunk,
                )?;
            }
        }
        if parallel {
            band_deltas
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(b, deltas)| {
                    let (first_ring, end_ring, cell_start, _) = band_meta[b];
                    count_band_caps(
                        active, b, resolution, first_ring, end_ring, cell_start, deltas,
                    )
                })?;
        } else {
            for (b, deltas) in band_deltas.iter_mut().enumerate() {
                let (first_ring, end_ring, cell_start, _) = band_meta[b];
                count_band_caps(
                    active, b, resolution, first_ring, end_ring, cell_start, deltas,
                )?;
            }
        }
        batch_start = batch_end;
    }

    // Every ring is contained within one band, so the running prefix sum enters
    // every band at 0 and each band converts directly to i64 in one pass.
    let mut counts = Vec::new();
    counts.try_reserve_exact(cell_count).map_err(|_| oom())?;
    counts.resize(cell_count, 0_i64);
    let mut out_slices = Vec::with_capacity(actual_bands);
    let mut tail = counts.as_mut_slice();
    for &(_, _, cell_start, cell_end) in &band_meta {
        let len = (cell_end - cell_start) as usize;
        let (head, rest) = tail.split_at_mut(len);
        out_slices.push(head);
        tail = rest;
    }
    let write_band = |(deltas, out): (&Vec<i32>, &mut &mut [i64])| {
        let mut running = 0_i64;
        for (&d, dst) in deltas[..out.len()].iter().zip(out.iter_mut()) {
            running += i64::from(d);
            debug_assert!(running >= 0);
            *dst = running;
        }
    };
    if parallel {
        band_deltas
            .par_iter()
            .zip(out_slices.par_iter_mut())
            .for_each(write_band);
    } else {
        band_deltas
            .iter()
            .zip(out_slices.iter_mut())
            .for_each(write_band);
    }
    Ok(counts)
}

fn sum_cap_chunks(
    cap_count: usize,
    workers: usize,
    chunk: impl Fn(Range<usize>) -> NativeResult<Vec<i64>> + Sync,
) -> NativeResult<Vec<i64>> {
    if workers == 1 {
        return chunk(0..cap_count);
    }
    let size = cap_count.div_ceil(workers);
    let parts = try_collect_indexed(cap_count.div_ceil(size), true, |i| {
        chunk(i * size..((i + 1) * size).min(cap_count))
    })?;
    let mut parts = parts.into_iter();
    let mut counts = parts.next().expect("nonempty cap batch")?;
    for part in parts {
        for (sum, value) in counts.iter_mut().zip(part?) {
            *sum += value;
        }
    }
    Ok(counts)
}

fn prefix_sum(values: &mut [i64]) {
    let mut running = 0_i64;
    for value in values {
        running += *value;
        debug_assert!(running >= 0);
        *value = running;
    }
}

/// Split the output at ring boundaries. Each worker owns disjoint cells, so
/// counting needs one output buffer, with no per-worker grid or merge.
fn count_caps_chunked(
    caps: &[Cap],
    resolution: u8,
    cell_count: usize,
    worker_count: usize,
) -> NativeResult<Vec<i64>> {
    if worker_count <= 1 {
        let mut deltas = zeroed_cap_deltas(cell_count)?;
        for cap in caps {
            add_cap_deltas(&mut deltas, cap, resolution);
        }
        prefix_sum(&mut deltas[..cell_count]);
        deltas.pop();
        return Ok(deltas);
    }
    let nside = 1_u64 << resolution;
    let ring_count = 4 * nside - 1;
    let rings_per_chunk = ring_count
        .div_ceil(worker_count.saturating_mul(4) as u64)
        .max(1);
    let mut bands = Vec::new();
    bands
        .try_reserve_exact(caps.len())
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    bands.extend(
        caps.iter()
            .map(|cap| grid::cap_ring_range(nside, cap.minimum_z, cap.maximum_z)),
    );
    let mut deltas = zeroed_cap_deltas(cell_count)?;
    deltas.pop();
    let mut remaining = deltas.as_mut_slice();
    let mut chunks = Vec::new();
    for first in (1..=ring_count).step_by(rings_per_chunk as usize) {
        let last = (first + rings_per_chunk - 1).min(ring_count);
        let start = ring_start(nside, first) as usize;
        let end = ring_start(nside, last + 1) as usize;
        let (chunk, tail) = remaining.split_at_mut(end - start);
        remaining = tail;
        chunks.push((first, last, start, chunk));
    }
    chunks
        .into_par_iter()
        .for_each(|(first, last, start, chunk)| {
            for (cap, &(cap_first, cap_last)) in caps.iter().zip(&bands) {
                if cap_first > last || cap_last < first {
                    continue;
                }
                if cap.full_sphere {
                    chunk[0] += 1;
                    continue;
                }
                visit_cap_ranges_in_rings(
                    cap,
                    resolution,
                    first.max(cap_first),
                    last.min(cap_last),
                    |range| {
                        chunk[range.start as usize - start] += 1;
                        if let Some(end) = chunk.get_mut(range.end as usize - start) {
                            *end -= 1;
                        }
                    },
                );
            }
            prefix_sum(chunk);
        });
    Ok(deltas)
}

fn edge_sample(edge: &[f64], i: usize, name: &str) -> NativeResult<Vec3> {
    let v = &edge[i * 3..i * 3 + 3];
    Ok(normalize([v[0], v[1], v[2]]).map_err(|error| format!("{name}[{i}] {error}"))?)
}

#[inline(always)]
fn sweep_edge_sample(
    edge: &[f64],
    sample: usize,
    source: usize,
    sources: usize,
    name: &str,
) -> NativeResult<Vec3> {
    let i = sample * sources + source;
    let v = &edge[i * 3..i * 3 + 3];
    Ok(normalize([v[0], v[1], v[2]]).map_err(|error| {
        if sources == 1 {
            format!("{name}[{sample}] {error}")
        } else {
            format!("{name}[{sample}, {source}] {error}")
        }
    })?)
}

/// Visit the center-sampled footprints of time-major, aligned sweep edges.
pub(crate) fn visit_sweep_runs(
    left: &[f64],
    right: &[f64],
    sources: usize,
    segments: Range<usize>,
    resolution: u8,
    mut visit: impl FnMut(u32, Range<u64>) -> NativeResult<()>,
) -> NativeResult<()> {
    if segments.is_empty() || sources == 0 {
        return Ok(());
    }
    let mut prev = Vec::new();
    prev.try_reserve_exact(sources)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let start_sample = segments.start;
    for s in 0..sources {
        prev.push((
            sweep_edge_sample(left, start_sample, s, sources, "left_edge_xyz")?,
            sweep_edge_sample(right, start_sample, s, sources, "right_edge_xyz")?,
        ));
    }
    let mut scratch = Vec::new();
    for segment in segments {
        let next_sample = segment + 1;
        let bin = segment as u32;
        for (s, (l, r)) in prev.iter_mut().enumerate() {
            let next_l = sweep_edge_sample(left, next_sample, s, sources, "left_edge_xyz")?;
            let next_r = sweep_edge_sample(right, next_sample, s, sources, "right_edge_xyz")?;
            let vertices = [*l, *r, next_r, next_l];
            *l = next_l;
            *r = next_r;
            visit_sweep_segment_runs(vertices, segment, resolution, &mut scratch, |run| {
                visit(bin, run)
            })?;
        }
    }
    Ok(())
}

pub(super) fn compute_sweep_chunk(
    left: &[f64],
    right: &[f64],
    range: Range<usize>,
    resolution: u8,
    overlap: bool,
) -> NativeResult<Coverage> {
    let count = range.len();
    let expected_cells = count
        .checked_mul(expected_cells_per_strip_segment(resolution))
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(expected_cells)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut offsets = Vec::new();
    let offset_count = count
        .checked_add(1)
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    offsets
        .try_reserve_exact(offset_count)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut coverage = Coverage { cells, offsets };
    coverage.offsets.push(0);
    let mut l = edge_sample(left, range.start, "left_edge_xyz")?;
    let mut r = edge_sample(right, range.start, "right_edge_xyz")?;
    for index in range {
        let next_l = edge_sample(left, index + 1, "left_edge_xyz")?;
        let next_r = edge_sample(right, index + 1, "right_edge_xyz")?;
        let vertices = [l, r, next_r, next_l];
        l = next_l;
        r = next_r;
        if overlap {
            prepare_sweep_footprint(vertices, index)?
                .cover_overlap(resolution, &mut coverage.cells)?;
        } else {
            cover_sweep_segment(vertices, index, resolution, &mut coverage.cells)?;
        }
        coverage.offsets.push(coverage.cells.len() as u64);
    }
    Ok(coverage)
}

pub(crate) fn cover_sweep(
    left: &[f64],
    right: &[f64],
    resolution: u8,
    raw_candidates: Option<&[u64]>,
    restrict_output: bool,
    threads: Option<usize>,
    overlap: bool,
) -> NativeResult<Coverage> {
    debug_assert!(resolution <= MAX_RESOLUTION);
    debug_assert!(left.len().is_multiple_of(3));
    debug_assert!(right.len().is_multiple_of(3));
    debug_assert_eq!(left.len(), right.len());
    let sample_count = left.len() / 3;
    let candidates = candidate_cells(raw_candidates, resolution)?;
    let normalize_samples = |values: &[f64], name: &str| -> NativeResult<Vec<Vec3>> {
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(values.len() / 3)
            .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
        for (index, value) in values.chunks_exact(3).enumerate() {
            samples.push(
                normalize([value[0], value[1], value[2]])
                    .map_err(|error| format!("{name}[{index}] {error}"))?,
            );
        }
        Ok(samples)
    };
    // Check every sample before any segment allocates, so a bad late sample
    // is reported as such rather than after a large partial coverage. The
    // chunks then normalize each sample as they reach it.
    for (values, name) in [(left, "left_edge_xyz"), (right, "right_edge_xyz")] {
        for (index, value) in values.chunks_exact(3).enumerate() {
            vector_scale([value[0], value[1], value[2]])
                .map_err(|error| format!("{name}[{index}] {error}"))?;
        }
    }
    if sample_count < 2 {
        return Ok(Coverage {
            cells: Vec::new(),
            offsets: vec![0],
        });
    }
    let segment_count = sample_count - 1;
    let estimated_cells =
        |index: usize| estimated_cap_cells(&sweep_quad(left, right, index), resolution);
    if let Some(candidates) = candidates.as_deref().filter(|candidates| {
        should_test_candidates(
            restrict_output,
            sampled_total(segment_count, estimated_cells) as f64,
            segment_count,
            candidates.len(),
        )
    }) {
        let l = normalize_samples(left, "left_edge_xyz")?;
        let r = normalize_samples(right, "right_edge_xyz")?;
        let prepare = |i: usize| prepare_sweep_footprint([l[i], r[i], r[i + 1], l[i + 1]], i);
        return if overlap {
            compute_candidate_coverage::<true, _>(
                segment_count,
                candidates,
                resolution,
                threads,
                |index| {
                    prepare(index)
                        .map(|footprint| PreparedFootprintOverlap::new(footprint, resolution))
                },
                PreparedFootprintOverlap::z_bounds,
                |footprint, cell, point| footprint.overlaps_cell_at(cell, point),
                |footprint| Some(footprint.longitude_bounds()),
            )
        } else {
            compute_candidate_coverage::<false, _>(
                segment_count,
                candidates,
                resolution,
                threads,
                prepare,
                PreparedFootprint::z_bounds,
                |footprint, _cell, point| footprint.contains(point),
                |footprint| Some(footprint.longitude_bounds()),
            )
        };
    }
    let parallel_work = accumulated_scan_work(segment_count, threads, estimated_cells);
    dispatch_coverage(
        segment_count,
        parallel_work >= SCAN_PARALLEL_MIN_WORK,
        threads,
        |range| compute_sweep_chunk(left, right, range, resolution, overlap),
    )
}

pub(super) fn candidate_centers(
    plan: &CandidatePlan,
    candidates: &[u64],
    resolution: u8,
    parallel: bool,
) -> NativeResult<Option<Vec<Vec3>>> {
    let Some(range) = candidate_cache_range(plan) else {
        return Ok(None);
    };
    let cells = &candidates[range];
    let mut centers = Vec::new();
    centers
        .try_reserve_exact(cells.len())
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    if parallel {
        centers.resize(cells.len(), [0.0; 3]);
        centers
            .par_iter_mut()
            .zip(cells.par_iter())
            .for_each(|(output, &cell)| *output = center(cell, resolution));
    } else {
        centers.extend(cells.iter().map(|&cell| center(cell, resolution)));
    }
    Ok(Some(centers))
}

/// Cover one chunk of items against a shared candidate cell set.
///
/// `contains` is monomorphized per caller, so the inner loops stay identical to
/// a hand-written version for each item type.
pub(super) fn compute_candidate_chunk_with<const WHOLE_CELL_MARGIN: bool>(
    plan: &CandidatePlan,
    centers: Option<&[Vec3]>,
    candidates: &[u64],
    range: Range<usize>,
    resolution: u8,
    matches: impl Fn(usize, u64, Vec3) -> bool,
    windows: impl Fn(usize) -> Option<LongitudeBounds>,
) -> NativeResult<Coverage> {
    // Candidate hit rates vary from empty to dense; reserving from the full
    // candidate-set size overallocates badly for sparse queries. Grow
    // fallibly as hits arrive instead.
    let cells = Vec::new();
    let mut offsets = Vec::new();
    let offset_count = range
        .len()
        .checked_add(1)
        .ok_or_else(|| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    offsets
        .try_reserve_exact(offset_count)
        .map_err(|_| NativeError::out_of_memory(COVERAGE_OUT_OF_MEMORY))?;
    let mut coverage = Coverage { cells, offsets };
    coverage.offsets.push(0);
    let nside = 1_u64 << resolution;
    let ring_table = cached_scan_rings(resolution);
    for index in range {
        let candidate_range = plan.ranges[index].clone();
        let windows = if candidate_range.len() > CANDIDATE_WINDOW_MIN_BAND {
            windows(index)
        } else {
            None
        };
        if let Some((intervals, interval_count)) = windows {
            // Visit only the candidates inside the item's longitude envelope,
            // one occupied ring at a time, found by binary search.
            let mut band = &candidates[candidate_range];
            while let Some(&next) = band.first() {
                let ring_index = ring_of_cell(next, nside);
                let uncached;
                let scan_ring = if let Some(table) = ring_table {
                    &table[(ring_index - 1) as usize]
                } else {
                    uncached = ScanRing::new(grid::ring_info(nside, ring_index));
                    &uncached
                };
                let start = scan_ring.ring.start;
                let (ring_cells, rest) = band
                    .split_at(band.partition_point(|&cell| cell < start + scan_ring.ring.cells));
                band = rest;
                let (windows, window_count) =
                    ring_offset_windows::<WHOLE_CELL_MARGIN>(scan_ring, intervals, interval_count);
                for &(first, last) in &windows[..window_count] {
                    let low = ring_cells.partition_point(|&cell| cell < start + first);
                    let high = ring_cells.partition_point(|&cell| cell <= start + last);
                    for &cell in &ring_cells[low..high] {
                        if matches(index, cell, center(cell, resolution)) {
                            push_coverage_cell(&mut coverage.cells, cell, 1)?;
                        }
                    }
                }
            }
        } else if let Some(centers) = centers {
            for candidate_index in candidate_range {
                let cell = candidates[candidate_index];
                let point = centers[candidate_index - plan.center_start];
                if matches(index, cell, point) {
                    push_coverage_cell(&mut coverage.cells, cell, 1)?;
                }
            }
        } else {
            for candidate_index in candidate_range {
                let cell = candidates[candidate_index];
                let point = center(cell, resolution);
                if matches(index, cell, point) {
                    push_coverage_cell(&mut coverage.cells, cell, 1)?;
                }
            }
        }
        coverage.offsets.push(coverage.cells.len() as u64);
    }
    Ok(coverage)
}

/// Build the candidate-center cache and cover every item against the plan.
///
/// Both stages honour `parallel`, so a caller that decided to enter a pool
/// keeps the cache construction inside it rather than paying for it serially.
pub(super) fn compute_planned_candidates<const WHOLE_CELL_MARGIN: bool>(
    item_count: usize,
    plan: &CandidatePlan,
    candidates: &[u64],
    resolution: u8,
    parallel: bool,
    matches: impl Fn(usize, u64, Vec3) -> bool + Send + Sync,
    windows: impl Fn(usize) -> Option<LongitudeBounds> + Send + Sync,
) -> NativeResult<Coverage> {
    let windows = |index| {
        windows(index).filter(|(intervals, count)| {
            intervals[..*count]
                .iter()
                .map(|(start, end)| end - start)
                .sum::<f64>()
                < std::f64::consts::TAU
        })
    };
    // Windowed items visit far fewer candidates than the z-band estimate.
    // Use the first item as a cheap hint to avoid building a mostly unused
    // center cache; mixed multipart batches can still decode centers inline.
    let windowed = item_count > 0 && windows(0).is_some();
    let centers = if windowed {
        None
    } else {
        candidate_centers(plan, candidates, resolution, parallel)?
    };
    compute_coverage_chunks(item_count, parallel, |range| {
        compute_candidate_chunk_with::<WHOLE_CELL_MARGIN>(
            plan,
            centers.as_deref(),
            candidates,
            range,
            resolution,
            &matches,
            &windows,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{count_caps_chunked, count_caps_in_cell_span, count_caps_per_cell, raw_cell_count};
    use crate::ring::fixtures::caps_along_equator;
    use crate::ring::shape::prepare_caps;

    #[test]
    fn merge_preserves_cells_and_empty_rows_across_parallel_threshold() {
        for count in [
            0,
            super::PARALLEL_MERGE_MIN_CELLS - 1,
            super::PARALLEL_MERGE_MIN_CELLS,
        ] {
            let expected: Vec<u64> = (0..count as u64).collect();
            let split = count / 3;
            let merged = super::merge_coverages(vec![
                super::Coverage {
                    cells: expected[..split].to_vec(),
                    offsets: vec![0, 0, split as u64],
                },
                super::Coverage {
                    cells: vec![],
                    offsets: vec![0, 0],
                },
                super::Coverage {
                    cells: expected[split..].to_vec(),
                    offsets: vec![0, (count - split) as u64],
                },
            ])
            .unwrap();
            assert_eq!(merged.cells, expected);
            assert_eq!(
                merged.offsets,
                vec![0, 0, split as u64, split as u64, count as u64]
            );
        }
    }

    #[test]
    fn selected_cap_counts_scan_compact_spans_and_decline_wide_ones() {
        let (centers, radii) = caps_along_equator(400, 0.1);
        let cells = (0..300_000_u64).collect::<Vec<_>>();
        let selected = count_caps_per_cell(&centers, &radii, 8, Some(&cells), Some(1))
            .unwrap()
            .expect("a compact selection never materializes hits");
        let dense = count_caps_per_cell(&centers, &radii, 8, None, Some(1))
            .unwrap()
            .unwrap();
        assert_eq!(selected, dense[..cells.len()]);

        let distributed = cells.iter().map(|cell| cell * 10).collect::<Vec<_>>();
        let selected = count_caps_per_cell(&centers, &radii, 9, Some(&distributed), Some(1))
            .unwrap()
            .expect("a distributed selection can still fit bounded scratch");
        let dense = count_caps_per_cell(&centers, &radii, 9, None, Some(1))
            .unwrap()
            .unwrap();
        assert_eq!(
            selected,
            distributed
                .iter()
                .map(|&cell| dense[cell as usize])
                .collect::<Vec<_>>()
        );

        let wide = cells.iter().map(|cell| cell * 40).collect::<Vec<_>>();
        assert!(count_caps_per_cell(
            &centers,
            &vec![0.035; radii.len()],
            10,
            Some(&wide),
            Some(1)
        )
        .unwrap()
        .is_none());
        // Tiny caps must not zero a wide span just because it fits the budget.
        assert!(
            count_caps_per_cell(&centers, &vec![1e-6; radii.len()], 8, Some(&cells), Some(1))
                .unwrap()
                .is_none()
        );

        // The same caps against a small request keep the direct count.
        let few = (0..1000_u64).collect::<Vec<_>>();
        let direct = count_caps_per_cell(&centers, &radii, 8, Some(&few), Some(1)).unwrap();
        assert_eq!(direct.map(|counts| counts.len()), Some(few.len()));
    }

    #[test]
    fn regional_counts_match_point_tests_and_validate_distant_inputs() {
        let (mut axes, mut radii) = caps_along_equator(512, 0.14);
        let resolution = 6;
        // Eight partial rings across the longitude seam, with repeated cells.
        let mut cells = Vec::new();
        for ring in 125..133 {
            let start = super::ring_start(64, ring);
            cells.extend(start..start + 12);
            cells.extend(start + 248..start + 256);
        }
        cells.reverse();
        cells.extend_from_within(..8);
        for (i, axis) in axes.chunks_exact_mut(3).enumerate() {
            let scale = [1.0, 7000.0, 1e-300, 1e300][i % 4];
            axis.iter_mut().for_each(|v| *v *= scale);
        }
        radii[..4].copy_from_slice(&[0.0, 0.5, 2.0, std::f64::consts::PI]);
        let prepared = prepare_caps(&axes, &radii).unwrap();
        let expected: Vec<_> = cells
            .iter()
            .map(|&cell| {
                let point = super::center(cell, resolution);
                prepared.iter().filter(|cap| cap.contains(point)).count() as i64
            })
            .collect();
        let count = |axes: &[f64], radii: &[f64]| {
            super::regional_cap_counts(axes, radii, &cells, resolution, Some(1))
        };
        assert_eq!(count(&axes, &radii).unwrap().unwrap(), expected);
        radii[256] = -0.1;
        assert!(count(&axes, &radii)
            .unwrap_err()
            .to_string()
            .contains("radii_rad[256]"));
        axes[256 * 3] = f64::NAN;
        assert!(count(&axes, &radii)
            .unwrap_err()
            .to_string()
            .contains("centers_xyz[256]"));
    }

    #[test]
    fn selected_cap_spans_match_full_counts_at_partial_rings_and_poles() {
        let (centers, _) = caps_along_equator(6, 0.0);
        let radii = [0.0, 0.2, 1.0, 2.0, std::f64::consts::PI, 0.01];
        let caps = prepare_caps(&centers, &radii).unwrap();
        for resolution in [0, 3, 6] {
            let total = raw_cell_count(resolution);
            let dense = count_caps_chunked(&caps, resolution, total as usize, 1).unwrap();
            for span in [0..total, 1..total - 1, total / 2..total / 2 + 1, 0..0] {
                let mut cells = span.clone().rev().step_by(3).collect::<Vec<_>>();
                cells.extend(cells.first().copied());
                let actual =
                    count_caps_in_cell_span(caps.iter().map(Ok), resolution, &cells, span).unwrap();
                let expected = cells
                    .iter()
                    .map(|&cell| dense[cell as usize])
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected, "resolution={resolution}");
            }
        }
    }

    #[test]
    fn dense_cap_counts_are_always_answered_directly() {
        let (centers, radii) = caps_along_equator(4, 0.2);
        let counts = count_caps_per_cell(&centers, &radii, 4, None, Some(1))
            .unwrap()
            .expect("a dense cap count never declines");
        assert_eq!(counts.len(), raw_cell_count(4) as usize);
        assert!(counts.iter().any(|&value| value > 0));
    }

    #[test]
    fn dense_cap_counts_agree_regardless_of_thread_count() {
        // This batch is large enough to split the cap inputs on
        // a multi-core host.
        let (centers, radii) = caps_along_equator(12_000, 0.12);
        let sequential = count_caps_per_cell(&centers, &radii, 6, None, Some(1))
            .unwrap()
            .expect("a dense cap count never declines");
        for threads in [None, Some(2), Some(8)] {
            let actual = count_caps_per_cell(&centers, &radii, 6, None, threads)
                .unwrap()
                .expect("a dense cap count never declines");
            assert_eq!(actual, sequential, "threads={threads:?}");
        }
    }

    #[test]
    fn direct_cap_count_reports_invalid_caps_before_invalid_cells() {
        let centers = [1.0, 0.0, 0.0];
        let invalid_cells = [raw_cell_count(6)];
        let count =
            |radius| count_caps_per_cell(&centers, &[radius], 6, Some(&invalid_cells), None);
        assert!(count(-1.0)
            .unwrap_err()
            .to_string()
            .contains("radii_rad[0]"));
        assert!(count(1.0)
            .unwrap_err()
            .to_string()
            .contains("valid RING indices"));
    }

    #[test]
    fn cap_input_chunks_report_the_first_invalid_global_index() {
        let (centers, mut radii) = caps_along_equator(4100, 0.12);
        radii[1300] = -0.5;
        radii[2400] = f64::NAN;
        let error = super::count_caps_by_input(&centers, &radii, 4, 3072, 4).unwrap_err();
        assert!(error.to_string().contains("radii_rad[1300]"));
    }

    #[test]
    fn dense_cap_ring_partitions_match_sequential_on_any_host() {
        // Exercise partition boundaries even when the host has only one CPU.
        let (mut centers, mut radii) = caps_along_equator(1000, 0.12);
        centers.extend([0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0]);
        radii.extend([0.4, std::f64::consts::PI / 2.0, std::f64::consts::PI]);
        let caps = prepare_caps(&centers, &radii).unwrap();
        for resolution in [0, 3, 6] {
            let cell_count = raw_cell_count(resolution) as usize;
            let sequential = count_caps_chunked(&caps, resolution, cell_count, 1).unwrap();
            for workers in [2, 3, 8, 32] {
                let partitioned =
                    count_caps_chunked(&caps, resolution, cell_count, workers).unwrap();
                assert_eq!(partitioned, sequential);
            }
        }
    }
}
