"""Occupancy of aligned coverage timelines: fused per-cell statistics."""

from __future__ import annotations

import copy
import pickle
import re

import numpy as np
import pytest

import polypix as px


def _expected_stats(qualifying: np.ndarray) -> dict[str, list[int]]:
    """Statistics for a ``(segments, cells)`` boolean coverage matrix.

    Derived from the coverage itself rather than from anything Polypix
    returns, so the kernel's own run bookkeeping is never the reference.
    """
    expected: dict[str, list[int]] = {
        "cells": [],
        "visit_counts": [],
        "gap_steps_total": [],
        "gap_steps_max": [],
        "first_bin": [],
        "stop_bin": [],
    }
    for cell in range(qualifying.shape[1]):
        padded = np.concatenate(([False], qualifying[:, cell], [False]))
        changes = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        if starts.size == 0:
            continue
        gaps = starts[1:] - stops[:-1]
        expected["cells"].append(cell)
        expected["visit_counts"].append(int(starts.size))
        expected["gap_steps_total"].append(int(gaps.sum()))
        expected["gap_steps_max"].append(int(gaps.max()) if gaps.size else 0)
        expected["first_bin"].append(int(starts[0]))
        expected["stop_bin"].append(int(stops[-1]))
    return expected


def test_revisit_summarizes_complete_ordinal_windows() -> None:
    first = px.Coverage.from_arrays(
        cells=[1, 1, 2, 2, 1],
        offsets=[0, 1, 3, 4, 4, 5],
        resolution=1,
    )
    second = px.Coverage.from_arrays(
        cells=[1, 1, 2, 2, 1],
        offsets=[0, 0, 1, 3, 4, 5],
        resolution=1,
    )

    union = px.revisit([first, second])
    for values in (
        union.cells,
        union.visit_counts,
        union.gap_steps_total,
        union.gap_steps_max,
        union.first_bin,
        union.stop_bin,
    ):
        assert values.dtype == np.int64
        assert not values.flags.writeable
    # Cell 1 is occupied over [0, 3) and [4, 5), so one internal gap of one
    # segment; cell 2 over [1, 4) alone.
    np.testing.assert_array_equal(union.cells, [1, 2])
    np.testing.assert_array_equal(union.visit_counts, [2, 1])
    np.testing.assert_array_equal(union.gap_steps_total, [1, 0])
    np.testing.assert_array_equal(union.gap_steps_max, [1, 0])
    np.testing.assert_array_equal(union.first_bin, [0, 1])
    np.testing.assert_array_equal(union.stop_bin, [5, 4])

    coincident = px.revisit([first, second], minimum_sources=2)
    np.testing.assert_array_equal(coincident.cells, [1, 2])
    np.testing.assert_array_equal(coincident.visit_counts, [2, 1])
    np.testing.assert_array_equal(coincident.gap_steps_total, [2, 0])
    np.testing.assert_array_equal(coincident.gap_steps_max, [2, 0])
    np.testing.assert_array_equal(coincident.first_bin, [1, 2])
    np.testing.assert_array_equal(coincident.stop_bin, [5, 3])

    impossible = px.revisit([first, second], minimum_sources=3)
    np.testing.assert_array_equal(impossible.cells, [])
    np.testing.assert_array_equal(impossible.visit_counts, [])
    np.testing.assert_array_equal(impossible.first_bin, [])

    enormous = px.revisit([first, second], minimum_sources=10**100)
    np.testing.assert_array_equal(enormous.cells, [])

    # Sequence positions are source entries; callers own source uniqueness.
    repeated = px.revisit([first, first], minimum_sources=2)
    np.testing.assert_array_equal(repeated.cells, [1, 2])


def test_revisit_validates_alignment_and_threshold() -> None:
    one = px.Coverage.from_arrays([1], [0, 1], resolution=1)
    two_segments = px.Coverage.from_arrays([1], [0, 1, 1], resolution=1)
    other_resolution = px.Coverage.from_arrays([1], [0, 1], resolution=2)

    with pytest.raises(ValueError, match="at least one"):
        px.revisit([])
    with pytest.raises(ValueError, match="same number of segments"):
        px.revisit([one, two_segments])
    with pytest.raises(ValueError, match="same resolution"):
        px.revisit([one, other_resolution])
    with pytest.raises(ValueError, match="positive integer"):
        px.revisit(one, minimum_sources=0)
    with pytest.raises(TypeError, match="positive integer"):
        px.revisit(one, minimum_sources=True)
    with pytest.raises(TypeError, match="timelines must be"):
        px.revisit(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="timelines must contain"):
        px.revisit([one, object()])  # type: ignore[list-item]


def test_revisit_matches_random_boolean_oracle() -> None:
    random = np.random.default_rng(20260819)
    for _ in range(60):
        source_count = int(random.integers(1, 5))
        segment_count = int(random.integers(0, 11))
        covered = random.random((source_count, segment_count, 12)) < 0.22
        sources: list[px.Coverage] = []
        for source_covered in covered:
            segments = [
                np.flatnonzero(segment).astype(np.int64) for segment in source_covered
            ]
            sizes = np.asarray([segment.size for segment in segments], dtype=np.int64)
            offsets = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(sizes, dtype=np.int64))
            )
            cells = (
                np.concatenate(segments) if segments else np.empty(0, dtype=np.int64)
            )
            sources.append(px.Coverage.from_arrays(cells, offsets, resolution=0))

        threshold = int(random.integers(1, source_count + 2))
        actual = px.revisit(sources, minimum_sources=threshold)
        expected = _expected_stats(covered.sum(axis=0) >= threshold)

        for name, values in expected.items():
            np.testing.assert_array_equal(getattr(actual, name), values, err_msg=name)


@pytest.mark.parametrize("resolution", [0, 2, 29], ids=["r0", "r2", "r29_sparse"])
def test_revisit_matches_the_oracle_on_both_memory_profiles(
    resolution: int,
) -> None:
    """Resolution 29 cannot hold a dense state array, so it takes the hash path."""
    rng = np.random.default_rng(20260819)
    cell_count = min(px.cell_count(resolution), 24)
    for _ in range(40):
        segments = int(rng.integers(1, 12))
        source_count = int(rng.integers(1, 4))
        covered = rng.random((source_count, segments, cell_count)) < 0.4
        sources = []
        for source_covered in covered:
            cells: list[int] = []
            offsets = [0]
            for segment in source_covered:
                cells.extend(int(cell) for cell in np.flatnonzero(segment))
                offsets.append(len(cells))
            sources.append(
                px.Coverage.from_arrays(
                    np.asarray(cells, dtype=np.int64),
                    np.asarray(offsets, dtype=np.int64),
                    resolution=resolution,
                )
            )
        threshold = int(rng.integers(1, source_count + 2))
        stats = px.revisit(sources, minimum_sources=threshold)
        expected = _expected_stats(covered.sum(axis=0) >= threshold)

        for name, values in expected.items():
            np.testing.assert_array_equal(getattr(stats, name), values, err_msg=name)


def test_revisit_accepts_unsorted_hits_and_all_empty_segments() -> None:
    shuffled = px.Coverage.from_arrays(
        cells=[7, 2, 7, 2],
        offsets=[0, 2, 4],
        resolution=1,
    )
    stats = px.revisit(shuffled)
    np.testing.assert_array_equal(stats.cells, [2, 7])
    np.testing.assert_array_equal(stats.visit_counts, [1, 1])
    np.testing.assert_array_equal(stats.first_bin, [0, 0])
    np.testing.assert_array_equal(stats.stop_bin, [2, 2])

    all_empty = px.Coverage.from_arrays([], [0, 0, 0, 0], resolution=29)
    empty = px.revisit(all_empty)
    assert len(empty) == 0
    np.testing.assert_array_equal(empty.cells, [])


def test_revisit_preserves_resolution_29_cell_ids() -> None:
    final_cell = px.cell_count(29) - 1
    coverage = px.Coverage.from_arrays(
        [final_cell, 0, final_cell],
        [0, 1, 2, 3],
        resolution=29,
    )

    stats = px.revisit(coverage)

    # Cell 0 is occupied in segment 1 alone; the final cell in segments 0 and
    # 2, so two runs with one internal gap of one segment.
    np.testing.assert_array_equal(stats.cells, [0, final_cell])
    np.testing.assert_array_equal(stats.visit_counts, [1, 2])
    np.testing.assert_array_equal(stats.first_bin, [1, 0])
    np.testing.assert_array_equal(stats.stop_bin, [2, 3])
    np.testing.assert_array_equal(stats.gap_steps_total, [0, 1])
    np.testing.assert_array_equal(stats.gap_steps_max, [0, 1])


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ([0, 9], "offsets[-1] must equal"),
        ([4, 0], "must start at zero"),
        ([0, 4, 2], "must be nondecreasing"),
        ([2, 4], "must start at zero"),
        ([0, 2], "offsets[-1] must equal"),
    ],
)
def test_native_revisit_rejects_malformed_offsets(
    offsets: list[int], expected: str
) -> None:
    """The native entry point indexes offsets directly, so it must check them.

    ``Coverage`` copies and validates what it is given, so the public API
    cannot reach this. The private function can be called with any arrays,
    and before validation these inputs either panicked on the slice index or,
    for a nonzero initial offset, silently dropped the leading hits.
    """
    from polypix._core import _revisit_stats

    cells = np.array([1, 2, 3, 4], dtype=np.uint64)
    malformed = np.asarray(offsets, dtype=np.uint64)
    with pytest.raises(ValueError, match=r"^sources\[0\]: "):
        _revisit_stats([cells], [malformed], 4, 1)
    with pytest.raises(ValueError, match=re.escape(expected)):
        _revisit_stats([cells], [malformed], 4, 1)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_revisit_stats_stay_read_only_after_pickle_and_copy(protocol: int) -> None:
    coverage = px.Coverage.from_arrays(cells=[1, 2, 1], offsets=[0, 2, 3], resolution=1)
    stats = px.revisit(coverage)
    for restored in (
        pickle.loads(pickle.dumps(stats, protocol=protocol)),
        copy.deepcopy(stats),
        copy.copy(stats),
    ):
        for name in _expected_stats(np.zeros((0, 0), bool)):
            array = getattr(restored, name)
            np.testing.assert_array_equal(array, getattr(stats, name))
            assert array.dtype == np.int64
            assert not array.flags.writeable


def test_revisit_sweep_carries_source_handoffs_and_gaps_across_blocks() -> None:
    from dataclasses import fields

    # Two phase-shifted swaths. They keep handing visits off to each other
    # as they pass the same cells. At resolution 4 two dense grids fit inside
    # the monoid budget, exercising the independent-grid merge path.
    angle = np.arange(8300) * 0.08
    lon = np.column_stack((angle, angle + 0.08))
    equator = np.stack((np.cos(lon), np.sin(lon), np.zeros_like(lon)), axis=-1)
    left, right = equator.copy(), equator.copy()
    left[..., 2], right[..., 2] = 0.1, -0.1
    left, right = left[:, ::-1], right[:, ::-1]  # non-contiguous source selection
    reference = px.revisit(
        [px.cover_sweep(left[:, s], right[:, s], resolution=4) for s in range(2)]
    )
    assert reference.visit_counts.max() > 2
    for workers in (1, 2):
        result = px.revisit_sweep(left, right, resolution=4, threads=workers)
        for field in fields(reference):
            np.testing.assert_array_equal(
                getattr(result, field.name), getattr(reference, field.name)
            )


def test_revisit_sweep_bounded_blocks_preserve_visits_and_gaps_across_boundary() -> (
    None
):
    from dataclasses import fields

    # At resolution 8 (786,432 cells), one dense u16 state grid is ~7.5 MiB,
    # so two workers exceed the 8 MiB monoid budget and must take the
    # bounded-block replay path (8,192 segments per block for two sources).
    # Source 1 trails source 0 by one step so visits are handed off right
    # across the 8191 -> 8192 block boundary.
    step = 0.008
    angle = np.arange(8300) * step
    lon = np.column_stack((angle, angle - step))
    equator = np.stack((np.cos(lon), np.sin(lon), np.zeros_like(lon)), axis=-1)
    left, right = equator.copy(), equator.copy()
    left[..., 2], right[..., 2] = 0.006, -0.006

    coverages = [
        px.cover_sweep(left[:, s], right[:, s], resolution=8) for s in range(2)
    ]
    s0_8191 = set(coverages[0][8191].tolist())
    s0_8192 = set(coverages[0][8192].tolist())
    s1_8191 = set(coverages[1][8191].tolist())
    s1_8192 = set(coverages[1][8192].tolist())
    handoff_cells = (s0_8191 - s1_8191) & (s1_8192 - s0_8192)
    assert handoff_cells, (
        "expected at least one visit handed off across segment 8191->8192"
    )

    reference = px.revisit(coverages)
    assert reference.visit_counts.max() > 2
    for workers in (1, 2):
        result = px.revisit_sweep(left, right, resolution=8, threads=workers)
        for field in fields(reference):
            np.testing.assert_array_equal(
                getattr(result, field.name), getattr(reference, field.name)
            )


def test_single_source_revisit_sweep_uses_sparse_state_on_a_fine_grid() -> None:
    from dataclasses import fields

    lon = np.array([0, 1e-4, 2e-4])
    left = np.stack((np.cos(lon), np.sin(lon), np.full_like(lon, 1e-4)), axis=1)
    right = left.copy()
    right[:, 2] *= -1
    expected = px.revisit(px.cover_sweep(left, right, resolution=15))
    actual = px.revisit_sweep(left, right, resolution=15)
    assert len(expected) > 0
    for field in fields(expected):
        np.testing.assert_array_equal(
            getattr(actual, field.name), getattr(expected, field.name)
        )


def test_revisit_sweep_validates_shapes_and_unused_samples() -> None:
    edges = np.empty((0, 2, 3))
    assert len(px.revisit_sweep(edges, edges, resolution=2)) == 0
    with pytest.raises(ValueError, match="one source"):
        px.revisit_sweep(
            edges.transpose(1, 0, 2), edges.transpose(1, 0, 2), resolution=2
        )
    with pytest.raises(ValueError, match="shape"):
        px.revisit_sweep(edges, edges[:, :1], resolution=2)
    with pytest.raises(ValueError, match="finite"):
        px.revisit_sweep([[np.nan, 1, 0]], [[0, 1, 0]], resolution=2)

    multi_left = (
        np.broadcast_to([[1.0, 0.0, 0.1], [1.0, 0.1, 0.1]], (3, 2, 3))
        .transpose(1, 0, 2)
        .copy()
    )
    multi_right = (
        np.broadcast_to([[1.0, 0.0, -0.1], [1.0, 0.1, -0.1]], (3, 2, 3))
        .transpose(1, 0, 2)
        .copy()
    )
    multi_left[1, 2, 0] = np.nan
    with pytest.raises(ValueError, match=r"left_edge_xyz\[1, 2\].*finite"):
        px.revisit_sweep(multi_left, multi_right, resolution=2)

    single_sample_left = multi_left[:1].copy()
    single_sample_right = multi_right[:1].copy()
    single_sample_left[0, 2, 0] = np.nan
    with pytest.raises(ValueError, match=r"left_edge_xyz\[0, 2\].*finite"):
        px.revisit_sweep(single_sample_left, single_sample_right, resolution=2)
