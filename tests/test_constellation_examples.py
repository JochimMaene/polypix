import math
import sys
from pathlib import Path

import numpy as np

import polypix as px

# Wheel tests run from outside the checkout. These tests intentionally exercise
# the repository's example modules, which are not part of the installed wheel.
_REPOSITORY_ROOT = str(Path(__file__).resolve().parents[1])
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)

from examples.constellation import (  # noqa: E402
    EARTH_RADIUS_KM,
    constellation_centers,
    service_caps,
    swath_edges,
)
from examples.earth_observation_constellation import (  # noqa: E402
    CADENCE_S,
    SWATH_HALF_WIDTH_RAD,
    overflight_gaps,
)


def test_swath_edges_are_normalized_at_the_configured_half_width() -> None:
    times_s = np.arange(0.0, 181.0, 60.0)
    centers = constellation_centers(
        times_s,
        satellite_count=10,
        plane_count=5,
        altitude_km=550.0,
        inclination_rad=math.radians(53.0),
    )

    left, right = swath_edges(centers, half_width_rad=SWATH_HALF_WIDTH_RAD)

    assert left.shape == centers.shape
    assert right.shape == centers.shape
    np.testing.assert_allclose(np.linalg.norm(left, axis=-1), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(right, axis=-1), 1.0, atol=1e-14)
    np.testing.assert_allclose(
        np.sum(left * centers, axis=-1),
        math.cos(SWATH_HALF_WIDTH_RAD),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.sum(right * centers, axis=-1),
        math.cos(SWATH_HALF_WIDTH_RAD),
        atol=1e-14,
    )


def test_service_caps_center_on_positions_with_altitude_dependent_radii() -> None:
    minimum_elevation_rad = math.radians(25.0)
    positions_km = np.asarray(
        [
            [EARTH_RADIUS_KM + 350.0, 0.0, 0.0],
            [0.0, 0.0, EARTH_RADIUS_KM + 1200.0],
        ]
    )
    orbit_radii_km = np.linalg.norm(positions_km, axis=1)

    centers, radii = service_caps(
        positions_km,
        body_radius_km=EARTH_RADIUS_KM,
        minimum_elevation_rad=minimum_elevation_rad,
    )

    np.testing.assert_array_equal(centers, positions_km)
    np.testing.assert_allclose(
        radii,
        np.arccos(EARTH_RADIUS_KM / orbit_radii_km * math.cos(minimum_elevation_rad))
        - minimum_elevation_rad,
    )
    assert np.all((radii >= 0.0) & (radii <= math.pi))


def test_constellation_rejects_uneven_plane_distribution() -> None:
    with np.testing.assert_raises_regex(ValueError, "divisible"):
        constellation_centers(
            np.asarray([0.0]),
            satellite_count=10,
            plane_count=3,
            altitude_km=550.0,
            inclination_rad=math.radians(53.0),
        )


def test_overflight_gaps_reports_visits_and_mean_gaps_in_hours() -> None:
    first = px.Coverage.from_arrays(
        cells=np.asarray([1, 2, 1, 1, 2], dtype=np.uint64),
        offsets=np.asarray([0, 2, 3, 3, 5], dtype=np.uint64),
        resolution=1,
    )
    second = px.Coverage.from_arrays(
        cells=np.asarray([1, 2, 2], dtype=np.uint64),
        offsets=np.asarray([0, 1, 1, 2, 3], dtype=np.uint64),
        resolution=1,
    )

    cells, visits, mean_gap_h, worst_gap_h = overflight_gaps([first, second])

    one_bin_h = CADENCE_S / 3_600
    assert cells.tolist() == [1, 2]
    assert visits.tolist() == [2, 2]
    np.testing.assert_allclose(mean_gap_h, [one_bin_h, one_bin_h])
    np.testing.assert_allclose(worst_gap_h, [one_bin_h, one_bin_h])


def test_overflight_gaps_excludes_horizon_edge_gaps() -> None:
    coverage = px.Coverage.from_arrays(
        cells=[4, 4],
        offsets=[0, 0, 1, 1, 2, 2],
        resolution=1,
    )

    cells, visits, mean_gap_h, worst_gap_h = overflight_gaps([coverage])

    # The unobserved first and last bins are deliberately not part of this
    # complete internal-gap statistic.
    assert cells.tolist() == [4]
    assert visits.tolist() == [2]
    np.testing.assert_allclose(mean_gap_h, [CADENCE_S / 3_600])
    np.testing.assert_allclose(worst_gap_h, [CADENCE_S / 3_600])


def test_overflight_gaps_reports_no_gap_for_a_single_visit() -> None:
    coverage = px.Coverage.from_arrays(
        cells=[7, 7],
        offsets=[0, 1, 2, 2],
        resolution=1,
    )

    cells, visits, mean_gap_h, worst_gap_h = overflight_gaps([coverage])

    assert cells.tolist() == [7]
    assert visits.tolist() == [1]
    assert mean_gap_h.size == 0
    assert worst_gap_h.size == 0


def test_archived_coverage_reloads_into_an_equivalent_coverage(
    tmp_path: Path,
) -> None:
    """Storing and reloading a coverage must lose nothing an operation can see.

    This is what ``Coverage.from_arrays()`` is for, and the only public way back
    from stored arrays. If the round trip were lossy every downstream analysis
    would be too, so the reloaded coverage is compared field by field and then
    put through ``revisit()`` alongside the original.
    """
    from examples.coverage_archive import (
        HEALPIX_RESOLUTION,
        cover_campaign,
        load,
        region_cells,
        store,
    )

    coverages = cover_campaign()
    path = tmp_path / "campaign.npz"
    store(coverages, path)
    reloaded = load(path)

    assert len(reloaded) == len(coverages)
    for original, restored in zip(coverages, reloaded, strict=True):
        assert restored.resolution == original.resolution
        np.testing.assert_array_equal(restored.cells, original.cells)
        np.testing.assert_array_equal(restored.offsets, original.offsets)

    stats = px.revisit(reloaded)
    expected = px.revisit(coverages)
    np.testing.assert_array_equal(stats.cells, expected.cells)
    np.testing.assert_array_equal(stats.visit_counts, expected.visit_counts)
    np.testing.assert_array_equal(stats.gap_steps_total, expected.gap_steps_total)

    # The regional query is the reason the selection form of reduce() exists:
    # it must agree with the dense answer indexed down to the same cells.
    region = region_cells(HEALPIX_RESOLUTION)
    assert region.size > 0
    for original, restored in zip(coverages, reloaded, strict=True):
        selected = restored.reduce(px.Count(), candidate_cells=region)
        dense = np.bincount(
            np.asarray(original.cells), minlength=px.cell_count(HEALPIX_RESOLUTION)
        )
        np.testing.assert_array_equal(selected, dense[region])


def test_availability_uses_ordered_samples_and_includes_horizon_edges() -> None:
    from examples.communication_constellation import analyze

    cells = np.array([4, 6, 4])
    station, other = px.cell_centers([4, 6], resolution=0)
    # Cell 4 sees at least two satellites only at samples 2 and 4. Cell 6
    # never meets the threshold. Repeat cell 4 to check selection order.
    near = [other, other, station, other, station, other, other, other]
    positions = np.stack((near, np.broadcast_to(station, (len(near), 3))), axis=1)
    positions *= EARTH_RADIUS_KM + 550
    result = analyze(
        positions_km=positions,
        resolution=0,
        candidate_cells=cells,
        minimum_visible=2,
        workers=1,
    )
    np.testing.assert_array_equal(result.available_fraction, [2 / 8, 0, 2 / 8])
    np.testing.assert_array_equal(result.longest_outage_samples, [3, 8, 3])
    mean_only = analyze(
        positions_km=positions, resolution=0, candidate_cells=cells, workers=2
    )
    np.testing.assert_array_equal(result.mean_visible, mean_only.mean_visible)
    assert (
        mean_only.available_fraction is None
        and mean_only.longest_outage_samples is None
    )
    assert result.tle_parsing_elapsed_s == result.propagation_elapsed_s == 0


def test_communications_analysis_promotes_integer_positions_without_overflow() -> None:
    from examples.communication_constellation import analyze

    positions_i16 = np.array([[[7000, 0, 0]]], dtype=np.int16)
    positions_f64 = positions_i16.astype(np.float64)

    from_int = analyze(positions_km=positions_i16, resolution=3, workers=1)
    from_float = analyze(positions_km=positions_f64, resolution=3, workers=1)

    np.testing.assert_array_equal(from_int.mean_visible, from_float.mean_visible)
    assert int(from_int.mean_visible.sum()) == 4

    centers_i16, radii_i16 = service_caps(
        positions_i16.reshape(-1, 3),
        body_radius_km=EARTH_RADIUS_KM,
        minimum_elevation_rad=math.radians(25.0),
    )
    centers_f64, radii_f64 = service_caps(
        positions_f64.reshape(-1, 3),
        body_radius_km=EARTH_RADIUS_KM,
        minimum_elevation_rad=math.radians(25.0),
    )
    assert centers_i16.dtype == np.float64
    np.testing.assert_array_equal(centers_i16, centers_f64)
    np.testing.assert_array_equal(radii_i16, radii_f64)

    with np.testing.assert_raises(TypeError):
        analyze(
            positions_km=np.array([[[7000 + 1j, 0, 0]]]),
            resolution=3,
            workers=1,
        )


def test_service_caps_and_analysis_reject_below_surface_positions() -> None:
    from examples.communication_constellation import analyze

    cell = np.array([4], dtype=np.int64)
    below_surface = px.cell_centers(cell, resolution=0) * 6000.0

    with np.testing.assert_raises_regex(ValueError, "body_radius_km"):
        service_caps(
            below_surface,
            body_radius_km=EARTH_RADIUS_KM,
            minimum_elevation_rad=0.0,
        )

    with np.testing.assert_raises_regex(ValueError, "body_radius_km"):
        analyze(
            positions_km=below_surface[np.newaxis, :, :],
            resolution=0,
            candidate_cells=cell,
            minimum_elevation_rad=0.0,
            minimum_visible=1,
            workers=1,
        )
