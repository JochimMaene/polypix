# What is Sentinel-2's revisit time?

Sentinel-2 images a 290 km swath from a sun-synchronous orbit, and the three
spacecraft between them pass over any given place every few days. This case
study measures how long that wait really is, everywhere, from a pinned
catalogue propagated for 14 days.

A pass counts here whenever the swath crosses a cell, by night as readily as by
day, while the Multi-Spectral Instrument images only in daylight. Illumination, cloud, and the acquisition plan are all outside the
scope of this example, so the maps show where a pass was possible and not where
an image was taken.

```{include} ../assets/generated/earth-observation.md
:parser: myst
```

Cells near the equator wait about 37 hours between overflights, mid latitudes about 27, and the 60° to 70° band about 15, since the orbit tracks crowd together towards the poles. The longest single wait is always worse than the average: 61 hours for a typical cell, and 109 hours at the worst spot on the map.

The maps look grainy because of the grid. At 50 km cells and a 290 km swath,
whether a pass catches a particular cell centre varies from one cell to the
next, and a near miss moves that cell's average by hours.

`revisit()` reports only complete waits between two overflights, so a cell needs
at least two before it reports anything. Fourteen days is enough here: the median
cell is overflown ten times, and every cell the swath reaches at all it reaches
at least twice. Above 83° latitude it reaches nothing, because the orbit is
inclined 98.6° and the swath is only 290 km wide.

## Performance

The [pinned CodSpeed run][codspeed-run] measures the EO-shaped `revisit()`
reference workload at about **94 ms** in simulation mode. That deterministic
[benchmark][reference-benchmark] processes ten sources and 9.2 million hits;
this case study uses three sources and 2.7 million hits. It is a regression
reference for the same operation, not a complete-analysis wall-clock estimate.

The v1.1.0 example calls `cover_sweep()` once per spacecraft in sequence.
The unreleased example submits the same three calls concurrently to Polypix's
shared worker pool.

| Stage | v1.1.0 (sequential calls) | Unreleased (concurrent calls) |
| --- | ---: | ---: |
| SGP4 propagation and swath edges | 6.55 ms | 6.62 ms |
| Three spacecraft swaths (`cover_sweep()`) | 12.55 ms | 10.31 ms |
| `revisit()` and gap conversion | 11.09 ms | 11.14 ms |
| Complete analysis before plotting | 30.23 ms | 28.38 ms |

Holding the example's scheduling fixed, the new library reduced sweep time by
about 7% in both comparisons. With sequential calls, the medians were
12.55 ms on v1.1.0 and 11.66 ms on the unreleased build. With concurrent calls,
they were 11.09 ms and 10.31 ms, respectively.

These are median wall times on an Intel Core i7-1165G7 with eight logical
CPUs. Both builds used the pinned catalogue. The four combinations ran in
rotating order, with eight warm-ups and 120 measured runs per combination.

## Method

| Parameter | Value |
| --- | ---: |
| Spacecraft | Sentinel-2A, 2B, 2C |
| Catalogue | CelesTrak, pinned 2026-08-24 |
| Propagation | Astroz 0.12.0, SGP4 |
| Analysis window | 14 days from 2026-08-24 00:00 UTC |
| Edge cadence | 60 seconds |
| Sweep intervals | 60,480 |
| Swath width | 290 km |
| Grid | HEALPix resolution 7, 196,608 cells |

Resolution 7 puts about 50 km between cell centres, so a 290 km swath is a few
cells wide. Each one-minute interval is a quadrilateral about 400 km along track
by 290 km across, and that cadence sets the precision of every wait reported
here.

First we propagate the snapshot and take each spacecraft's sub-satellite point,
from which the swath edges follow:

```{literalinclude} ../../examples/earth_observation_constellation.py
:language: python
:caption: examples/earth_observation_constellation.py
:start-after: "--8<-- [start:eo-swaths]"
:end-before: "--8<-- [end:eo-swaths]"
```

Each spacecraft's 20,160 intervals then go into one `cover_sweep()` call, which
joins consecutive samples by the shorter great-circle arc:

```{literalinclude} ../../examples/earth_observation_constellation.py
:language: python
:caption: examples/earth_observation_constellation.py
:start-after: "--8<-- [start:eo-cover]"
:end-before: "--8<-- [end:eo-cover]"
```

The three results share a resolution and a segment count, so `revisit()` reads
them as aligned timelines. Consecutive covered intervals from any spacecraft
count as one overflight:

```{literalinclude} ../../examples/earth_observation_constellation.py
:language: python
:caption: examples/earth_observation_constellation.py
:start-after: "--8<-- [start:eo-reduce]"
:end-before: "--8<-- [end:eo-reduce]"
```

That walks the 2.7 million interval-cell hits once, keeping one accumulator per
cell and never building the individual overflights. It counts in bins, not
seconds, so we convert to hours ourselves.


## Repeated design evaluations

For an optimizer scoring simultaneous swaths, pass both time-major edge arrays
directly to `revisit_sweep()`. It accumulates visits in bounded blocks and
returns the same six per-cell statistics as the case study. This avoids
retaining a cell ID for every footprint hit over the entire campaign.

```python
import numpy as np
import polypix as px
from examples.earth_observation_constellation import ground_swath

times_min = np.arange(14 * 24 * 60 + 1, dtype=float)
left, right = ground_swath(times_min)
stats = px.revisit_sweep(left, right, resolution=9)
covered_fraction = len(stats) / px.cell_count(9)
revisited = stats.visit_counts > 1
if revisited.any():
    worst_complete_gap_hours = stats.gap_steps_max[revisited].max() / 60
```

The division by 60 uses the one-minute intervals above. Include covered
fraction in a design score because a cell with zero or one visit contributes
no complete gap. Use `threads=1` when an outer optimizer runs candidates
concurrently. For an optimizer that **only selects among fixed spacecraft**,
another option is to compute each spacecraft's `Coverage` once, then pass
the selected objects to `revisit()` for each design. This reuses all footprint
geometry at the cost of keeping the individual hit arrays.

From the checkout, run
`pixi run -e docs python -m benchmarks.constellation_optimization` to compare
both calculation paths at resolutions 7, 8, and 9. The benchmark verifies all
six result arrays, reports warm median times with reused edges and with fresh
propagation, and measures peak process memory separately for each path.

## Run the example

```bash
pixi run --environment docs docs-earth-observation
python examples/earth_observation_constellation.py \
    --mean-gap-output PATH --worst-gap-output PATH
```

[Full source](https://github.com/JochimMaene/polypix/blob/main/examples/earth_observation_constellation.py)

[reference-benchmark]: https://github.com/JochimMaene/polypix/blob/573cac31880f1be79c2963e390058a5cbb369864/benchmarks/test_polypix_benchmarks.py#L1068
[codspeed-run]: https://github.com/JochimMaene/polypix/runs/135533390069
