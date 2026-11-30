# How many Starlink satellites can you see?

Stand outside for an hour and count the Starlink satellites that climb above 25°
elevation. Now do it everywhere at once: all 10,771 catalogued objects,
propagated at one-minute cadence and counted cell by cell.

How many you see depends strongly on your latitude. Because the shells are
inclined, the count peaks in two bands between 40° and 50° north and south, where
70 to 90 objects are in view at once. It falls to around 37 over the equator, and
to about 20 near the poles.

One caveat before you read the map. An object counts when it is geometrically
above the elevation mask, whether or not it is operational or has any capacity to
spare. Satellite status, beams,
gateways, terrain, and the atmosphere are all outside the scope of the example.

## Result

```{include} ../assets/generated/communications-availability.md
:parser: myst
```

## Performance

The [pinned CodSpeed run][codspeed-run] measures one single-threaded timestamp
of this workload—10,771 caps at resolution 6 with dense `Count()` reduction—at
about **19 ms** in simulation mode. The case study counts the same geometry across
61 timestamps in batches. This is a stable regression reference, not wall-clock time
promised for a particular machine; propagation and plotting are outside the
[benchmark definition][reference-benchmark].

## Method

| Parameter | Value |
| --- | ---: |
| Catalog | 10,771 objects, pinned 2026-07-29 |
| Propagation | Astroz 0.12.0, SGP4 |
| Analysis window | 1 hour from 2026-07-29 00:00 UTC |
| Cadence | 60 seconds, 61 samples |
| Minimum elevation | 25° |
| Grid | HEALPix resolution 6, 49,152 cells |

Resolution 6 puts roughly 100 km between cell centres, which is fine enough
here. A satellite 550 km up with a 25° mask serves a circle about 1,900 km
across, so one cap lands on a couple of hundred cells; across this run the
average was 209. Remember that a cell is counted when its own centre falls
inside a cap, which makes the map a grid of sample points and not an area
intersection. [Center-sampled coverage](../concepts.md#center-sampled-coverage)
has the details, and [Picking one](../resolutions.md#picking-one) covers the
choice of resolution.

The TLE snapshot is committed to the repository. Pinning both the catalogue and
the analysis time keeps the example reproducible, and keeps the documentation
build off the network.

Astroz parses the snapshot and propagates every object to every timestamp,
giving Earth-fixed positions in kilometres. Each of those positions then has to
become a region. A satellite is visible from
everywhere inside a circle on the ground, and how wide that circle is depends on
how high the satellite is, so the radius comes out of the orbit radius and the
elevation mask:

```{literalinclude} ../../examples/constellation.py
:language: python
:caption: examples/constellation.py
:start-after: "--8<-- [start:service-caps]"
:end-before: "--8<-- [end:service-caps]"
```

That is the whole conversion from a propagated state to something Polypix
accepts: an array of centre directions and an array of radii in radians. Each
batch goes into one coverage call.

```{literalinclude} ../../examples/communication_constellation.py
:language: python
:caption: examples/communication_constellation.py
:start-after: "--8<-- [start:communications-coverage]"
:end-before: "--8<-- [end:communications-coverage]"
```

`reduce=px.Count()` is what makes this cheap. Asking for counts instead of
membership lets the cap kernel consume analytic RING spans, so it never builds
the cap-cell pairs at all. Over the hour that is 657,031 caps and 137 million
cap-cell hits, none of which is ever stored: the running total is one array of
49,152 integers.

The hourly mean only needs the sum of the 61 visibility maps. Counting all
satellite positions in a batch gives exactly the sum of its per-minute counts.
The workers return one subtotal per batch, and the example divides their sum by 61.

```{literalinclude} ../../examples/communication_constellation.py
:language: python
:caption: examples/communication_constellation.py
:start-after: "--8<-- [start:communications-timestamps]"
:end-before: "--8<-- [end:communications-timestamps]"
:dedent: 4
```

## Analyze only Germany

Now take the same Starlink example, but analyze only Germany.

```{literalinclude} ../../examples/communication_constellation.py
:language: python
:caption: examples/communication_constellation.py
:start-after: "--8<-- [start:germany-aoi]"
:end-before: "--8<-- [end:germany-aoi]"
```

Then pass those cells through the same analysis:

```python
aoi_cells = germany_cells()
germany = analyze(resolution=GERMANY_RESOLUTION, candidate_cells=aoi_cells)
```

`germany.mean_visible` now has one value per cell in `aoi_cells`, in the same
order.

```{figure} ../assets/generated/communications-germany.png
:alt: Mean Starlink visibility in cells whose centers lie inside a concave outline of Germany
:figclass: example-figure

Mean simultaneous catalogued Starlink objects visible above 25° within the
Germany area of interest. The red line shows the concave polygon supplied to
`cover_polygon()`.
```

This uses resolution 9, with roughly 13 km between neighboring cell centers.
The boundary is a bundled Natural Earth extract, so the example remains
reproducible and does not download map data while building the docs.

The selected-cell path is covered by the same public CodSpeed suite. Its exact
cost depends on how many cells are requested, so this example makes no separate
wall-clock claim for Germany.

For a network of ground stations, put their Earth-fixed Cartesian directions
in an array `station_xyz` of shape `(stations, 3)`. Each station receives its
hourly mean in input order, including stations that share a cell.

```python
site_cells = px.cell_at(station_xyz, resolution=12)
mean_visible = analyze(resolution=12, candidate_cells=site_cells).mean_visible
```

## Repeated design evaluations

Parse each catalogue once. For designs that share the same orbits and time
samples, propagate once and reuse the Earth-fixed positions across elevation
masks, ground sites, or satellite selections.

```python
import math
import astroz
from examples.communication_constellation import TLE_PATH, analyze, propagate_positions

catalogue = astroz.Constellation(str(TLE_PATH))
positions = propagate_positions(catalogue)
for elevation_deg in (20, 25, 30):
    result = analyze(
        positions_km=positions,
        minimum_elevation_rad=math.radians(elevation_deg),
        minimum_visible=4,
    )
    print(elevation_deg, result.available_fraction.mean(), result.longest_outage_samples.max())
```

The first statistic is the mean fraction of sampled timestamps with at least
four visible satellites, averaged over equal-area cells. The second is the
longest consecutive run of below-threshold samples at any cell, including
runs at either end of the window. A one-minute cadence gives a sampled outage
measure. Exact rise and set times require a different calculation.

Changing the orbit elements, start time, or sample times requires new positions.
`propagate_positions` accepts a parsed catalogue, an array of offsets in minutes,
and a `start_time`. Use `positions[:, indices, :]` to evaluate a subset of satellites
already propagated on that same timeline. Pass `workers=1` when parallelizing
coverage evaluations across designs.

## Run the example

```bash
pixi run --environment docs docs-communications
python examples/communication_constellation.py --output PATH
```

[Full example source](https://github.com/JochimMaene/polypix/blob/main/examples/communication_constellation.py)

[reference-benchmark]: https://github.com/JochimMaene/polypix/blob/5cb9a7c726cfd7c02bbd4bf4e19629c4b81ab0e1/benchmarks/test_polypix_benchmarks.py#L845
[codspeed-run]: https://github.com/JochimMaene/polypix/runs/136804329126

## Adapting it

The scenario is four constants and a catalogue, so the interesting variations
are cheap:

- Change `MINIMUM_ELEVATION_RAD` for a different mask. The cap radius follows
  from it, and no other part of the example needs to know.
- Swap the TLE file for your own catalogue, or propagate with whatever you
  already use. Polypix only ever sees centres and radii.
- Restrict the answer to a service area by passing `candidate_cells=` to
  `cover_cap()`, which is what you want when the grid is large and the region
  of interest is not.
- Raise `HEALPIX_RESOLUTION` for finer cells, remembering that each step up
  quadruples the count.
