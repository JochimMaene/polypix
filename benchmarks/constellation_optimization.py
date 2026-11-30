"""Compare repeated Sentinel-2 design evaluations with identical orbit inputs.

Run from the checkout with the Linux docs environment:
    python -m benchmarks.constellation_optimization
"""

from __future__ import annotations

import argparse
import resource
import subprocess
import sys
from dataclasses import fields
from statistics import median
from time import perf_counter

import numpy as np

import polypix as px
from examples import earth_observation_constellation as eo


def measure(level: int, method: str, repeats: int) -> None:
    times = np.arange(0, eo.DURATION_DAYS * 86400 + eo.CADENCE_S, eo.CADENCE_S) / 60

    def materialized(left, right) -> px.RevisitStats:
        return px.revisit(eo.cover_constellation(left, right, resolution=level))

    def fused(left, right) -> px.RevisitStats:
        return px.revisit_sweep(left, right, resolution=level)

    edges = eo.ground_swath(times)
    if method == "verify":
        reference, result = materialized(*edges), fused(*edges)
        for field in fields(reference):
            np.testing.assert_array_equal(
                getattr(result, field.name),
                getattr(reference, field.name),
                err_msg=field.name,
            )
        return

    evaluate = fused if method == "fused" else materialized
    evaluate(*edges)
    cached = []
    for _ in range(repeats):
        start = perf_counter()
        evaluate(*edges)
        cached.append(perf_counter() - start)
    del edges
    fresh = []
    for _ in range(repeats):
        start = perf_counter()
        evaluate(*eo.ground_swath(times))
        fresh.append(perf_counter() - start)
    # Astroz's pinned docs environment runs on Linux, where ru_maxrss is KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(
        f"{level:>5}  {method:>12}  {median(cached) * 1000:>9.1f}  {median(fresh) * 1000:>8.1f}  {rss:>10.1f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", default=[7, 8, 9])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--method", choices=["materialized", "fused", "verify"], help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.method:
        for level in args.levels:
            measure(level, args.method, args.repeats)
        return
    print("level        method  cached_ms  fresh_ms    peak_MiB", flush=True)
    for level in args.levels:
        # A fresh process gives each method an independent peak RSS. Checking
        # equivalence in a third process keeps the reference out of both peaks.
        for method in ("verify", "materialized", "fused"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.constellation_optimization",
                    "--levels",
                    str(level),
                    "--repeats",
                    str(args.repeats),
                    "--method",
                    method,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
