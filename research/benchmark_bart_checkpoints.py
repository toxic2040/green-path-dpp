#!/usr/bin/env python3
"""Exact BART checkpoint-design replay on one frozen GTFS trip."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from fractions import Fraction
from pathlib import Path

from green_path_dpp import (
    bridge_k_inclusion_probabilities,
    fraction_text,
    prepare_bridge_k_dpp,
    sample_prepared_bridge_k_dpp,
)


def _seconds(text: str) -> int:
    hours, minutes, seconds = (int(part) for part in text.split(":"))
    return 3600 * hours + 60 * minutes + seconds


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fraction_payload(value: Fraction) -> dict[str, str]:
    return {"exact": fraction_text(value), "decimal": f"{float(value):.9f}"}


def _trip_rows(path: Path, trip_id: str) -> tuple[dict[str, str], ...]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = tuple(row for row in csv.DictReader(stream) if row["trip_id"] == trip_id)
    if not rows:
        raise ValueError(f"trip_id {trip_id!r} was not found")
    ordered = tuple(sorted(rows, key=lambda row: int(row["stop_sequence"])))
    arrivals = tuple(_seconds(row["arrival_time"]) for row in ordered)
    if any(left >= right for left, right in zip(arrivals, arrivals[1:])):
        raise ValueError("trip arrival times must be strictly increasing")
    if len(ordered) < 3:
        raise ValueError("trip must contain two terminals and at least one interior event")
    return ordered


def benchmark(path: Path, trip_id: str, k: int, seed: int) -> dict[str, object]:
    rows = _trip_rows(path, trip_id)
    arrivals = tuple(_seconds(row["arrival_time"]) for row in rows)
    origin = arrivals[0]
    horizon = arrivals[-1] - origin
    times = tuple(Fraction(value - origin) for value in arrivals[1:-1])
    if not 0 <= k <= len(times):
        raise ValueError(f"k must lie in 0..{len(times)}")

    count = 0
    weight_total = 0
    uniform_max_total = 0
    bridge_max_total = 0
    uniform_square_total = 0
    bridge_square_total = 0
    map_weight = -1
    map_subset: tuple[int, ...] = ()
    map_gaps: tuple[int, ...] = ()

    for subset in itertools.combinations(range(len(times)), k):
        checkpoints = tuple(int(times[index]) for index in subset)
        boundaries = (0, *checkpoints, horizon)
        gaps = tuple(right - left for left, right in zip(boundaries, boundaries[1:]))
        weight = math.prod(gaps)
        maximum = max(gaps)
        square_sum = sum(gap * gap for gap in gaps)
        count += 1
        weight_total += weight
        uniform_max_total += maximum
        bridge_max_total += weight * maximum
        uniform_square_total += square_sum
        bridge_square_total += weight * square_sum
        if weight > map_weight:
            map_weight = weight
            map_subset = subset
            map_gaps = gaps

    plan = prepare_bridge_k_dpp(times, horizon, k)
    if plan.partition != Fraction(weight_total, horizon):
        raise AssertionError("implementation partition disagrees with benchmark enumeration")
    marginals = bridge_k_inclusion_probabilities(times, horizon, k)
    if sum(marginals, Fraction(0)) != k:
        raise AssertionError("implementation marginals do not sum to the checkpoint budget")
    sample = sample_prepared_bridge_k_dpp(plan, random.Random(seed))

    bridge_expected_max = Fraction(bridge_max_total, weight_total)
    uniform_expected_max = Fraction(uniform_max_total, count)
    bridge_expected_squares = Fraction(bridge_square_total, weight_total)
    uniform_expected_squares = Fraction(uniform_square_total, count)
    if bridge_expected_max >= uniform_expected_max:
        raise AssertionError("bridge design did not reduce the declared maximum-gap control")
    if bridge_expected_squares >= uniform_expected_squares:
        raise AssertionError("bridge design did not reduce the declared squared-gap control")

    def event(index: int) -> dict[str, object]:
        row = rows[index + 1]
        return {
            "candidate_index": index,
            "stop_id": row["stop_id"],
            "stop_sequence": int(row["stop_sequence"]),
            "arrival_time": row["arrival_time"],
            "offset_seconds": int(times[index]),
        }

    return {
        "schema": "green-path-dpp-bart-checkpoint-benchmark-v1",
        "source": {
            "path_argument": path.name,
            "sha256": _sha256(path),
            "trip_id": trip_id,
        },
        "design": {
            "events": len(rows),
            "interior_candidates": len(times),
            "k": k,
            "horizon_seconds": horizon,
            "candidate_offsets_seconds": [int(time) for time in times],
            "origin": {
                "stop_id": rows[0]["stop_id"],
                "arrival_time": rows[0]["arrival_time"],
            },
            "terminal": {
                "stop_id": rows[-1]["stop_id"],
                "arrival_time": rows[-1]["arrival_time"],
            },
        },
        "enumeration": {
            "subsets": count,
            "gap_product_sum": str(weight_total),
            "determinant_weight_sum": fraction_text(Fraction(weight_total, horizon)),
            "partition": fraction_text(plan.partition),
        },
        "bridge_dpp": {
            "expected_max_gap_seconds": _fraction_payload(bridge_expected_max),
            "expected_sum_squared_gaps_seconds2": _fraction_payload(bridge_expected_squares),
            "marginal_sum": fraction_text(sum(marginals, Fraction(0))),
            "minimum_marginal": _fraction_payload(min(marginals)),
            "maximum_marginal": _fraction_payload(max(marginals)),
            "inclusion_probabilities": [
                {**event(index), **_fraction_payload(probability)}
                for index, probability in enumerate(marginals)
            ],
        },
        "uniform_control": {
            "expected_max_gap_seconds": _fraction_payload(uniform_expected_max),
            "expected_sum_squared_gaps_seconds2": _fraction_payload(uniform_expected_squares),
        },
        "map_control": {
            "subset": list(map_subset),
            "events": [event(index) for index in map_subset],
            "gaps_seconds": list(map_gaps),
            "max_gap_seconds": max(map_gaps),
            "sum_squared_gaps_seconds2": sum(gap * gap for gap in map_gaps),
            "gap_product": str(map_weight),
            "determinant_weight": fraction_text(Fraction(map_weight, horizon)),
        },
        "sample": {
            "seed": seed,
            "subset": list(sample.subset),
            "events": [event(index) for index in sample.subset],
            "gaps_seconds": [int(gap) for gap in sample.gaps],
            "probability": fraction_text(sample.probability),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop-times", required=True, type=Path)
    parser.add_argument("--trip-id", required=True)
    parser.add_argument("--k", required=True, type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = (
        json.dumps(
            benchmark(args.stop_times, args.trip_id, args.k, args.seed), indent=2, sort_keys=True
        )
        + "\n"
    )
    if args.output is None:
        print(payload, end="")
    else:
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
