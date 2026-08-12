#!/usr/bin/env python3
"""Independent exact replay of the frozen BART checkpoint benchmark."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "research" / "bart_checkpoint_benchmark_v1.json"
EXPECTED_ARTIFACT_SHA256 = "d7cc7c7503b88d53b590a215c2a9b4aece8d96922cf1d49c5dbc8ddfdec32950"
EXPECTED_SOURCE_SHA256 = "5104c8d2e91b535ac2fc419293ea41de0d6b0b42022189adca19bc32798db2ff"


class VerificationError(RuntimeError):
    """Raised when the frozen application replay fails closed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def fraction(value: object) -> Fraction:
    if not isinstance(value, str):
        raise VerificationError("expected a rational string")
    return Fraction(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def independently_enumerate(times: Sequence[int], horizon: int, k: int) -> dict[str, object]:
    subset_count = 0
    gap_product_sum = 0
    bridge_max_total = 0
    bridge_square_total = 0
    uniform_max_total = 0
    uniform_square_total = 0
    marginal_numerators = [0] * len(times)
    map_weight = -1
    map_subset: tuple[int, ...] = ()
    map_gaps: tuple[int, ...] = ()

    for subset in itertools.combinations(range(len(times)), k):
        checkpoints = tuple(times[index] for index in subset)
        boundaries = (0, *checkpoints, horizon)
        gaps = tuple(right - left for left, right in zip(boundaries, boundaries[1:]))
        weight = math.prod(gaps)
        maximum = max(gaps)
        square_sum = sum(gap * gap for gap in gaps)
        subset_count += 1
        gap_product_sum += weight
        bridge_max_total += weight * maximum
        bridge_square_total += weight * square_sum
        uniform_max_total += maximum
        uniform_square_total += square_sum
        for index in subset:
            marginal_numerators[index] += weight
        if weight > map_weight:
            map_weight = weight
            map_subset = subset
            map_gaps = gaps

    return {
        "subset_count": subset_count,
        "gap_product_sum": gap_product_sum,
        "partition": Fraction(gap_product_sum, horizon),
        "bridge_max": Fraction(bridge_max_total, gap_product_sum),
        "bridge_squares": Fraction(bridge_square_total, gap_product_sum),
        "uniform_max": Fraction(uniform_max_total, subset_count),
        "uniform_squares": Fraction(uniform_square_total, subset_count),
        "marginals": tuple(Fraction(value, gap_product_sum) for value in marginal_numerators),
        "map_weight": Fraction(map_weight, horizon),
        "map_subset": map_subset,
        "map_gaps": map_gaps,
    }


def verify_artifact(artifact: Mapping[str, object]) -> None:
    require(artifact.get("schema") == "green-path-dpp-bart-checkpoint-benchmark-v1", "schema")
    source = artifact.get("source")
    design = artifact.get("design")
    require(isinstance(source, Mapping), "source record missing")
    require(isinstance(design, Mapping), "design record missing")
    require(
        source.get("sha256") == EXPECTED_SOURCE_SHA256,
        "source hash mismatch",
    )
    times_value = design.get("candidate_offsets_seconds")
    require(isinstance(times_value, list), "candidate offsets missing")
    times = tuple(int(value) for value in times_value)
    horizon = int(design.get("horizon_seconds", -1))
    k = int(design.get("k", -1))
    expected = independently_enumerate(times, horizon, k)

    enumeration = artifact.get("enumeration")
    bridge = artifact.get("bridge_dpp")
    uniform = artifact.get("uniform_control")
    map_control = artifact.get("map_control")
    require(isinstance(enumeration, Mapping), "enumeration record missing")
    require(isinstance(bridge, Mapping), "bridge record missing")
    require(isinstance(uniform, Mapping), "uniform record missing")
    require(isinstance(map_control, Mapping), "MAP record missing")

    require(enumeration.get("subsets") == expected["subset_count"], "subset count mismatch")
    require(int(enumeration.get("gap_product_sum", -1)) == expected["gap_product_sum"], "gap sum")
    require(fraction(enumeration.get("partition")) == expected["partition"], "partition")
    require(
        fraction(enumeration.get("determinant_weight_sum")) == expected["partition"],
        "determinant sum",
    )
    bridge_max = fraction(bridge["expected_max_gap_seconds"]["exact"])
    bridge_squares = fraction(bridge["expected_sum_squared_gaps_seconds2"]["exact"])
    uniform_max = fraction(uniform["expected_max_gap_seconds"]["exact"])
    uniform_squares = fraction(uniform["expected_sum_squared_gaps_seconds2"]["exact"])
    require(bridge_max == expected["bridge_max"], "bridge maximum-gap expectation")
    require(bridge_squares == expected["bridge_squares"], "bridge squared-gap expectation")
    require(uniform_max == expected["uniform_max"], "uniform maximum-gap expectation")
    require(uniform_squares == expected["uniform_squares"], "uniform squared-gap expectation")
    require(bridge_max < uniform_max, "maximum-gap kill criterion failed")
    require(bridge_squares < uniform_squares, "squared-gap kill criterion failed")

    marginal_records = bridge.get("inclusion_probabilities")
    require(isinstance(marginal_records, list), "marginal records missing")
    marginals = tuple(fraction(record["exact"]) for record in marginal_records)
    require(marginals == expected["marginals"], "inclusion probabilities mismatch")
    require(sum(marginals, Fraction(0)) == k, "marginal budget mismatch")
    require(fraction(bridge.get("marginal_sum")) == k, "reported marginal sum mismatch")
    require(fraction(bridge["minimum_marginal"]["exact"]) == min(marginals), "minimum marginal")
    require(fraction(bridge["maximum_marginal"]["exact"]) == max(marginals), "maximum marginal")
    require(tuple(map_control.get("subset", ())) == expected["map_subset"], "MAP subset mismatch")
    require(tuple(map_control.get("gaps_seconds", ())) == expected["map_gaps"], "MAP gaps mismatch")
    require(fraction(map_control.get("determinant_weight")) == expected["map_weight"], "MAP weight")


def verify_mutations(artifact: Mapping[str, object]) -> int:
    mutations = []
    changed = json.loads(json.dumps(artifact))
    changed["enumeration"]["partition"] = str(fraction(changed["enumeration"]["partition"]) + 1)
    mutations.append(changed)
    changed = json.loads(json.dumps(artifact))
    changed["bridge_dpp"]["inclusion_probabilities"][0]["exact"] = "0"
    mutations.append(changed)
    changed = json.loads(json.dumps(artifact))
    changed["bridge_dpp"]["expected_max_gap_seconds"]["exact"] = changed["uniform_control"][
        "expected_max_gap_seconds"
    ]["exact"]
    mutations.append(changed)
    changed = json.loads(json.dumps(artifact))
    changed["map_control"]["subset"] = list(reversed(changed["map_control"]["subset"]))
    mutations.append(changed)
    rejected = 0
    for mutation in mutations:
        try:
            verify_artifact(mutation)
        except (VerificationError, ValueError, TypeError, KeyError):
            rejected += 1
    require(rejected == len(mutations), "a targeted BART mutation survived")
    return rejected


def main() -> None:
    require(EXPECTED_ARTIFACT_SHA256 != "PENDING", "frozen artifact hash is not configured")
    require(sha256(ARTIFACT) == EXPECTED_ARTIFACT_SHA256, "frozen artifact hash mismatch")
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    verify_artifact(artifact)
    mutations = verify_mutations(artifact)
    print(
        "[PASS] frozen BART checkpoint benchmark - "
        "80730 subsets; 27 marginals; 2 strict controls; "
        f"{mutations}/{mutations} rejected mutations"
    )


if __name__ == "__main__":
    main()
