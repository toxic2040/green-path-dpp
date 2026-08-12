#!/usr/bin/env python3
"""Independent exact replay for the two-boundary bridge checkpoint design."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction
from typing import Mapping, Sequence

import green_path_dpp as implementation


class VerificationError(RuntimeError):
    """Raised when an exact bridge replay gate fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def inverse(
    matrix: Sequence[Sequence[Fraction]],
) -> tuple[tuple[Fraction, ...], ...]:
    size = len(matrix)
    if size == 0:
        return ()
    rows = [
        list(matrix[row]) + [Fraction(row == column) for column in range(size)]
        for row in range(size)
    ]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if rows[row][column]),
            None,
        )
        if pivot is None:
            raise VerificationError("independent bridge precision was singular")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [value / scale for value in rows[column]]
        for row in range(size):
            if row == column:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [left - factor * right for left, right in zip(rows[row], rows[column])]
    return tuple(tuple(row[size:]) for row in rows)


def determinant(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    if not matrix:
        return Fraction(1)
    rows = [list(row) for row in matrix]
    value = Fraction(1)
    for column in range(len(rows)):
        pivot = next(
            (row for row in range(column, len(rows)) if rows[row][column]),
            None,
        )
        if pivot is None:
            return Fraction(0)
        if pivot != column:
            rows[column], rows[pivot] = rows[pivot], rows[column]
            value = -value
        diagonal = rows[column][column]
        value *= diagonal
        for row in range(column + 1, len(rows)):
            factor = rows[row][column] / diagonal
            for index in range(column, len(rows)):
                rows[row][index] -= factor * rows[column][index]
    return value


def independent_bridge(
    times: Sequence[Fraction], horizon: Fraction
) -> tuple[tuple[Fraction, ...], ...]:
    """Construct the Green matrix by inverting its Dirichlet path precision."""

    if not times:
        return ()
    boundaries = (Fraction(0), *times, horizon)
    gaps = tuple(right - left for left, right in zip(boundaries, boundaries[1:]))
    size = len(times)
    precision = []
    for row in range(size):
        values = [Fraction(0)] * size
        values[row] = 1 / gaps[row] + 1 / gaps[row + 1]
        if row:
            values[row - 1] = -1 / gaps[row]
        if row + 1 < size:
            values[row + 1] = -1 / gaps[row + 1]
        precision.append(tuple(values))
    return inverse(tuple(precision))


def principal_minor(matrix: Sequence[Sequence[Fraction]], subset: Sequence[int]) -> Fraction:
    return determinant(tuple(tuple(matrix[row][column] for column in subset) for row in subset))


def enumerate_law(
    times: tuple[Fraction, ...], horizon: Fraction, k: int
) -> tuple[dict[tuple[int, ...], Fraction], Fraction, tuple[Fraction, ...]]:
    matrix = independent_bridge(times, horizon)
    weights = {
        subset: principal_minor(matrix, subset)
        for subset in itertools.combinations(range(len(times)), k)
    }
    partition = sum(weights.values(), Fraction(0))
    marginals = tuple(
        sum(
            (weight for subset, weight in weights.items() if index in subset),
            Fraction(0),
        )
        / partition
        for index in range(len(times))
    )
    return weights, partition, marginals


def verify_regular_range() -> tuple[int, int, int]:
    subset_count = 0
    partition_count = 0
    marginal_count = 0
    for n in range(10):
        times = tuple(Fraction(time) for time in range(1, n + 1))
        horizon = Fraction(n + 1)
        independent = independent_bridge(times, horizon)
        require(
            implementation.bridge_kernel(times, horizon) == independent,
            f"bridge kernel disagrees with precision inverse at n={n}",
        )
        for k in range(n + 1):
            weights, partition, marginals = enumerate_law(times, horizon, k)
            subset_count += len(weights)
            for subset, expected in weights.items():
                require(
                    implementation.bridge_subset_weight(times, horizon, subset) == expected,
                    f"gap product mismatch at n={n}, k={k}, subset={subset}",
                )
            require(
                implementation.prepare_bridge_k_dpp(times, horizon, k).partition == partition,
                f"dynamic-program partition mismatch at n={n}, k={k}",
            )
            require(
                implementation.regular_bridge_k_partition(n, k) == partition,
                f"closed partition mismatch at n={n}, k={k}",
            )
            partition_count += 1
            require(
                implementation.bridge_k_inclusion_probabilities(times, horizon, k) == marginals,
                f"dynamic-program marginal mismatch at n={n}, k={k}",
            )
            require(
                implementation.regular_bridge_k_inclusion_probabilities(n, k) == marginals,
                f"closed marginal mismatch at n={n}, k={k}",
            )
            require(sum(marginals, Fraction(0)) == k, f"marginal sum mismatch at n={n}, k={k}")
            marginal_count += n
    return subset_count, partition_count, marginal_count


def verify_irregular_grids() -> tuple[int, int]:
    grids = (
        (
            (Fraction(1, 7), Fraction(1, 3), Fraction(5, 8), Fraction(9, 10)),
            Fraction(6, 5),
        ),
        (
            (Fraction(2), Fraction(7, 2), Fraction(5), Fraction(31, 4), Fraction(9)),
            Fraction(12),
        ),
    )
    subsets = 0
    samples = 0
    for times, horizon in grids:
        independent = independent_bridge(times, horizon)
        require(
            implementation.bridge_kernel(times, horizon) == independent,
            "irregular bridge kernel disagrees with precision inverse",
        )
        for k in range(len(times) + 1):
            weights, partition, marginals = enumerate_law(times, horizon, k)
            subsets += len(weights)
            plan = implementation.prepare_bridge_k_dpp(times, horizon, k)
            require(plan.partition == partition, "irregular partition mismatch")
            require(
                implementation.bridge_k_inclusion_probabilities(times, horizon, k) == marginals,
                "irregular marginal mismatch",
            )
            sample = implementation.sample_prepared_bridge_k_dpp(
                plan, ScriptedRng((0,) * max(k, 1))
            )
            require(sample.subset in weights, "irregular sampler returned an invalid subset")
            require(sample.weight == weights[sample.subset], "irregular sample weight mismatch")
            require(sample.probability == sample.weight / partition, "sample probability mismatch")
            samples += 1
    return subsets, samples


class ScriptedRng:
    def __init__(self, values: Sequence[int]):
        self.values = iter(values)

    def randrange(self, stop: int, /) -> int:
        value = next(self.values)
        if not 0 <= value < stop:
            raise VerificationError(f"scripted draw {value} lies outside 0..{stop - 1}")
        return value


class DecisionRequired(Exception):
    def __init__(self, stop: int):
        super().__init__(stop)
        self.stop = stop


class DecisionTreeRng:
    def __init__(self, values: Sequence[int]):
        self.values = iter(values)

    def randrange(self, stop: int, /) -> int:
        try:
            value = next(self.values)
        except StopIteration:
            raise DecisionRequired(stop) from None
        if not 0 <= value < stop:
            raise VerificationError(f"decision-tree draw {value} lies outside 0..{stop - 1}")
        return value


def enumerate_prepared_sampler_law(
    plan: implementation.BridgeKDppPlan,
) -> tuple[dict[tuple[int, ...], Fraction], int]:
    probabilities: dict[tuple[int, ...], Fraction] = {}
    leaves = 0

    def walk(prefix: tuple[int, ...], probability: Fraction) -> None:
        nonlocal leaves
        try:
            sample = implementation.sample_prepared_bridge_k_dpp(plan, DecisionTreeRng(prefix))
        except DecisionRequired as decision:
            require(decision.stop > 0, "sampler requested an empty integer range")
            for value in range(decision.stop):
                walk((*prefix, value), probability / decision.stop)
            return
        probabilities[sample.subset] = probabilities.get(sample.subset, Fraction(0)) + probability
        leaves += 1

    walk((), Fraction(1))
    return probabilities, leaves


def verify_irregular_sampler_decision_paths() -> tuple[int, int]:
    times = (Fraction(1), Fraction(3), Fraction(4))
    horizon = Fraction(5)
    path_count = 0
    laws = 0
    for k in range(len(times) + 1):
        weights, partition, _ = enumerate_law(times, horizon, k)
        plan = implementation.prepare_bridge_k_dpp(times, horizon, k)
        actual, paths = enumerate_prepared_sampler_law(plan)
        expected = {subset: weight / partition for subset, weight in weights.items()}
        require(actual == expected, f"irregular sampler decision law mismatch at k={k}")
        require(sum(actual.values(), Fraction(0)) == 1, "irregular sampler law lost mass")
        path_count += paths
        laws += 1
    return path_count, laws


def verify_polya_decision_paths() -> tuple[int, int]:
    path_count = 0
    laws = 0
    for n in range(6):
        times = tuple(Fraction(time) for time in range(1, n + 1))
        for k in range(n + 1):
            stops = tuple(range(2 * (k + 1), 2 * (k + 1) + n - k))
            paths = itertools.product(*(range(stop) for stop in stops))
            counts: Counter[tuple[int, ...]] = Counter()
            for path in paths:
                sample = implementation.sample_regular_bridge_k_dpp(n, k, ScriptedRng(path))
                counts[sample.subset] += 1
                path_count += 1
            total = sum(counts.values())
            weights, partition, _ = enumerate_law(times, Fraction(n + 1), k)
            require(set(counts) == set(weights), f"Pólya support mismatch at n={n}, k={k}")
            for subset, count in counts.items():
                require(
                    Fraction(count, total) == weights[subset] / partition,
                    f"Pólya decision-path law mismatch at n={n}, k={k}, subset={subset}",
                )
            laws += 1
    return path_count, laws


def independent_gap_moments(n: int, k: int) -> tuple[Fraction, Fraction, Fraction]:
    times = tuple(Fraction(time) for time in range(1, n + 1))
    weights, partition, _ = enumerate_law(times, Fraction(n + 1), k)
    mean = Fraction(n + 1, k + 1)
    dpp_variance = (
        sum(
            (
                weight * (Fraction(subset[0] + 1 if subset else n + 1) - mean) ** 2
                for subset, weight in weights.items()
            ),
            Fraction(0),
        )
        / partition
    )
    uniform_variance = sum(
        ((Fraction(subset[0] + 1 if subset else n + 1) - mean) ** 2 for subset in weights),
        Fraction(0),
    ) / len(weights)
    return mean, dpp_variance, uniform_variance


def verify_gap_moments() -> int:
    checks = 0
    for n in range(1, 10):
        for k in range(n + 1):
            expected = independent_gap_moments(n, k)
            actual = implementation.regular_bridge_gap_moments(n, k)
            require(
                (actual.mean, actual.variance, actual.uniform_variance) == expected,
                f"gap-moment mismatch at n={n}, k={k}",
            )
            require(actual.variance_reduction >= 0, "bridge gap variance exceeded uniform")
            require(
                (actual.variance_reduction > 0) == (k > 0 and n - k > 1),
                f"strict gap-variance scope mismatch at n={n}, k={k}",
            )
            checks += 1
    return checks


def canonical_certificate() -> dict[str, object]:
    return {
        "n": 6,
        "k": 2,
        "partition": Fraction(math.comb(9, 4), 7),
        "marginals": (
            Fraction(5, 18),
            Fraction(5, 14),
            Fraction(23, 63),
            Fraction(23, 63),
            Fraction(5, 14),
            Fraction(5, 18),
        ),
        "gap_variance": Fraction(80, 63),
        "uniform_gap_variance": Fraction(14, 9),
    }


def verify_certificate(certificate: Mapping[str, object]) -> None:
    require(certificate.get("n") == 6, "certificate dimension mismatch")
    require(certificate.get("k") == 2, "certificate cardinality mismatch")
    times = tuple(Fraction(time) for time in range(1, 7))
    _, partition, marginals = enumerate_law(times, Fraction(7), 2)
    moments = independent_gap_moments(6, 2)
    require(certificate.get("partition") == partition, "certificate partition mismatch")
    require(certificate.get("marginals") == marginals, "certificate marginals mismatch")
    require(certificate.get("gap_variance") == moments[1], "certificate variance mismatch")
    require(
        certificate.get("uniform_gap_variance") == moments[2],
        "certificate uniform control mismatch",
    )


def verify_mutations() -> int:
    certificate = canonical_certificate()
    verify_certificate(certificate)
    mutations = []
    changed = dict(certificate)
    changed["partition"] = Fraction(changed["partition"]) + 1
    mutations.append(changed)
    changed = dict(certificate)
    changed["marginals"] = (Fraction(0), *tuple(changed["marginals"])[1:])
    mutations.append(changed)
    changed = dict(certificate)
    changed["gap_variance"] = certificate["uniform_gap_variance"]
    mutations.append(changed)
    changed = dict(certificate)
    changed["uniform_gap_variance"] = certificate["gap_variance"]
    mutations.append(changed)
    rejected = 0
    for mutation in mutations:
        try:
            verify_certificate(mutation)
        except VerificationError:
            rejected += 1
    require(rejected == len(mutations), "a targeted bridge mutation survived")
    return rejected


def main() -> None:
    subset_count, partition_count, marginal_count = verify_regular_range()
    print(
        "[PASS] regular bridge determinants, partitions, and marginals - "
        f"{subset_count} subsets; {partition_count} size laws; {marginal_count} marginals"
    )
    irregular_subsets, irregular_samples = verify_irregular_grids()
    print(
        "[PASS] irregular rational checkpoint plans - "
        f"{irregular_subsets} subsets; {irregular_samples} exact samples"
    )
    irregular_paths, irregular_laws = verify_irregular_sampler_decision_paths()
    print(
        "[PASS] irregular backward-sampler decision paths - "
        f"{irregular_paths} paths; {irregular_laws} complete laws"
    )
    path_count, laws = verify_polya_decision_paths()
    print(f"[PASS] Pólya urn decision paths - {path_count} paths; {laws} complete laws")
    moment_checks = verify_gap_moments()
    print(f"[PASS] exact bridge-vs-uniform gap moments - {moment_checks} size laws")
    mutations = verify_mutations()
    print(f"[PASS] targeted bridge mutation rejection - {mutations}/{mutations}")


if __name__ == "__main__":
    main()
