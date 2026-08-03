#!/usr/bin/env python3.14t
"""Independent exact replay of the fixed-cardinality path-DPP algorithms."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction
from math import factorial
from typing import Mapping, Sequence

import green_path_dpp as implementation


class VerificationError(RuntimeError):
    """Raised when an exact replay gate fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def multiply(
    left: Sequence[Sequence[Fraction]],
    right: Sequence[Sequence[Fraction]],
) -> tuple[tuple[Fraction, ...], ...]:
    if not left:
        return ()
    return tuple(
        tuple(
            sum(
                (left[row][middle] * right[middle][column] for middle in range(len(right))),
                Fraction(0),
            )
            for column in range(len(right[0]))
        )
        for row in range(len(left))
    )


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
            raise VerificationError("independent matrix inversion found a singular pivot")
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


def independent_green(n: int) -> tuple[tuple[Fraction, ...], ...]:
    """Build B_n by inverting I-K_n^2, without the tail formula."""

    skew = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for index in range(n - 1):
        skew[index][index + 1] = index + 1
        skew[index + 1][index] = -(index + 1)
    skew_tuple = tuple(tuple(row) for row in skew)
    squared = multiply(skew_tuple, skew_tuple)
    system = tuple(
        tuple(Fraction(row == column) - squared[row][column] for column in range(n))
        for row in range(n)
    )
    return inverse(system)


def principal_minor(matrix: Sequence[Sequence[Fraction]], subset: Sequence[int]) -> Fraction:
    return determinant(tuple(tuple(matrix[row][column] for column in subset) for row in subset))


def independent_cardinality_weights(
    matrix: Sequence[Sequence[Fraction]],
) -> tuple[Fraction, ...]:
    size = len(matrix)
    return tuple(
        sum(
            (
                principal_minor(matrix, subset)
                for subset in itertools.combinations(range(size), cardinality)
            ),
            Fraction(0),
        )
        for cardinality in range(size + 1)
    )


def independent_delannoy(x: Fraction, n: int) -> Fraction:
    t = 2 * x + 1
    if n == 0:
        return Fraction(1)
    previous = Fraction(1)
    current = t
    for index in range(1, n):
        previous, current = current, (t * current + index * previous) / (index + 1)
    return current


def evaluate(coefficients: Sequence[Fraction], point: Fraction) -> Fraction:
    return sum(
        (coefficient * point**degree for degree, coefficient in enumerate(coefficients)),
        Fraction(0),
    )


def independent_moments(
    coefficients: Sequence[Fraction], y: Fraction
) -> tuple[Fraction, Fraction, Fraction]:
    masses = tuple(coefficient * y**size for size, coefficient in enumerate(coefficients))
    partition = sum(masses, Fraction(0))
    probabilities = tuple(mass / partition for mass in masses)
    mean = sum(
        (size * probability for size, probability in enumerate(probabilities)),
        Fraction(0),
    )
    variance = sum(
        (
            (Fraction(size) - mean) ** 2 * probability
            for size, probability in enumerate(probabilities)
        ),
        Fraction(0),
    )
    return partition, mean, variance


EXPECTED_N6_COEFFICIENTS = (
    Fraction(1),
    Fraction(23, 15),
    Fraction(337, 450),
    Fraction(341, 2700),
    Fraction(1117, 129600),
    Fraction(29, 129600),
    Fraction(1, 518400),
)
EXPECTED_N6_PARTITION = Fraction(4225, 256)
EXPECTED_N6_MEAN = Fraction(618, 325)
EXPECTED_N6_VARIANCE = Fraction(96988, 105625)


def canonical_certificate() -> dict[str, object]:
    return {
        "n": 6,
        "y": Fraction(3),
        "coefficients": EXPECTED_N6_COEFFICIENTS,
        "partition": EXPECTED_N6_PARTITION,
        "mean": EXPECTED_N6_MEAN,
        "variance": EXPECTED_N6_VARIANCE,
        "top_coefficient": Fraction(1, factorial(6) ** 2),
    }


def verify_certificate(certificate: Mapping[str, object]) -> dict[str, object]:
    n = certificate.get("n")
    y = certificate.get("y")
    require(n == 6, "certificate dimension mismatch")
    require(y == Fraction(3), "certificate activity mismatch")
    green = independent_green(6)
    coefficients = independent_cardinality_weights(green)
    require(
        tuple(certificate.get("coefficients", ())) == coefficients,
        "cardinality coefficients mismatch",
    )
    require(
        implementation.path_dpp_cardinality_weights(6) == coefficients,
        "implementation coefficients disagree with independent enumeration",
    )
    partition, mean, variance = independent_moments(coefficients, Fraction(3))
    require(certificate.get("partition") == partition, "partition mismatch")
    require(certificate.get("mean") == mean, "mean mismatch")
    require(certificate.get("variance") == variance, "variance mismatch")
    require(
        certificate.get("top_coefficient") == determinant(green),
        "top coefficient mismatch",
    )
    require(
        partition == independent_delannoy(Fraction(1, 2), 6) ** 2,
        "independent Delannoy recurrence does not square to the partition",
    )
    distribution = implementation.path_dpp_cardinality_distribution(6, 3)
    require(distribution.partition == partition, "implementation partition mismatch")
    require(distribution.mean == mean, "implementation mean mismatch")
    require(distribution.variance == variance, "implementation variance mismatch")
    return {
        "coefficients": coefficients,
        "partition": partition,
        "mean": mean,
        "variance": variance,
    }


def verify_range() -> tuple[int, int]:
    subset_count = 0
    sample_count = 0
    for n in range(9):
        green = independent_green(n)
        expected = independent_cardinality_weights(green)
        subset_count += 1 << n
        require(
            implementation.path_dpp_cardinality_weights(n) == expected,
            f"coefficient mismatch at n={n}",
        )
        require(
            expected[-1] == Fraction(1, factorial(n) ** 2),
            f"top determinant mismatch at n={n}",
        )
        sizes = sorted({0, 1 if n else 0, n // 2, n})
        for k in sizes:
            sample = implementation.sample_path_k_dpp(n, k, random.Random(1000 * n + k))
            require(len(sample.subset) == k, f"wrong sample size at n={n}, k={k}")
            require(
                sample.weight == principal_minor(green, sample.subset),
                f"sample weight mismatch at n={n}, k={k}",
            )
            require(
                sample.partition == expected[k],
                f"sample partition mismatch at n={n}, k={k}",
            )
            sample_count += 1
    return subset_count, sample_count


def verify_partition_range() -> int:
    checks = 0
    for n in range(9):
        coefficients = independent_cardinality_weights(independent_green(n))
        for x in (Fraction(0), Fraction(1, 2), Fraction(2, 3), Fraction(3)):
            y = (2 * x + 1) ** 2 - 1
            require(
                evaluate(coefficients, y) == independent_delannoy(x, n) ** 2,
                f"partition identity mismatch at x={x}, n={n}",
            )
            checks += 1
    return checks


def verify_generic_min_kernel() -> int:
    tails = (Fraction(7), Fraction(3), Fraction(1), Fraction(1, 4))
    matrix = tuple(
        tuple(tails[max(row, column)] for column in range(len(tails))) for row in range(len(tails))
    )
    expected = independent_cardinality_weights(matrix)
    require(
        implementation.min_kernel_cardinality_weights(tails) == expected,
        "generic min-kernel coefficients mismatch",
    )
    for k in range(len(tails) + 1):
        sample = implementation.sample_min_kernel_k_dpp(tails, k, random.Random(2000 + k))
        require(
            sample.weight == principal_minor(matrix, sample.subset),
            "generic sample weight mismatch",
        )
        require(sample.partition == expected[k], "generic sample partition mismatch")
    return 1 << len(tails)


def mutation_controls() -> dict[str, bool]:
    mutations: dict[str, dict[str, object]] = {}

    changed = canonical_certificate()
    values = list(changed["coefficients"])
    values[2] += Fraction(1, 100)
    changed["coefficients"] = tuple(values)
    mutations["coefficient"] = changed

    changed = canonical_certificate()
    changed["partition"] = Fraction(16)
    mutations["partition"] = changed

    changed = canonical_certificate()
    changed["mean"] = Fraction(2)
    mutations["mean"] = changed

    changed = canonical_certificate()
    changed["variance"] = Fraction(1)
    mutations["variance"] = changed

    changed = canonical_certificate()
    changed["top_coefficient"] = Fraction(1, factorial(6))
    mutations["top_coefficient"] = changed

    outcomes: dict[str, bool] = {}
    for name, mutation in mutations.items():
        try:
            verify_certificate(mutation)
        except VerificationError:
            outcomes[name] = True
        else:
            outcomes[name] = False
    require(all(outcomes.values()), "one or more targeted mutations survived")
    return outcomes


def main() -> int:
    replay = verify_certificate(canonical_certificate())
    subset_count, sample_count = verify_range()
    partition_checks = verify_partition_range()
    generic_subsets = verify_generic_min_kernel()
    mutations = mutation_controls()
    print(
        "[PASS] independent I-K^2 inverses and principal-minor enumeration - "
        f"n=0..8; {subset_count} Delannoy subsets; {generic_subsets} generic subsets"
    )
    print(
        "[PASS] fixed-cardinality samples - "
        f"{sample_count} exact records matched independent minors and normalizers"
    )
    print(f"[PASS] squared partition identity - {partition_checks} rational (x,n) checks")
    print(
        "[PASS] frozen n=6 size law - "
        f"partition {replay['partition']}; mean {replay['mean']}; variance {replay['variance']}"
    )
    print(f"[PASS] targeted mutation rejection - {sum(mutations.values())}/{len(mutations)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
