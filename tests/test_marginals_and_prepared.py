from __future__ import annotations

import copy
import itertools
import random
import unittest
from fractions import Fraction

import green_path_dpp as gp


def determinant(matrix):
    """Return an exact determinant by elimination."""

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


def multiply(left, right):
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


def inverse(matrix):
    size = len(matrix)
    if size == 0:
        return ()
    rows = [
        list(matrix[row]) + [Fraction(row == column) for column in range(size)]
        for row in range(size)
    ]
    for column in range(size):
        pivot = next(row for row in range(column, size) if rows[row][column])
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


def independent_green(n):
    """Build the Delannoy Green matrix by inverting I-K squared."""

    skew = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for index in range(n - 1):
        skew[index][index + 1] = index + 1
        skew[index + 1][index] = -(index + 1)
    skew = tuple(tuple(row) for row in skew)
    squared = multiply(skew, skew)
    system = tuple(
        tuple(Fraction(row == column) - squared[row][column] for column in range(n))
        for row in range(n)
    )
    return inverse(system)


def principal_minor(matrix, subset):
    return determinant(tuple(tuple(matrix[row][column] for column in subset) for row in subset))


def enumerated_marginals(matrix, y):
    """Enumerate the L-ensemble law without using a resolvent identity."""

    size = len(matrix)
    partition = Fraction(0)
    numerators = [Fraction(0)] * size
    for cardinality in range(size + 1):
        for subset in itertools.combinations(range(size), cardinality):
            mass = y**cardinality * principal_minor(matrix, subset)
            partition += mass
            for node in subset:
                numerators[node] += mass
    return tuple(value / partition for value in numerators), partition


class MinKernelMarginalTests(unittest.TestCase):
    def test_tridiagonal_formula_is_the_exact_inverse(self):
        cases = (
            (Fraction(7),),
            (Fraction(7), Fraction(3), Fraction(1)),
            (
                Fraction(11, 2),
                Fraction(3),
                Fraction(7, 6),
                Fraction(2, 9),
            ),
        )
        for tails in cases:
            diagonal, off_diagonal = gp.min_kernel_laplacian(tails)
            size = len(tails)
            laplacian = tuple(
                tuple(
                    diagonal[row]
                    if row == column
                    else -off_diagonal[min(row, column)]
                    if abs(row - column) == 1
                    else Fraction(0)
                    for column in range(size)
                )
                for row in range(size)
            )
            kernel = tuple(
                tuple(tails[max(row, column)] for column in range(size)) for row in range(size)
            )
            identity = tuple(
                tuple(Fraction(row == column) for column in range(size)) for row in range(size)
            )
            self.assertEqual(multiply(laplacian, kernel), identity)

    def test_generic_marginals_match_principal_minor_enumeration(self):
        cases = (
            (Fraction(7),),
            (Fraction(7), Fraction(3), Fraction(1)),
            (
                Fraction(11, 2),
                Fraction(3),
                Fraction(7, 6),
                Fraction(2, 9),
            ),
        )
        for tails in cases:
            matrix = tuple(
                tuple(tails[max(row, column)] for column in range(len(tails)))
                for row in range(len(tails))
            )
            for y in (Fraction(0), Fraction(1, 3), Fraction(5, 2)):
                expected, _ = enumerated_marginals(matrix, y)
                self.assertEqual(
                    gp.min_kernel_inclusion_probabilities(tails, y),
                    expected,
                    f"tails={tails} y={y}",
                )


class DelannoyMarginalTests(unittest.TestCase):
    def test_path_marginals_match_principal_minor_enumeration(self):
        for n in range(9):
            matrix = independent_green(n)
            for y in (Fraction(0), Fraction(1, 3), Fraction(3), Fraction(7, 2)):
                expected, partition = enumerated_marginals(matrix, y)
                self.assertEqual(
                    gp.inclusion_probabilities(n, y),
                    expected,
                    f"n={n} y={y}",
                )
                self.assertEqual(gp.path_dpp_partition(n, y), partition)

    def test_marginal_sum_is_the_exact_cardinality_mean(self):
        dimensions = (*range(21), 32, 60)
        for n in dimensions:
            for y in (Fraction(0), Fraction(1, 3), Fraction(3), Fraction(7, 2)):
                marginals = gp.inclusion_probabilities(n, y)
                distribution = gp.path_dpp_cardinality_distribution(n, y)
                self.assertEqual(sum(marginals, Fraction(0)), distribution.mean)
                self.assertTrue(all(Fraction(0) <= value <= 1 for value in marginals))


class PreparedSamplerTests(unittest.TestCase):
    def test_path_preparation_preserves_the_seeded_stream(self):
        for n in range(17):
            for k in sorted({0, 1 if n else 0, n // 2, n}):
                plan = gp.prepare_path_k_dpp(n, k)
                for seed in range(8):
                    direct_rng = random.Random(10_000 * n + 100 * k + seed)
                    prepared_rng = random.Random(10_000 * n + 100 * k + seed)
                    direct = gp.sample_path_k_dpp(n, k, direct_rng)
                    prepared = gp.sample_prepared_path_k_dpp(plan, prepared_rng)
                    self.assertEqual(direct, prepared)
                    self.assertEqual(direct_rng.getstate(), prepared_rng.getstate())

    def test_generic_preparation_preserves_the_seeded_stream(self):
        tails = (
            Fraction(8),
            Fraction(9, 2),
            Fraction(2),
            Fraction(3, 4),
            Fraction(1, 5),
        )
        for k in range(len(tails) + 1):
            plan = gp.prepare_min_kernel_k_dpp(tails, k)
            for seed in range(12):
                direct_rng = random.Random(1_000 * k + seed)
                prepared_rng = random.Random(1_000 * k + seed)
                direct = gp.sample_min_kernel_k_dpp(tails, k, direct_rng)
                prepared = gp.sample_prepared_min_kernel_k_dpp(plan, prepared_rng)
                self.assertEqual(direct, prepared)
                self.assertEqual(direct_rng.getstate(), prepared_rng.getstate())

    def test_repeated_draws_leave_prepared_plans_unchanged(self):
        path_plan = gp.prepare_path_k_dpp(18, 7)
        generic_tails = (
            Fraction(9),
            Fraction(5),
            Fraction(2),
            Fraction(1, 2),
        )
        generic_plan = gp.prepare_min_kernel_k_dpp(generic_tails, 2)
        path_snapshot = copy.deepcopy(path_plan)
        generic_snapshot = copy.deepcopy(generic_plan)
        path_rng = random.Random(37)
        generic_rng = random.Random(41)

        for _ in range(40):
            path_sample = gp.sample_prepared_path_k_dpp(path_plan, path_rng)
            self.assertEqual(
                path_sample.weight,
                gp.dpp_subset_weight(18, 1, path_sample.subset),
            )
            self.assertEqual(path_sample.partition, path_plan.partition)

            generic_sample = gp.sample_prepared_min_kernel_k_dpp(generic_plan, generic_rng)
            self.assertEqual(
                generic_sample.weight,
                gp.min_kernel_subset_weight(generic_tails, generic_sample.subset),
            )
            self.assertEqual(generic_sample.partition, generic_plan.partition)

        self.assertEqual(path_plan, path_snapshot)
        self.assertEqual(generic_plan, generic_snapshot)


if __name__ == "__main__":
    unittest.main()
