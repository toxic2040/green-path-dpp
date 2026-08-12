from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

import green_path_dpp as gp


def determinant(matrix: tuple[tuple[Fraction, ...], ...]) -> Fraction:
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
            scale = rows[row][column] / diagonal
            for index in range(column, len(rows)):
                rows[row][index] -= scale * rows[column][index]
    return value


def principal_minor(matrix: tuple[tuple[Fraction, ...], ...], subset: tuple[int, ...]) -> Fraction:
    return determinant(tuple(tuple(matrix[row][column] for column in subset) for row in subset))


class BridgeKernelTests(unittest.TestCase):
    def test_gap_product_matches_every_small_principal_minor(self) -> None:
        for n in range(8):
            times = tuple(range(1, n + 1))
            matrix = gp.bridge_kernel(times, n + 1)
            for k in range(n + 1):
                for subset in itertools.combinations(range(n), k):
                    self.assertEqual(
                        gp.bridge_subset_weight(times, n + 1, subset),
                        principal_minor(matrix, subset),
                    )

    def test_irregular_plan_matches_complete_enumeration(self) -> None:
        times = (Fraction(1, 7), Fraction(1, 3), Fraction(5, 8), Fraction(9, 10))
        horizon = Fraction(6, 5)
        matrix = gp.bridge_kernel(times, horizon)
        for k in range(len(times) + 1):
            plan = gp.prepare_bridge_k_dpp(times, horizon, k)
            expected = sum(
                (
                    principal_minor(matrix, subset)
                    for subset in itertools.combinations(range(len(times)), k)
                ),
                Fraction(0),
            )
            self.assertEqual(plan.partition, expected)
            sample = gp.sample_prepared_bridge_k_dpp(plan, random.Random(100 + k))
            self.assertEqual(sample.weight, principal_minor(matrix, sample.subset))
            self.assertEqual(sample.probability, sample.weight / expected)
            self.assertEqual(sum(sample.gaps), horizon)

    def test_irregular_marginals_match_complete_enumeration(self) -> None:
        times = (Fraction(1, 8), Fraction(2, 7), Fraction(3, 5), Fraction(7, 9))
        horizon = Fraction(11, 10)
        matrix = gp.bridge_kernel(times, horizon)
        for k in range(len(times) + 1):
            weights = {
                subset: principal_minor(matrix, subset)
                for subset in itertools.combinations(range(len(times)), k)
            }
            partition = sum(weights.values(), Fraction(0))
            expected = tuple(
                sum(
                    (weight for subset, weight in weights.items() if index in subset),
                    Fraction(0),
                )
                / partition
                for index in range(len(times))
            )
            actual = gp.bridge_k_inclusion_probabilities(times, horizon, k)
            self.assertEqual(actual, expected)
            self.assertEqual(sum(actual, Fraction(0)), k)

    def test_domain_guards(self) -> None:
        with self.assertRaises(TypeError):
            gp.bridge_kernel((0.25,), 1)
        with self.assertRaises(ValueError):
            gp.bridge_kernel((Fraction(1, 2), Fraction(1, 3)), 1)
        with self.assertRaises(ValueError):
            gp.bridge_kernel((Fraction(1, 2),), Fraction(1, 2))
        with self.assertRaises(ValueError):
            gp.sample_bridge_k_dpp((Fraction(1, 3),), 1, 2)
        with self.assertRaises(TypeError):
            gp.bridge_subset_weight((1, 2), 3, (True,))
        with self.assertRaises(TypeError):
            gp.bridge_subset_weight((1, 2), 3, (Fraction(1),))


class RegularBridgeTests(unittest.TestCase):
    def test_closed_normalizer_and_marginals_match_generic_routes(self) -> None:
        for n in range(9):
            times = tuple(range(1, n + 1))
            for k in range(n + 1):
                plan = gp.prepare_bridge_k_dpp(times, n + 1, k)
                self.assertEqual(plan.partition, gp.regular_bridge_k_partition(n, k))
                generic = gp.bridge_k_inclusion_probabilities(times, n + 1, k)
                closed = gp.regular_bridge_k_inclusion_probabilities(n, k)
                self.assertEqual(closed, generic)
                self.assertEqual(sum(closed, Fraction(0)), k)

    def test_polya_sample_reports_the_exact_dpp_mass(self) -> None:
        for n in range(9):
            times = tuple(range(1, n + 1))
            for k in range(n + 1):
                sample = gp.sample_regular_bridge_k_dpp(n, k, random.Random(1000 * n + k))
                self.assertEqual(len(sample.subset), k)
                self.assertEqual(sum(sample.gaps), n + 1)
                self.assertEqual(
                    sample.weight,
                    gp.bridge_subset_weight(times, n + 1, sample.subset),
                )
                self.assertEqual(
                    sample.partition,
                    gp.prepare_bridge_k_dpp(times, n + 1, k).partition,
                )

    def test_gap_moments_match_enumeration_and_improve_on_uniform(self) -> None:
        for n in range(1, 9):
            for k in range(n + 1):
                moments = gp.regular_bridge_gap_moments(n, k)
                subsets = tuple(itertools.combinations(range(n), k))
                gap_weights = []
                first_gaps = []
                for subset in subsets:
                    selected = tuple(index + 1 for index in subset)
                    boundaries = (0, *selected, n + 1)
                    gaps = tuple(right - left for left, right in zip(boundaries, boundaries[1:]))
                    first_gaps.append(gaps[0])
                    gap_weights.append(math.prod(gaps))
                dpp_total = sum(gap_weights)
                dpp_mean = Fraction(
                    sum(
                        (weight * gap for weight, gap in zip(gap_weights, first_gaps)),
                        0,
                    ),
                    dpp_total,
                )
                dpp_variance = (
                    sum(
                        (
                            Fraction(weight) * (Fraction(gap) - moments.mean) ** 2
                            for weight, gap in zip(gap_weights, first_gaps)
                        ),
                        Fraction(0),
                    )
                    / dpp_total
                )
                uniform_variance = sum(
                    ((Fraction(gap) - moments.mean) ** 2 for gap in first_gaps),
                    Fraction(0),
                ) / len(first_gaps)
                self.assertEqual(dpp_mean, moments.mean)
                self.assertEqual(dpp_variance, moments.variance)
                self.assertEqual(uniform_variance, moments.uniform_variance)
                self.assertGreaterEqual(moments.variance_reduction, 0)
                if n - k > 1 and k > 0:
                    self.assertGreater(moments.variance_reduction, 0)


if __name__ == "__main__":
    unittest.main()
