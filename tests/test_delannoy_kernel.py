from __future__ import annotations

import itertools
import random
import unittest
from fractions import Fraction
from math import factorial

from green_path_dpp import (
    build_incremental_network,
    certified_delannoy_interval,
    certify_delannoy,
    delannoy_t,
    dpp_subset_weight,
    effective_resistance,
    green_matrix,
    min_kernel_cardinality_weights,
    min_kernel_subset_weight,
    path_dpp_cardinality_distribution,
    path_dpp_cardinality_weights,
    path_dpp_partition,
    sample_min_kernel_k_dpp,
    sample_path_dpp,
    sample_path_k_dpp,
)


def multiply(left, right):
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


def a_matrix(n: int):
    k = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for index in range(n - 1):
        k[index][index + 1] = index + 1
        k[index + 1][index] = -(index + 1)
    k_squared = multiply(tuple(map(tuple, k)), tuple(map(tuple, k)))
    return tuple(
        tuple(Fraction(row == column) - k_squared[row][column] for column in range(n))
        for row in range(n)
    )


def determinant(matrix):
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


class CountingRng:
    def __init__(self, seed: int):
        self.source = random.Random(seed)
        self.calls = 0

    def randrange(self, stop: int, /) -> int:
        self.calls += 1
        return self.source.randrange(stop)


class CertifiedEvaluationTests(unittest.TestCase):
    def test_integer_dimension_one_is_linear(self):
        for n in range(20):
            self.assertEqual(delannoy_t(1, n), 2 * n + 1)

    def test_scalar_certificate_matches_independent_recurrence(self):
        for x in (Fraction(0), Fraction(1, 2), Fraction(2, 3), Fraction(3, 2), Fraction(5)):
            for n in range(18):
                certificate = certify_delannoy(x, n)
                certificate.assert_valid()
                self.assertEqual(certificate.value, delannoy_t(x, n))

    def test_repaired_endpoint_scope(self):
        certificate = certify_delannoy(Fraction(1, 2), 7)
        first = certificate.ratios[0]
        self.assertEqual(first.n, 1)
        self.assertEqual(first.lower, first.ratio)
        self.assertEqual(first.upper, first.ratio)
        for step in certificate.ratios[1:]:
            self.assertLess(step.lower, step.ratio)
            self.assertLess(step.ratio, step.upper)

    def test_rational_interval_contains_interior_value(self):
        interval = certified_delannoy_interval("1/2", "2/3", 13)
        interval.assert_valid()
        middle = delannoy_t(Fraction(7, 12), 13)
        self.assertLessEqual(interval.lower.value, middle)
        self.assertLessEqual(middle, interval.upper.value)


class DppTests(unittest.TestCase):
    def test_green_formula_inverts_i_minus_k_squared(self):
        for n in range(1, 10):
            product = multiply(a_matrix(n), green_matrix(n))
            identity = tuple(
                tuple(Fraction(row == column) for column in range(n)) for row in range(n)
            )
            self.assertEqual(product, identity)

    def test_partition_matches_exact_subset_enumeration(self):
        for n in range(8):
            y = Fraction(3, 2)
            total = Fraction(0)
            for size in range(n + 1):
                for subset in itertools.combinations(range(n), size):
                    total += dpp_subset_weight(n, y, subset)
            self.assertEqual(path_dpp_partition(n, y), total)

    def test_partition_is_squared_delannoy_value(self):
        for x in (Fraction(1, 2), Fraction(2, 3), Fraction(3)):
            y = (2 * x + 1) ** 2 - 1
            for n in range(12):
                self.assertEqual(path_dpp_partition(n, y), delannoy_t(x, n) ** 2)

    def test_sample_reports_exact_mass_and_stays_linear(self):
        n = 200
        y = Fraction(7, 3)
        rng = CountingRng(20260730)
        sample = sample_path_dpp(n, y, rng)
        self.assertEqual(sample.weight, dpp_subset_weight(n, y, sample.subset))
        self.assertEqual(sample.partition, path_dpp_partition(n, y))
        self.assertEqual(sample.probability, sample.weight / sample.partition)
        self.assertEqual(tuple(sorted(set(sample.subset))), sample.subset)
        self.assertLessEqual(rng.calls, 4 * n + 4)

    def test_sampler_empirical_distribution_matches_exact_small_case(self):
        n = 3
        y = Fraction(2)
        rng = random.Random(91)
        draws = 12_000
        counts = {}
        for _ in range(draws):
            subset = sample_path_dpp(n, y, rng).subset
            counts[subset] = counts.get(subset, 0) + 1
        partition = path_dpp_partition(n, y)
        for size in range(n + 1):
            for subset in itertools.combinations(range(n), size):
                expected = float(dpp_subset_weight(n, y, subset) / partition)
                observed = counts.get(subset, 0) / draws
                self.assertLess(abs(observed - expected), 0.025)


class FixedCardinalityDppTests(unittest.TestCase):
    def test_generic_min_kernel_formula_and_cardinality_weights(self):
        tails = (Fraction(5), Fraction(2), Fraction(1, 3), Fraction(1, 10))
        matrix = tuple(
            tuple(tails[max(row, column)] for column in range(len(tails)))
            for row in range(len(tails))
        )
        expected_weights = []
        for size in range(len(tails) + 1):
            total = Fraction(0)
            for subset in itertools.combinations(range(len(tails)), size):
                direct = determinant(
                    tuple(tuple(matrix[row][column] for column in subset) for row in subset)
                )
                self.assertEqual(min_kernel_subset_weight(tails, subset), direct)
                total += direct
            expected_weights.append(total)
        self.assertEqual(min_kernel_cardinality_weights(tails), tuple(expected_weights))

    def test_path_cardinality_weights_match_enumeration_and_partition(self):
        for n in range(9):
            coefficients = path_dpp_cardinality_weights(n)
            expected = tuple(
                sum(
                    (
                        dpp_subset_weight(n, 1, subset)
                        for subset in itertools.combinations(range(n), size)
                    ),
                    Fraction(0),
                )
                for size in range(n + 1)
            )
            self.assertEqual(coefficients, expected)
            self.assertEqual(coefficients[-1], Fraction(1, factorial(n) ** 2))
            for y in (Fraction(0), Fraction(1, 3), Fraction(2)):
                evaluated = sum(
                    (coefficient * y**size for size, coefficient in enumerate(coefficients)),
                    Fraction(0),
                )
                self.assertEqual(evaluated, path_dpp_partition(n, y))

    def test_cardinality_distribution_has_exact_moments(self):
        n = 7
        y = Fraction(5, 3)
        distribution = path_dpp_cardinality_distribution(n, y)
        distribution.assert_valid()
        direct_masses = []
        for size in range(n + 1):
            direct_masses.append(
                sum(
                    (
                        dpp_subset_weight(n, y, subset)
                        for subset in itertools.combinations(range(n), size)
                    ),
                    Fraction(0),
                )
            )
        self.assertEqual(sum(direct_masses, Fraction(0)), distribution.partition)
        direct_probabilities = tuple(mass / distribution.partition for mass in direct_masses)
        self.assertEqual(distribution.probabilities, direct_probabilities)
        direct_mean = sum(
            (size * probability for size, probability in enumerate(direct_probabilities)),
            Fraction(0),
        )
        direct_variance = sum(
            (
                (Fraction(size) - direct_mean) ** 2 * probability
                for size, probability in enumerate(direct_probabilities)
            ),
            Fraction(0),
        )
        self.assertEqual(distribution.mean, direct_mean)
        self.assertEqual(distribution.variance, direct_variance)

    def test_fixed_size_sampler_reports_exact_mass_and_complexity(self):
        n = 80
        k = 17
        rng = CountingRng(20260801)
        sample = sample_path_k_dpp(n, k, rng)
        self.assertEqual(len(sample.subset), k)
        self.assertEqual(sample.weight, dpp_subset_weight(n, 1, sample.subset))
        self.assertEqual(sample.partition, path_dpp_cardinality_weights(n, k)[k])
        self.assertEqual(sample.probability, sample.weight / sample.partition)
        self.assertLessEqual(rng.calls, n + k + 2)

    def test_fixed_size_sampler_empirical_distribution(self):
        n = 5
        k = 2
        rng = random.Random(811)
        draws = 12_000
        counts = {}
        for _ in range(draws):
            subset = sample_path_k_dpp(n, k, rng).subset
            counts[subset] = counts.get(subset, 0) + 1
        partition = path_dpp_cardinality_weights(n, k)[k]
        for subset in itertools.combinations(range(n), k):
            expected = float(dpp_subset_weight(n, 1, subset) / partition)
            observed = counts.get(subset, 0) / draws
            self.assertLess(abs(observed - expected), 0.025)

    def test_generic_fixed_size_sampler_and_boundary_sizes(self):
        tails = (Fraction(7), Fraction(3), Fraction(1))
        sample = sample_min_kernel_k_dpp(tails, 2, random.Random(4))
        self.assertEqual(len(sample.subset), 2)
        self.assertEqual(sample.weight, min_kernel_subset_weight(tails, sample.subset))
        self.assertEqual(sample.partition, min_kernel_cardinality_weights(tails, 2)[2])
        self.assertEqual(sample_path_k_dpp(0, 0).subset, ())
        self.assertEqual(sample_path_k_dpp(5, 5).subset, tuple(range(5)))


class IncrementalNetworkTests(unittest.TestCase):
    def test_every_increment_matches_direct_kernel_and_invariant(self):
        for n in range(16):
            state, audits = build_incremental_network(n, Fraction(11, 3))
            state.assert_invariant()
            self.assertTrue(all(audit.passed for audit in audits))
            full = green_matrix(n)
            plus_direct = tuple(
                tuple(full[row][column] for column in state.plus.nodes) for row in state.plus.nodes
            )
            minus_direct = tuple(
                tuple(full[row][column] for column in state.minus.nodes)
                for row in state.minus.nodes
            )
            self.assertEqual(state.plus.green, plus_direct)
            self.assertEqual(state.minus.green, minus_direct)

    def test_old_pairwise_resistances_are_preserved(self):
        state, audits = build_incremental_network(12, 3)
        self.assertTrue(all(audit.plus_old_resistances_preserved for audit in audits))
        self.assertTrue(all(audit.minus_old_resistances_preserved for audit in audits))
        if len(state.plus.green) >= 2:
            self.assertGreater(effective_resistance(state.plus.green, 0, 1), 0)


class DomainTests(unittest.TestCase):
    def test_float_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            certify_delannoy(0.5, 4)
        with self.assertRaises(TypeError):
            sample_path_dpp(4, 3.0)

    def test_negative_domains_are_rejected(self):
        with self.assertRaises(ValueError):
            certify_delannoy(Fraction(-1, 4), 4)
        with self.assertRaises(ValueError):
            sample_path_dpp(4, -1)

    def test_fixed_cardinality_domains_are_rejected(self):
        with self.assertRaises(ValueError):
            sample_path_k_dpp(4, 5)
        with self.assertRaises(TypeError):
            sample_path_k_dpp(4, True)
        with self.assertRaises(ValueError):
            min_kernel_cardinality_weights((1, 1))
        with self.assertRaises(ValueError):
            min_kernel_cardinality_weights((1, 2))
        with self.assertRaises(ValueError):
            sample_min_kernel_k_dpp((1, 0), 1)


if __name__ == "__main__":
    unittest.main()
