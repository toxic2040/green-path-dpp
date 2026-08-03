"""Exact algebraic checks along routes independent of the main algorithms.

The sampler laws are proved on every small subset by multiplying their exact
branch probabilities.  Cardinality coefficients are rebuilt with Newton's
identities and interpolation, while the scalar recurrence is checked against
its closed form.  No statistical tolerance enters these tests.
"""

from __future__ import annotations

import itertools
import unittest
from fractions import Fraction
from math import comb, factorial

import green_path_dpp as dk
from green_path_dpp.dpp import (
    _block_nodes,
    _build_block_dpp_plan,
    _build_min_kernel_k_dpp_plan,
)

# ------------------------------------------------------------------ helpers


def matmul(a, b):
    return tuple(
        tuple(
            sum((a[i][t] * b[t][j] for t in range(len(b))), Fraction(0)) for j in range(len(b[0]))
        )
        for i in range(len(a))
    )


def inverse(mat):
    n = len(mat)
    if n == 0:
        return ()
    rows = [list(mat[i]) + [Fraction(i == j) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if rows[r][c])
        rows[c], rows[p] = rows[p], rows[c]
        s = rows[c][c]
        rows[c] = [v / s for v in rows[c]]
        for r in range(n):
            if r != c and rows[r][c]:
                f = rows[r][c]
                rows[r] = [u - f * v for u, v in zip(rows[r], rows[c])]
    return tuple(tuple(r[n:]) for r in rows)


def det(mat):
    n = len(mat)
    rows = [list(r) for r in mat]
    val = Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if rows[r][c]), None)
        if p is None:
            return Fraction(0)
        if p != c:
            rows[c], rows[p] = rows[p], rows[c]
            val = -val
        d = rows[c][c]
        val *= d
        for r in range(c + 1, n):
            f = rows[r][c] / d
            if f:
                for j in range(c, n):
                    rows[r][j] -= f * rows[c][j]
    return val


def green_from_inverse(n):
    """B_n = (I - K_n^2)^{-1}, never the module's tail formula."""
    k = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n - 1):
        k[i][i + 1] = Fraction(i + 1)
        k[i + 1][i] = Fraction(-(i + 1))
    kt = tuple(tuple(r) for r in k)
    k2 = matmul(kt, kt)
    return inverse(tuple(tuple(Fraction(i == j) - k2[i][j] for j in range(n)) for i in range(n)))


def minor(mat, sub):
    return det(tuple(tuple(mat[r][c] for c in sub) for r in sub))


def newton_elementary(mat):
    n = len(mat)
    if n == 0:
        return (Fraction(1),)
    powers = [None, mat]
    for m in range(2, n + 1):
        powers.append(matmul(powers[m - 1], mat))
    p = [Fraction(0)] + [
        sum((powers[m][i][i] for i in range(n)), Fraction(0)) for m in range(1, n + 1)
    ]
    e = [Fraction(1)] + [Fraction(0)] * n
    for k in range(1, n + 1):
        e[k] = sum(((-1) ** (i - 1) * e[k - i] * p[i] for i in range(1, k + 1)), Fraction(0)) / k
    return tuple(e)


def lagrange_coefficients(points):
    n = len(points)
    coeffs = [Fraction(0)] * n
    for i, (xi, yi) in enumerate(points):
        basis = [Fraction(1)]
        denom = Fraction(1)
        for j, (xj, _) in enumerate(points):
            if i == j:
                continue
            denom *= xi - xj
            nxt = [Fraction(0)] * (len(basis) + 1)
            for d, c in enumerate(basis):
                nxt[d] -= c * xj
                nxt[d + 1] += c
            basis = nxt
        scale = yi / denom
        for d, c in enumerate(basis):
            coeffs[d] += c * scale
    return tuple(coeffs)


def t_closed_form(x, n):
    total = Fraction(0)
    for j in range(n + 1):
        num = Fraction(1)
        for r in range(j):
            num *= x - r
        total += Fraction(2) ** j * num / factorial(j) * comb(n, j)
    return total


def brute_chain_table(tails, max_r):
    m = len(tails)
    table = [[Fraction(0)] * (max_r + 1) for _ in range(m)]
    for i in range(m):
        for r in range(1, min(max_r, i + 1) + 1):
            acc = Fraction(0)
            for chain in itertools.combinations(range(i), r - 1):
                full = chain + (i,)
                prod = Fraction(1)
                for a, b in zip(full, full[1:]):
                    prod *= tails[a] - tails[b]
                acc += prod
            table[i][r] = acc
    return table


def block_k_path_probability(plan, local_subset):
    """Exact product of the branch probabilities `_sample_min_kernel_block` uses."""
    r = len(local_subset)
    if r == 0:
        return Fraction(1)
    a, s = plan.endpoint_coefficients, plan.tails
    last = local_subset[-1]
    prob = a[last][r] * s[last] / plan.cardinality_weights[r]
    current, remaining = last, r
    for j in reversed(local_subset[:-1]):
        prob *= a[j][remaining - 1] * (s[j] - s[current]) / a[current][remaining]
        current, remaining = j, remaining - 1
    return prob


def block_varying_probability(plan, y, local_subset):
    """Exact product of the branch probabilities `_sample_block` uses."""
    z = plan.partition
    if not local_subset:
        return Fraction(1) / z
    w, s = plan.endpoint_weights, plan.tails
    last = local_subset[-1]
    prob = (z - 1) / z * (y * w[last] * s[last] / (z - 1))
    current = last
    for j in reversed(local_subset[:-1]):
        prob *= (1 - Fraction(1) / w[current]) * (y * w[j] * (s[j] - s[current]) / (w[current] - 1))
        current = j
    return prob * Fraction(1) / w[current]


# ------------------------------------------------------------------ A. laws


class ExactSamplerLawTests(unittest.TestCase):
    """Check every small sampler branch with exact algebra."""

    def test_fixed_size_sampler_law_is_exact_for_every_subset(self):
        for n in range(9):
            b = green_from_inverse(n)
            tails = dk.green_tails(n)
            even_nodes = _block_nodes(n, 0)
            odd_nodes = _block_nodes(n, 1)
            for k in range(n + 1):
                even = _build_min_kernel_k_dpp_plan(
                    even_nodes, tuple(tails[i] for i in even_nodes), k
                )
                odd = _build_min_kernel_k_dpp_plan(odd_nodes, tuple(tails[i] for i in odd_nodes), k)
                lo = max(0, k - len(odd_nodes))
                hi = min(k, len(even_nodes))
                z_k = sum(
                    (
                        even.cardinality_weights[e] * odd.cardinality_weights[k - e]
                        for e in range(lo, hi + 1)
                    ),
                    Fraction(0),
                )
                total = Fraction(0)
                for subset in itertools.combinations(range(n), k):
                    ev = [i for i in subset if i % 2 == 0]
                    od = [i for i in subset if i % 2 == 1]
                    p = (
                        even.cardinality_weights[len(ev)]
                        * odd.cardinality_weights[len(od)]
                        / z_k
                        * block_k_path_probability(even, tuple(even_nodes.index(i) for i in ev))
                        * block_k_path_probability(odd, tuple(odd_nodes.index(i) for i in od))
                    )
                    self.assertEqual(p, minor(b, subset) / z_k, f"n={n} k={k} S={subset}")
                    total += p
                self.assertEqual(total, 1, f"n={n} k={k} law does not normalise")

    def test_varying_size_sampler_law_is_exact_for_every_subset(self):
        for n in range(8):
            b = green_from_inverse(n)
            for y in (Fraction(3), Fraction(1, 3)):
                even = _build_block_dpp_plan(n, y, 0)
                odd = _build_block_dpp_plan(n, y, 1)
                even_nodes = _block_nodes(n, 0)
                odd_nodes = _block_nodes(n, 1)
                z = even.partition * odd.partition
                total = Fraction(0)
                for size in range(n + 1):
                    for subset in itertools.combinations(range(n), size):
                        ev = [i for i in subset if i % 2 == 0]
                        od = [i for i in subset if i % 2 == 1]
                        p = block_varying_probability(
                            even, y, tuple(even_nodes.index(i) for i in ev)
                        ) * block_varying_probability(odd, y, tuple(odd_nodes.index(i) for i in od))
                        self.assertEqual(
                            p,
                            y**size * minor(b, subset) / z,
                            f"n={n} y={y} S={subset}",
                        )
                        total += p
                self.assertEqual(total, 1, f"n={n} y={y} law does not normalise")


# ------------------------------------------------------------------ B, C, D, E


class IndependentRouteTests(unittest.TestCase):
    def test_newton_identities_reproduce_the_cardinality_weights(self):
        for n in range(9):
            self.assertEqual(
                newton_elementary(green_from_inverse(n)),
                dk.path_dpp_cardinality_weights(n),
                f"n={n}",
            )

    def test_interpolated_determinant_reproduces_the_cardinality_weights(self):
        for n in range(9):
            b = green_from_inverse(n)
            pts = []
            for t in range(n + 1):
                y = Fraction(t + 1)
                pts.append(
                    (
                        y,
                        det(
                            tuple(
                                tuple(Fraction(i == j) + y * b[i][j] for j in range(n))
                                for i in range(n)
                            )
                        ),
                    )
                )
            self.assertEqual(
                lagrange_coefficients(pts), dk.path_dpp_cardinality_weights(n), f"n={n}"
            )

    def test_closed_form_anchors_the_three_term_recurrence(self):
        for x in (Fraction(0), Fraction(1, 2), Fraction(2, 3), Fraction(3), Fraction(7, 5)):
            for n in range(12):
                self.assertEqual(t_closed_form(x, n), dk.delannoy_t(x, n), f"x={x} n={n}")

    def test_closed_form_squared_equals_explicit_determinant(self):
        for n in range(8):
            b = green_from_inverse(n)
            for x in (Fraction(1, 2), Fraction(2, 3), Fraction(3)):
                y = (2 * x + 1) ** 2 - 1
                m = tuple(tuple(Fraction(i == j) + y * b[i][j] for j in range(n)) for i in range(n))
                self.assertEqual(det(m), t_closed_form(x, n) ** 2, f"x={x} n={n}")


class InternalTableTests(unittest.TestCase):
    def test_chain_table_matches_brute_force_enumeration(self):
        for n in range(11):
            tails = dk.green_tails(n)
            for parity in (0, 1):
                nodes = tuple(i for i in range(n) if i % 2 == parity)
                sub = tuple(tails[i] for i in nodes)
                if not sub:
                    continue
                plan = _build_min_kernel_k_dpp_plan(nodes, sub, len(sub))
                brute = brute_chain_table(sub, len(sub))
                for i in range(len(sub)):
                    for r in range(1, len(sub) + 1):
                        self.assertEqual(
                            plan.endpoint_coefficients[i][r],
                            brute[i][r],
                            f"a[{i}][{r}] n={n} parity={parity}",
                        )
                self.assertEqual(
                    plan.cardinality_weights[1:],
                    tuple(
                        sum((brute[i][r] * sub[i] for i in range(len(sub))), Fraction(0))
                        for r in range(1, len(sub) + 1)
                    ),
                    f"z_r n={n} parity={parity}",
                )


class GreenTailHypothesisTests(unittest.TestCase):
    """The hypothesis the Delannoy wrappers assume but never assert."""

    def test_tails_strictly_decrease_within_each_parity_block(self):
        for n in range(1, 121):
            s = dk.green_tails(n)
            for parity in (0, 1):
                idx = [i for i in range(n) if i % 2 == parity]
                for a, b in zip(idx, idx[1:]):
                    self.assertGreater(s[a], s[b], f"n={n} s[{a}] !> s[{b}]")
                for i in idx:
                    self.assertGreater(s[i], 0, f"n={n} s[{i}] !> 0")

    def test_delannoy_tails_would_be_accepted_by_the_generic_validator(self):
        for n in range(1, 40):
            s = dk.green_tails(n)
            for parity in (0, 1):
                block = tuple(s[i] for i in range(n) if i % 2 == parity)
                if block:
                    dk.min_kernel_cardinality_weights(block)  # must not raise


class CertifyEnclosureTests(unittest.TestCase):
    def test_strict_enclosure_holds_through_eighty_steps(self):
        for x in (
            Fraction(0),
            Fraction(1, 1000),
            Fraction(1, 2),
            Fraction(3),
            Fraction(10**6),
        ):
            for n in range(80):
                cert = dk.certify_delannoy(x, n)  # asserts internally
                self.assertEqual(cert.value, dk.delannoy_t(x, n), f"x={x} n={n}")
                self.assertLessEqual(cert.coarse_lower, cert.value)
                self.assertLessEqual(cert.value, cert.coarse_upper)


# ------------------------------------------------------------------ G. defect


class DimensionTypeTests(unittest.TestCase):
    """Guard the distinction between dimensions and truth values."""

    def test_bool_is_rejected_as_a_dimension(self):
        with self.assertRaises(TypeError):
            dk.certify_delannoy(Fraction(1, 2), True)


if __name__ == "__main__":
    unittest.main()
