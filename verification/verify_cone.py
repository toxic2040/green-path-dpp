#!/usr/bin/env python3
"""Independent checks for the four-corner cone certifier.

Each check rebuilds the object by a second route and compares it exactly with
the fast result.  The verifier uses only the standard library and no floats.

  C1  e_k(B_n) from the exact characteristic polynomial of the explicit matrix
      B_n = (I - K_n^2)^-1 built by Gaussian elimination + Lagrange
      interpolation, versus the module's dynamic program and the public
      cardinality API.
  C2  (n!)^2 Z_n(3+w) from the shift-free integer recurrence, vs the Fraction
      e_k table pushed through an explicit Taylor shift by 3.
  C3  the cone polynomial evaluated at rational w where 4+w is a perfect
      square, versus T(x,a)^2 T(x,b)^2 - T(x,c)^2 T(x,d)^2 from the defining
      three-term T recurrence.  This bypasses B_n entirely.
  C4  three Taylor-shift implementations agree on the same input.
  C5  Kronecker poly_mul agrees with schoolbook on pseudo-random inputs.
  C6  the Sturm root counter agrees with hand-known root sets.
  C7  the three-outcome contract: CERTIFIED / REFUTED / INCONCLUSIVE all fire,
      and mutations of a certified coefficient list are never CERTIFIED.
"""

from __future__ import annotations

import random
from fractions import Fraction
from math import factorial

import green_path_dpp as dk
import green_path_dpp.cone as cc

FAILURES: list[str] = []
CHECKS = 0


def report(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if ok:
        print("  ok   %-58s %s" % (name, detail))
    else:
        FAILURES.append(name)
        print("  FAIL %-58s %s" % (name, detail))


# ---------------------------------------------------------------- C1 --------
def explicit_B(n: int) -> list[list[Fraction]]:
    """Build B_n by exact inversion of I-K_n squared, without Green tails."""

    skew = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for index in range(n - 1):
        skew[index][index + 1] = index + 1
        skew[index + 1][index] = -(index + 1)
    squared = [
        [
            sum(
                (skew[row][middle] * skew[middle][column] for middle in range(n)),
                Fraction(0),
            )
            for column in range(n)
        ]
        for row in range(n)
    ]
    rows = [
        [Fraction(row == column) - squared[row][column] for column in range(n)]
        + [Fraction(row == column) for column in range(n)]
        for row in range(n)
    ]
    for column in range(n):
        pivot = next(row for row in range(column, n) if rows[row][column])
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [value / scale for value in rows[column]]
        for row in range(n):
            if row == column:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [left - factor * right for left, right in zip(rows[row], rows[column])]
    return [row[n:] for row in rows]


def det_exact(matrix: list[list[Fraction]]) -> Fraction:
    size = len(matrix)
    rows = [list(row) for row in matrix]
    result = Fraction(1)
    for column in range(size):
        pivot = next((r for r in range(column, size) if rows[r][column]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != column:
            rows[column], rows[pivot] = rows[pivot], rows[column]
            result = -result
        result *= rows[column][column]
        inverse = 1 / rows[column][column]
        rows[column] = [value * inverse for value in rows[column]]
        for r in range(column + 1, size):
            factor = rows[r][column]
            if factor:
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[column])]
    return result


def ek_by_interpolation(n: int) -> list[Fraction]:
    """e_0..e_n of B_n by evaluating det(I + y B_n) at n+1 points."""

    if n == 0:
        return [Fraction(1)]
    B = explicit_B(n)
    points = [Fraction(k) for k in range(n + 1)]
    values = []
    for y in points:
        M = [[Fraction(i == j) + y * B[i][j] for j in range(n)] for i in range(n)]
        values.append(det_exact(M))
    # exact Lagrange interpolation to coefficient form
    coefficients = [Fraction(0)] * (n + 1)
    for index, (xi, yi) in enumerate(zip(points, values)):
        basis = [Fraction(1)]
        denominator = Fraction(1)
        for other, xj in enumerate(points):
            if other == index:
                continue
            nxt = [Fraction(0)] * (len(basis) + 1)
            for pos, value in enumerate(basis):
                nxt[pos] += -xj * value
                nxt[pos + 1] += value
            basis = nxt
            denominator *= xi - xj
        scale = yi / denominator
        for pos, value in enumerate(basis):
            coefficients[pos] += scale * value
    return coefficients


print("C1  e_k(B_n): determinant+interpolation vs the module dynamic program")
mismatch = []
for n in range(0, 13):
    reference = ek_by_interpolation(n)
    mine = cc.elementary_symmetric_table(n)
    if list(mine) != list(reference):
        mismatch.append(n)
report(
    "interpolation vs elementary_symmetric_table (n<=12)", not mismatch, "mismatches=%s" % mismatch
)

mismatch = []
for n in range(1, 13):
    if list(dk.path_dpp_cardinality_weights(n)) != ek_by_interpolation(n):
        mismatch.append(n)
report(
    "interpolation vs public cardinality weights (n<=12)", not mismatch, "mismatches=%s" % mismatch
)
mismatch = [
    n
    for n in range(1, 61)
    if list(dk.path_dpp_cardinality_weights(n)) != cc.elementary_symmetric_table(n)
]
report("public vs cone-certifier e_k tables (n<=60)", not mismatch, "mismatches=%s" % mismatch)

# also pin e_n = 1/(n!)^2, a closed form independent of both routes
bad = [
    n for n in range(1, 30) if cc.elementary_symmetric_table(n)[n] != Fraction(1, factorial(n) ** 2)
]
report("e_n(B_n) == 1/(n!)^2 (n<=29)", not bad, "bad=%s" % bad)


# ---------------------------------------------------------------- C2 --------
print("\nC2  (n!)^2 Z_n(3+w): shift-free recurrence vs Fraction table + shift")
table = cc.shifted_delannoy_root_table(60)
mismatch = []
for n in range(0, 61):
    fast = cc.shifted_delannoy_square(n, table)
    slow_fractions = cc.taylor_shift_synthetic(cc.elementary_symmetric_table(n), Fraction(3))
    slow = [value * factorial(n) ** 2 for value in slow_fractions]
    if [Fraction(v) for v in fast] != slow:
        mismatch.append(n)
report("integer recurrence vs Fraction shift (n<=60)", not mismatch, "mismatches=%s" % mismatch)

nonneg = all(value >= 0 for n in range(61) for value in table[n])
report("Ahat coefficients are nonnegative integers (n<=60)", nonneg)
degrees = all(len(table[n]) - 1 == n // 2 for n in range(61))
report("deg Ahat_n == n//2 (n<=60)", degrees)


# ---------------------------------------------------------------- C3 --------
print("\nC3  cone polynomial vs the original T three-term recurrence")


def T_direct(x: Fraction, n: int) -> Fraction:
    """T(x,n) from its defining recurrence, no B_n, no DPP."""

    t = 2 * x + 1
    if n == 0:
        return Fraction(1)
    previous, current = Fraction(1), t
    for index in range(1, n):
        previous, current = current, (t * current + index * previous) / (index + 1)
    return current


QUADS = [
    (4, 1, 2, 2),
    (6, 2, 4, 3),
    (8, 3, 6, 4),
    (9, 4, 6, 6),
    (12, 5, 10, 6),
    (18, 5, 15, 6),
    (20, 7, 14, 10),
    (30, 14, 28, 15),
    (36, 16, 32, 18),
]
# w chosen so 4+w is a perfect rational square -> t rational -> x rational
W_POINTS = [
    Fraction(0),
    Fraction(5),
    Fraction(12),
    Fraction(21),
    Fraction(-15, 16),
    Fraction(45, 4),
    Fraction(105, 64),
]
bad = []
for a, b, c, d in QUADS:
    coefficients = cc.cone_polynomial(a, b, c, d)
    scale = (factorial(a) * factorial(b) * factorial(c) * factorial(d)) ** 2
    for w in W_POINTS:
        if w < 0:
            continue
        tsq = 4 + w
        rn = Fraction(tsq.numerator).numerator
        root_n = round(tsq.numerator**0.5)
        root_d = round(tsq.denominator**0.5)
        if root_n * root_n != tsq.numerator or root_d * root_d != tsq.denominator:
            continue
        t = Fraction(root_n, root_d)
        x = (t - 1) / 2
        reference = (T_direct(x, a) * T_direct(x, b)) ** 2 - (T_direct(x, c) * T_direct(x, d)) ** 2
        mine = cc.poly_eval(coefficients, w) / scale
        if mine != reference:
            bad.append(((a, b, c, d), w))
        assert rn == tsq.numerator
report(
    "G(3+w) integer route vs T-recurrence at rational squares",
    not bad,
    "%d quadruples x %d points, bad=%s" % (len(QUADS), sum(1 for w in W_POINTS if w >= 0), bad),
)

# and the strict-positivity content: every checked point is strictly positive
positives = []
for a, b, c, d in QUADS:
    coefficients = cc.cone_polynomial(a, b, c, d)
    positives.append(all(cc.poly_eval(coefficients, w) > 0 for w in W_POINTS if w >= 0))
report("G(3+w) > 0 at every sampled w >= 0 for those quadruples", all(positives))


# ---------------------------------------------------------------- C4 --------
print("\nC4  Taylor shift: synthetic vs divide-and-conquer vs convolution")
rng = random.Random(20260802)
bad = []
for trial in range(12):
    degree = rng.randrange(1, 60)
    poly = [rng.randrange(0, 10**12) for _ in range(degree + 1)]
    s1 = cc.taylor_shift_synthetic(poly, 3)
    s2 = cc.taylor_shift_divide_conquer(poly, 3)
    s3 = cc.taylor_shift_convolution(poly, 3)
    if not (s1 == s2 == s3):
        bad.append(trial)
report("three shift routes agree on 12 random integer polys", not bad, "bad=%s" % bad)

# and against the real objects
bad = []
for n in range(0, 40):
    base = [value * factorial(n) ** 2 for value in cc.elementary_symmetric_table(n)]
    base = [int(v) for v in base]
    s1 = cc.taylor_shift_synthetic(base, 3)
    s2 = cc.taylor_shift_divide_conquer(base, 3)
    s3 = cc.taylor_shift_convolution(base, 3)
    fast = cc.shifted_delannoy_square(n, table)
    if not (s1 == s2 == s3 == fast):
        bad.append(n)
report("all shift routes == shift-free recurrence on (n!)^2 Z_n (n<=39)", not bad, "bad=%s" % bad)


# ---------------------------------------------------------------- C5 --------
print("\nC5  Kronecker product vs schoolbook")
bad = []
for trial in range(40):
    m = rng.randrange(9, 90)
    k = rng.randrange(9, 90)
    p = [rng.randrange(0, 10 ** rng.randrange(1, 40)) for _ in range(m)]
    q = [rng.randrange(0, 10 ** rng.randrange(1, 40)) for _ in range(k)]
    if cc.poly_mul(p, q) != cc._schoolbook(p, q):
        bad.append(trial)
report("Kronecker == schoolbook on 40 random products", not bad, "bad=%s" % bad)


# ---------------------------------------------------------------- C6 --------
print("\nC6  Sturm counter on polynomials with known roots")
cases = [
    ([-6, 11, -6, 1], 3, "(w-1)(w-2)(w-3)"),
    ([6, 11, 6, 1], 0, "(w+1)(w+2)(w+3)"),
    ([1, -2, 1], 1, "(w-1)^2 : one DISTINCT root"),
    ([3, -4, 2], 0, "2w^2-4w+3, no real roots"),
    ([-1, 0, 1], 1, "w^2-1"),
    ([0, -1, 0, 1], 1, "w^3-w : roots -1,0,1; open (0,inf) has 1"),
]
for poly, expected, label in cases:
    got = cc.sturm_positive_root_count(poly)
    report("sturm %-34s expect %d" % (label, expected), got == expected, "got %d" % got)


# ---------------------------------------------------------------- C7 --------
print("\nC7  the three-outcome contract")
status, neg, w0, val, roots = cc.decide_coefficients([5, 4, 3, 1])
report("all-nonneg, positive constant -> CERTIFIED", status == cc.CERTIFIED, status)

status, neg, w0, val, roots = cc.decide_coefficients([-1, 4, 3, 1])
report(
    "negative constant -> REFUTED with witness w=0",
    status == cc.REFUTED and w0 == 0,
    "%s w=%s" % (status, w0),
)

status, neg, w0, val, roots = cc.decide_coefficients([3, -4, 2])
report(
    "2w^2-4w+3 (neg coeff, positive on [0,inf)) -> INCONCLUSIVE_CONE",
    status == cc.INCONCLUSIVE and neg == (1,),
    "%s neg=%s" % (status, neg),
)

status, neg, w0, val, roots = cc.decide_coefficients([3, -4, 2], escalate=True)
report(
    "same, --escalate -> CERTIFIED_STURM with 0 roots",
    status == cc.CERTIFIED_STURM and roots == 0,
    "%s roots=%s" % (status, roots),
)

status, neg, w0, val, roots = cc.decide_coefficients([1, -3, 1], escalate=True)
report("w^2-3w+1 (two roots in (0,inf)) -> REFUTED", status == cc.REFUTED, "%s w=%s" % (status, w0))

# end-to-end refutation on a comparison known to be FALSE: swap the pairs
certificate = cc.certify_cone(2, 2, 4, 1, strict=False)
payload = certificate.to_json()
report(
    "reversed pair (2,2,4,1) -> REFUTED end to end",
    certificate.status == cc.REFUTED
    and payload.get("witness_v") == str(certificate.witness_point)
    and "witness_w" not in payload,
    "%s v=%s" % (certificate.status, certificate.witness_point),
)
certificate = cc.certify_cone(4, 1, 2, 2)
report("(4,1,2,2) -> CERTIFIED end to end", certificate.status == cc.CERTIFIED, certificate.status)

# mutation gate: perturb a certified coefficient list, never CERTIFIED
base = cc._trim(cc.cone_polynomial(8, 3, 6, 4))
survived = 0
for index in (0, 1, 3, 5, 11):
    mutated = list(base)
    mutated[index] = -abs(mutated[index]) - 1
    status, *_ = cc.decide_coefficients(mutated)
    if status == cc.CERTIFIED:
        survived += 1
report("5/5 targeted coefficient mutations rejected", survived == 0, "survived=%d" % survived)

# the unshifted cone really is false (the trace-rung failure) -- pin it
unshifted_negative = 0
for a, b, c, d in cc.four_corner_quadruples(20):
    z = {n: cc.elementary_symmetric_table(n) for n in (a, b, c, d)}
    left = cc._generic_mul(z[a], z[b])
    right = cc._generic_mul(z[c], z[d])
    diff = cc._generic_add(left, [-v for v in right])
    if any(value < 0 for value in diff):
        unshifted_negative += 1
report(
    "unshifted y-cone fails for some quadruples (n<=20)",
    unshifted_negative > 0,
    "%d of %d quadruples have a negative y-coeff"
    % (unshifted_negative, len(cc.four_corner_quadruples(20))),
)


# ---------------------------------------------------------------- C8 --------
print("\nC8  the linear route D(v), independently")
U = cc.delannoy_u_table(60)
bad = [n for n in range(61) if U[n][0] != factorial(n) * T_direct(Fraction(1, 2), n)]
report("Uhat_n(0) == n! T(1/2,n) from the T recurrence (n<=60)", not bad, "bad=%s" % bad)
bad = [n for n in range(61) if len(U[n]) - 1 != n or U[n][-1] != 1]
report("Uhat_n monic of degree n (n<=60)", not bad, "bad=%s" % bad)
bad = [n for n in range(61) if any(value <= 0 for value in U[n])]
report("Uhat_n coefficients strictly positive (n<=60)", not bad, "bad=%s" % bad)

# D(v) against the T recurrence at rational v -- no B_n anywhere
bad = []
points = [Fraction(0), Fraction(1, 7), Fraction(1), Fraction(13, 3), Fraction(50)]
for a, b, c, d in QUADS:
    D = cc.linear_cone_polynomial(a, b, c, d, U)
    scale = factorial(a) * factorial(b) * factorial(c) * factorial(d)
    for v in points:
        x = (2 + v - 1) / 2
        reference = scale * (T_direct(x, a) * T_direct(x, b) - T_direct(x, c) * T_direct(x, d))
        if cc.poly_eval(D, v) != reference:
            bad.append(((a, b, c, d), v))
report(
    "D(v) == a!b!c!d!(T_aT_b - T_cT_d) at 5 rational v",
    not bad,
    "%d quadruples, bad=%s" % (len(QUADS), bad),
)


# the two routes must be related by  (a!b!c!d!)^2 G(3+w)|_{w=v^2+4v} = D * Sigma
def _subst(poly_w):
    out = [0]
    power = [1]
    for coefficient in poly_w:
        if coefficient:
            out = cc.poly_add(out, cc.poly_scale(power, coefficient))
        power = cc.poly_mul(power, [0, 4, 1])
    return cc._trim(out)


bad = []
for a, b, c, d in cc.four_corner_quadruples(24):
    left, right = cc.linear_cone_sides(a, b, c, d, U)
    product = cc._trim(cc.poly_mul(cc.poly_sub(left, right), cc.poly_add(left, right)))
    if _subst(cc._trim(cc.cone_polynomial(a, b, c, d, table))) != product:
        bad.append((a, b, c, d))
report(
    "(a!b!c!d!)^2 G(3+w)|_{w=v^2+4v} == D*Sigma (all quads n<=24)",
    not bad,
    "%d quadruples, bad=%s" % (len(cc.four_corner_quadruples(24)), bad),
)

# both routes must agree on the verdict
disagree = []
for quad in cc.four_corner_quadruples(30):
    lin = cc.certify_cone(*quad, route=cc.LINEAR)
    sqr = cc.certify_cone(*quad, route=cc.SQUARED)
    if lin.status != sqr.status:
        disagree.append((quad, lin.status, sqr.status))
report(
    "linear and squared routes give the same verdict (n<=30)",
    not disagree,
    "%d quadruples, disagreements=%s" % (len(cc.four_corner_quadruples(30)), disagree[:5]),
)

# recompute the reported margin directly from the coefficient pairs
left, right = cc.linear_cone_sides(30, 14, 28, 15, U)
margin, argmin = cc.cone_margin(left, right)
by_hand = min(Fraction(left[j], right[j]) for j in range(len(right)) if right[j])
report(
    "cone_margin == direct min over j (30,14,28,15)",
    margin == by_hand,
    "margin=%s argmin=%d" % (margin, argmin),
)

print("\n%d checks, %d failures" % (CHECKS, len(FAILURES)))
if FAILURES:
    for name in FAILURES:
        print("   FAILED:", name)
    raise SystemExit(1)
