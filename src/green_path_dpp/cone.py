#!/usr/bin/env python3
"""Exact cone certifier for the four-corner Delannoy comparison.

The Delannoy four-corner comparison is
T(x,a)T(x,b) > T(x,c)T(x,d) for ab = cd, a > c >= d > b and x >= 1/2.
With y = (2x+1)^2 - 1 and Z_n(y) = det(I + y B_n) = T(x,n)^2,
the half-line x >= 1/2 is exactly y >= 3 and the statement is

    G(y) := Z_a(y) Z_b(y) - Z_c(y) Z_d(y) > 0   on  [3, inf).

NAMING.  The partition polynomial is Z_n.  The polynomial n! T(x,n) is
a_n(x), written U_n below.  This keeps it distinct from the Legendre
polynomials, which are conventionally also denoted P_n.

TWO CERTIFICATES, one contract.

  SQUARED ROUTE.  Write
  y = 3 + w.  If every w-coefficient of G(3+w) is nonnegative and the constant
  term is positive, then G(3+w) > 0 for all w >= 0.  Nonnegativity of the
  unshifted y-coefficients is not required and does not hold in general.

  LINEAR ROUTE (default here, and strictly cheaper).  Put t = 2x+1 and
  v = t - 2, so v >= 0 is again exactly x >= 1/2.  With U_n := n! T(x,n) and
  Uhat_n(v) := U_n(2+v),

      D(v) := (c!d!) Uhat_a Uhat_b - (a!b!) Uhat_c Uhat_d
            = a!b!c!d! (T_a T_b - T_c T_d)

  and D nonnegative coefficientwise with D(0) > 0 is the same kind of finite
  exact certificate.  Degree a+b instead of 2(a+b), one polynomial product per
  side instead of two.  The two objects are related by

      (a!b!c!d!)^2 G(3+w) |_{w = v^2 + 4v}  =  D(v) * Sigma(v),
      Sigma := (c!d!) Uhat_a Uhat_b + (a!b!) Uhat_c Uhat_d  (visibly >= 0),

  so a nonnegative D also settles the squared object after the substitution.

THREE-OUTCOME CONTRACT:

  CERTIFIED          every coefficient >= 0 and the constant term > 0.
                     Conclusion: the comparison holds for this quadruple on all of
                     x >= 1/2.  Witness = sha256 of the exact coefficient list.
  REFUTED            an explicit rational point >= 0 where the certificate
                     polynomial is <= 0 is exhibited.  Conclusion: the comparison
                     FAILS for this quadruple.  Witness = that point.
  INCONCLUSIVE_CONE  some coefficient is negative but no witness point was
                     found.  The cone does not decide; the conjecture is
                     untouched.  Witness = the negative coefficient indices.
                     `--escalate` then runs an exact integer Sturm count on
                     [0, inf) and returns CERTIFIED_STURM or REFUTED.

Each certificate also reports the exact MARGIN  min_j L_j / R_j  over the two
nonnegative sides, so that the cone holds exactly when margin >= 1 and the
distance to failure is a reported rational rather than a yes/no.

ARITHMETIC.  Everything that decides an outcome is exact integer arithmetic.
No floats are used anywhere in the decision path.

THE SHIFT-FREE IDENTITY (the reason this is fast).  T obeys
(n+1)T_{n+1} = t T_n + n T_{n-1} with t = 2x+1, so U_n := n! T_n obeys

    U_0 = 1,  U_1 = t,  U_{n+1} = t U_n + n^2 U_{n-1}

with integer coefficients in t.  Substituting t = 2+v once, at the level of
the recurrence, gives Uhat directly:

    Uhat_0 = 1,  Uhat_1 = 2 + v,  Uhat_{n+1} = (2+v) Uhat_n + n^2 Uhat_{n-1}

-- strictly positive integer coefficients, monic of degree n.  U_n has the
parity of n, so U_n(t) = t^(n mod 2) A_n(t^2); since t^2 = 1 + y = 4 + w on
the shifted line the same trick gives the squared route:

    Ahat_0 = Ahat_1 = 1
    n even:  Ahat_{n+1} = Ahat_n + n^2 Ahat_{n-1}
    n odd :  Ahat_{n+1} = (4 + w) Ahat_n + n^2 Ahat_{n-1}
    (n!)^2 Z_n(3 + w) = (4 + w)^(n mod 2) Ahat_n(w)^2 .

The Taylor shift is therefore never performed on a built polynomial: the
recurrence is already in the certificate variable, every coefficient is a
nonnegative integer, and no Fraction is ever constructed.  Clearing factorials
makes each certificate an integer polynomial whose coefficient signs are the
signs of the real object.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from math import factorial

IntPoly = list[int]


# --------------------------------------------------------------------------
# exact polynomial primitives over Z (ascending coefficient order)
# --------------------------------------------------------------------------


def poly_add(left: IntPoly, right: IntPoly, scale: int = 1) -> IntPoly:
    """Return ``left + scale*right``."""

    size = max(len(left), len(right))
    return [
        (left[i] if i < len(left) else 0) + scale * (right[i] if i < len(right) else 0)
        for i in range(size)
    ]


def poly_sub(left: IntPoly, right: IntPoly) -> IntPoly:
    return poly_add(left, right, -1)


def poly_scale(poly: IntPoly, scale: int) -> IntPoly:
    return [scale * value for value in poly]


def _schoolbook(left: IntPoly, right: IntPoly) -> IntPoly:
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                if b:
                    result[i + j] += a * b
    return result


def poly_mul(left: IntPoly, right: IntPoly) -> IntPoly:
    """Exact product.  Kronecker substitution for the large nonnegative case.

    Packing every coefficient into a fixed byte slot turns one polynomial
    product into one big-integer product, which CPython evaluates with
    Karatsuba.  The slot must be wide enough that no product coefficient
    carries into its neighbour; the bound below guarantees that.
    """

    if not left or not right:
        return []
    small, large = (left, right) if len(left) <= len(right) else (right, left)
    if len(small) <= 8 or min(len(left), len(right)) == 0:
        return _schoolbook(left, right)
    if any(value < 0 for value in left) or any(value < 0 for value in right):
        return _schoolbook(left, right)

    bits_left = max((value.bit_length() for value in left), default=0)
    bits_right = max((value.bit_length() for value in right), default=0)
    if bits_left == 0 or bits_right == 0:
        return [0] * (len(left) + len(right) - 1)
    slot_bits = bits_left + bits_right + len(small).bit_length() + 1
    slot = (slot_bits + 7) // 8

    packed_left = _pack(left, slot)
    packed_right = _pack(right, slot)
    return _unpack(packed_left * packed_right, slot, len(left) + len(right) - 1)


def _pack(poly: IntPoly, slot: int) -> int:
    buffer = bytearray(slot * len(poly))
    for index, value in enumerate(poly):
        buffer[index * slot : (index + 1) * slot] = value.to_bytes(slot, "little")
    return int.from_bytes(buffer, "little")


def _unpack(value: int, slot: int, count: int) -> IntPoly:
    buffer = value.to_bytes(slot * count + slot, "little")
    return [
        int.from_bytes(buffer[index * slot : (index + 1) * slot], "little")
        for index in range(count)
    ]


def coefficient_digest(coefficients: IntPoly) -> str:
    """sha256 of a canonical binary encoding of an integer coefficient list.

    Length-prefixed signed big-endian blobs.  Binary rather than decimal so
    the digest never touches CPython's configurable int-to-string digit limit.
    """

    hasher = hashlib.sha256()
    hasher.update(len(coefficients).to_bytes(8, "big"))
    for value in coefficients:
        blob = value.to_bytes(value.bit_length() // 8 + 2, "big", signed=True)
        hasher.update(len(blob).to_bytes(4, "big"))
        hasher.update(blob)
    return hasher.hexdigest()


def poly_eval(poly: IntPoly, point: Fraction) -> Fraction:
    accumulator = Fraction(0)
    for coefficient in reversed(poly):
        accumulator = accumulator * point + coefficient
    return accumulator


# --------------------------------------------------------------------------
# Reference Taylor-shift routes
# --------------------------------------------------------------------------


def taylor_shift_synthetic(poly, shift):
    """p(shift + w) by the classic O(n^2) Ruffini-Horner table, in place."""

    out = list(poly)
    size = len(out)
    for start in range(size - 1):
        for index in range(size - 2, start - 1, -1):
            out[index] += shift * out[index + 1]
    return out


def _shift_powers(shift, degree):
    """Coefficients of (shift + w)^degree, ascending."""

    row = [type(shift)(1)] if not isinstance(shift, int) else [1]
    for _ in range(degree):
        nxt = [0 * row[0]] * (len(row) + 1)
        for index, value in enumerate(row):
            nxt[index] += shift * value
            nxt[index + 1] += value
        row = nxt
    return row


def taylor_shift_divide_conquer(poly, shift, _cache=None):
    """p(shift + w) by splitting p = p0 + w^m p1.

    p(shift+w) = p0(shift+w) + (shift+w)^m p1(shift+w).  Recursion depth
    log2 n with one length-n product per level: O(M(n) log n).
    """

    if _cache is None:
        _cache = {}
    size = len(poly)
    if size <= 1:
        return list(poly)
    half = size // 2
    low = taylor_shift_divide_conquer(poly[:half], shift, _cache)
    high = taylor_shift_divide_conquer(poly[half:], shift, _cache)
    if half not in _cache:
        _cache[half] = _shift_powers(shift, half)
    if isinstance(shift, int):
        product = poly_mul(_cache[half], high)
        return poly_add(low, product)
    product = _generic_mul(_cache[half], high)
    return _generic_add(low, product)


def _generic_mul(left, right):
    result = [left[0] * 0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                if b:
                    result[i + j] += a * b
    return result


def _generic_add(left, right):
    size = max(len(left), len(right))
    zero = (left[0] if left else right[0]) * 0
    return [
        (left[i] if i < len(left) else zero) + (right[i] if i < len(right) else zero)
        for i in range(size)
    ]


def taylor_shift_convolution(poly, shift):
    """p(shift+w) as one convolution: b_k = sum_j a_j C(j,k) shift^(j-k).

    Integer coefficients only.  Uses u_j = a_j j!, v_i = shift^i * D / i! with
    D = (n-1)!, then b_k = (sum_j u_j v_(j-k)) / (D k!); both divisions are
    exact.
    """

    size = len(poly)
    if size <= 1:
        return list(poly)
    top = size - 1
    scale = factorial(top)
    left = [poly[j] * factorial(j) for j in range(size)]
    right = [shift**i * (scale // factorial(i)) for i in range(size)]
    left_reversed = left[::-1]
    product = poly_mul(left_reversed, right)
    out = []
    for k in range(size):
        raw = product[top - k]
        out.append(raw // (scale * factorial(k)))
    return out


# --------------------------------------------------------------------------
# the shift-free integer engine
# --------------------------------------------------------------------------


def delannoy_root_table(n_max: int, tau_base: int = 4) -> list[IntPoly]:
    """Return ``A_0(tau_base+v) .. A_(n_max)(tau_base+v)`` over Z.

    ``tau_base = 4`` gives the SHIFTED line ``y = 3 + v`` (the certificate
    variable); ``tau_base = 1`` gives the raw line ``y = v``.  All coefficients
    are nonnegative integers when ``tau_base >= 0``; ``deg = n // 2``.
    """

    if n_max < 0:
        raise ValueError("n_max must be nonnegative")
    table: list[IntPoly] = [[1], [1]]
    for n in range(1, max(n_max, 1)):
        if n % 2 == 0:
            table.append(poly_add(table[n], table[n - 1], n * n))
        else:
            table.append(poly_add(poly_mul([tau_base, 1], table[n]), table[n - 1], n * n))
    return table[: n_max + 1]


def shifted_delannoy_root_table(n_max: int) -> list[IntPoly]:
    """``Ahat_n(w) = A_n(4+w)``: the certificate-variable root table."""

    return delannoy_root_table(n_max, 4)


def delannoy_square(n: int, table: list[IntPoly] | None = None, tau_base: int = 4) -> IntPoly:
    """``(n!)^2 Z_n(tau_base - 1 + v)`` as nonnegative integers."""

    root = (table or delannoy_root_table(n, tau_base))[n]
    square = poly_mul(root, root)
    if n % 2:
        square = poly_mul([tau_base, 1], square)
    return square


def shifted_delannoy_square(n: int, table: list[IntPoly] | None = None) -> IntPoly:
    """Return ``S_n(w) = (n!)^2 Z_n(3+w)`` as nonnegative integers."""

    return delannoy_square(n, table, 4)


def delannoy_u_table(n_max: int, t_base: int = 2) -> list[IntPoly]:
    """Return ``Uhat_0..Uhat_(n_max)`` with ``Uhat_n(v) = U_n(t_base+v)``.

    ``U_n := n! T(x,n)`` and ``t = 2x+1``, so ``U_{n+1} = t U_n + n^2 U_{n-1}``
    with ``U_0 = 1``, ``U_1 = t``.  ``t_base = 2`` puts the origin at the edge
    ``x = 1/2``: ``v >= 0`` is exactly ``x >= 1/2``.  Every coefficient is a
    strictly positive integer and ``Uhat_n`` is monic of degree ``n``.
    """

    if n_max < 0:
        raise ValueError("n_max must be nonnegative")
    table: list[IntPoly] = [[1], [t_base, 1]]
    for n in range(1, max(n_max, 1)):
        table.append(poly_add(poly_mul([t_base, 1], table[n]), table[n - 1], n * n))
    return table[: n_max + 1]


def linear_cone_sides(
    a: int, b: int, c: int, d: int, table: list[IntPoly] | None = None
) -> tuple[IntPoly, IntPoly]:
    """Return ``(L, R)`` with ``L - R = a!b!c!d! (T_a T_b - T_c T_d)`` at t=2+v.

    Both sides have strictly positive integer coefficients.
    """

    root = table or delannoy_u_table(max(a, b, c, d))
    left = poly_scale(poly_mul(root[a], root[b]), factorial(c) * factorial(d))
    right = poly_scale(poly_mul(root[c], root[d]), factorial(a) * factorial(b))
    return left, right


def linear_cone_polynomial(
    a: int, b: int, c: int, d: int, table: list[IntPoly] | None = None
) -> IntPoly:
    """``D(v) = a!b!c!d! (T(x,a)T(x,b) - T(x,c)T(x,d))`` with ``x = (1+v)/2``.

    Degree ``a+b``.  ``D`` nonnegative coefficientwise with ``D(0) > 0`` is a
    certificate for the four-corner comparison on the whole half-line,
    LINEAR in T where the
    shifted cone is quadratic.  The two are related by
    ``(a!b!c!d!)^2 G(3+w)|_{w = v^2+4v} = D(v) * Sigma(v)`` with
    ``Sigma = L + R`` manifestly nonnegative.
    """

    left, right = linear_cone_sides(a, b, c, d, table)
    return poly_sub(left, right)


def cone_margin(left: IntPoly, right: IntPoly) -> tuple[Fraction, int]:
    """Exact ``min_j L_j / R_j`` and its argmin; slots with ``R_j = 0`` skip.

    The cone holds exactly when this margin is ``>= 1``.  It is the same
    normalized distance from the coefficient boundary.
    """

    best: Fraction | None = None
    argmin = -1
    for index, denominator in enumerate(right):
        if denominator == 0:
            continue
        numerator = left[index] if index < len(left) else 0
        ratio = Fraction(numerator, denominator)
        if best is None or ratio < best:
            best, argmin = ratio, index
    if best is None:
        raise ValueError("right side is identically zero")
    return best, argmin


def squared_cone_sides(
    a: int, b: int, c: int, d: int, table: list[IntPoly] | None = None
) -> tuple[IntPoly, IntPoly]:
    """Return ``(L, R)`` with ``L - R = (a!b!c!d!)^2 G(3+w)``."""

    root = table or shifted_delannoy_root_table(max(a, b, c, d))
    left_root = poly_mul(root[a], root[b])
    right_root = poly_mul(root[c], root[d])
    left = poly_mul(left_root, left_root)
    right = poly_mul(right_root, right_root)
    for _ in range((a % 2) + (b % 2)):
        left = poly_mul([4, 1], left)
    for _ in range((c % 2) + (d % 2)):
        right = poly_mul([4, 1], right)
    left = poly_scale(left, (factorial(c) * factorial(d)) ** 2)
    right = poly_scale(right, (factorial(a) * factorial(b)) ** 2)
    return left, right


def cone_polynomial(a: int, b: int, c: int, d: int, table: list[IntPoly] | None = None) -> IntPoly:
    """Return ``(a! b! c! d!)^2 G(3+w)`` as an exact integer polynomial."""

    left, right = squared_cone_sides(a, b, c, d, table)
    return poly_sub(left, right)


SQUARED = "squared"
LINEAR = "linear"


def cone_sides(
    a: int, b: int, c: int, d: int, route: str, table: list[IntPoly] | None = None
) -> tuple[IntPoly, IntPoly]:
    if route == LINEAR:
        return linear_cone_sides(a, b, c, d, table)
    if route == SQUARED:
        return squared_cone_sides(a, b, c, d, table)
    raise ValueError("route must be 'linear' or 'squared'")


def cone_table(n_max: int, route: str) -> list[IntPoly]:
    if route == LINEAR:
        return delannoy_u_table(n_max)
    if route == SQUARED:
        return shifted_delannoy_root_table(n_max)
    raise ValueError("route must be 'linear' or 'squared'")


# --------------------------------------------------------------------------
# the naive reference route (Fractions, e_k table, explicit shift)
# --------------------------------------------------------------------------


def green_tails(n: int) -> tuple[Fraction, ...]:
    if n <= 0:
        return ()
    tails = [Fraction(0)] * n
    tails[n - 1] = Fraction(1, n)
    if n >= 2:
        tails[n - 2] = Fraction(1, n * (n - 1))
    for index in range(n - 3, -1, -1):
        tails[index] = Fraction(1, (index + 1) * (index + 2)) + tails[index + 2]
    return tuple(tails)


def _block_elementary(tails: tuple[Fraction, ...]) -> list[Fraction]:
    limit = len(tails)
    sum_endpoints = [Fraction(0)] * (limit + 1)
    sum_weighted = [Fraction(0)] * (limit + 1)
    for position, tail in enumerate(tails):
        row = [Fraction(0)] * (limit + 1)
        available = min(limit, position + 1)
        if available:
            row[1] = Fraction(1)
        for size in range(2, available + 1):
            row[size] = sum_weighted[size - 1] - tail * sum_endpoints[size - 1]
        for size in range(1, available + 1):
            sum_endpoints[size] += row[size]
            sum_weighted[size] += row[size] * tail
    return [Fraction(1), *sum_weighted[1:]]


def elementary_symmetric_table(n: int) -> list[Fraction]:
    """Return ``e_0(B_n)..e_n(B_n)``, i.e. the ``y``-coefficients of Z_n."""

    if n <= 0:
        return [Fraction(1)]
    tails = green_tails(n)
    even = _block_elementary(tuple(tails[i] for i in range(0, n, 2)))
    odd = _block_elementary(tuple(tails[i] for i in range(1, n, 2)))
    out = [Fraction(0)] * (n + 1)
    for i, left in enumerate(even):
        if left:
            for j, right in enumerate(odd):
                if right and i + j <= n:
                    out[i + j] += left * right
    return out


def cone_polynomial_naive(a: int, b: int, c: int, d: int) -> list[Fraction]:
    """Same object as ``cone_polynomial`` up to the positive integer scale.

    Builds the Fraction ``e_k`` tables, multiplies, subtracts, then performs
    the Taylor shift by 3.  It is kept as an independent reference route.
    """

    z = {n: elementary_symmetric_table(n) for n in (a, b, c, d)}
    left = _generic_mul(z[a], z[b])
    right = _generic_mul(z[c], z[d])
    difference = _generic_add(left, [-value for value in right])
    return taylor_shift_synthetic(difference, Fraction(3))


# --------------------------------------------------------------------------
# exact Sturm escalation on [0, inf)
# --------------------------------------------------------------------------


def _trim(poly: IntPoly) -> IntPoly:
    out = list(poly)
    while out and out[-1] == 0:
        out.pop()
    return out


def _content(poly: IntPoly) -> int:
    from math import gcd

    value = 0
    for coefficient in poly:
        value = gcd(value, abs(coefficient))
    return value or 1


def _primitive(poly: IntPoly) -> IntPoly:
    content = _content(poly)
    return [coefficient // content for coefficient in poly]


def _pseudo_remainder(left: IntPoly, right: IntPoly) -> IntPoly:
    """Integer pseudo-remainder of two ascending-order polynomials."""

    left = _trim(left)
    right = _trim(right)
    if not right:
        raise ZeroDivisionError("pseudo-remainder by the zero polynomial")
    lead = right[-1]
    degree_right = len(right) - 1
    remainder = list(left)
    while len(remainder) - 1 >= degree_right and _trim(remainder):
        shift = len(remainder) - 1 - degree_right
        factor = remainder[-1]
        remainder = [coefficient * lead for coefficient in remainder]
        for index, coefficient in enumerate(right):
            remainder[index + shift] -= factor * coefficient
        remainder = _trim(remainder)
        if not remainder:
            break
    return remainder


def _poly_gcd(left: IntPoly, right: IntPoly) -> IntPoly:
    left, right = _trim(left), _trim(right)
    while right:
        left, right = right, _primitive(_pseudo_remainder(left, right))
    return _primitive(left) if left else [1]


def _exact_divide(poly: IntPoly, divisor: IntPoly) -> IntPoly:
    """Exact division over Q, returned in primitive integer form."""

    from fractions import Fraction as Q

    numerator = [Q(value) for value in poly]
    den = [Q(value) for value in divisor]
    quotient = [Q(0)] * (len(numerator) - len(den) + 1)
    work = list(numerator)
    for step in range(len(quotient) - 1, -1, -1):
        coefficient = work[step + len(den) - 1] / den[-1]
        quotient[step] = coefficient
        if coefficient:
            for index, value in enumerate(den):
                work[step + index] -= coefficient * value
    lcm = 1
    for value in quotient:
        lcm = lcm * value.denominator // __import__("math").gcd(lcm, value.denominator)
    return _primitive([int(value * lcm) for value in quotient])


def sturm_positive_root_count(poly: IntPoly) -> int:
    """Count distinct real roots of ``poly`` in ``(0, inf)`` exactly."""

    poly = _trim(poly)
    if len(poly) <= 1:
        raise ValueError("constant polynomial has no Sturm chain")
    derivative = _trim([index * poly[index] for index in range(1, len(poly))])
    common = _poly_gcd(poly, derivative)
    squarefree = poly if len(common) <= 1 else _exact_divide(poly, common)
    squarefree = _primitive(_trim(squarefree))
    chain = [squarefree, _trim([i * squarefree[i] for i in range(1, len(squarefree))])]
    while len(_trim(chain[-1])) > 1:
        remainder = _pseudo_remainder(chain[-2], chain[-1])
        if not remainder:
            break
        chain.append(_primitive([-value for value in remainder]))

    def sign_changes(values: list[int]) -> int:
        filtered = [value for value in values if value]
        return sum(
            1
            for index in range(1, len(filtered))
            if (filtered[index] > 0) != (filtered[index - 1] > 0)
        )

    at_zero = [entry[0] if entry else 0 for entry in chain]
    at_infinity = [entry[-1] if entry else 0 for entry in chain]
    return sign_changes(at_zero) - sign_changes(at_infinity)


# --------------------------------------------------------------------------
# the certifier
# --------------------------------------------------------------------------

CERTIFIED = "CERTIFIED"
CERTIFIED_STURM = "CERTIFIED_STURM"
REFUTED = "REFUTED"
INCONCLUSIVE = "INCONCLUSIVE_CONE"


@dataclass(frozen=True)
class ConeCertificate:
    quadruple: tuple[int, int, int, int]
    route: str
    status: str
    degree: int
    constant_term_positive: bool
    negative_indices: tuple[int, ...]
    coefficient_sha256: str
    margin: Fraction
    margin_argmin: int
    witness_point: Fraction | None
    witness_value: Fraction | None
    sturm_roots: int | None
    seconds: float

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "algorithm": "delannoy_cone_certifier",
            "route": self.route,
            "quadruple": list(self.quadruple),
            "status": self.status,
            "degree": self.degree,
            "constant_term_positive": self.constant_term_positive,
            "coefficient_sha256": self.coefficient_sha256,
            "margin": "%d/%d" % (self.margin.numerator, self.margin.denominator),
            "margin_argmin_j": self.margin_argmin,
            "margin_ge_1": self.margin >= 1,
            "seconds": round(self.seconds, 6),
        }
        if self.negative_indices:
            payload["negative_coefficient_indices"] = list(self.negative_indices)
        if self.witness_point is not None:
            coordinate = "v" if self.route == LINEAR else "w"
            payload[f"witness_{coordinate}"] = str(self.witness_point)
            payload["witness_value_sign"] = (
                0 if self.witness_value == 0 else (1 if self.witness_value > 0 else -1)
            )
        if self.sturm_roots is not None:
            payload["sturm_roots_in_open_halfline"] = self.sturm_roots
        return payload


def validate_quadruple(a: int, b: int, c: int, d: int) -> None:
    for name, value in (("a", a), ("b", b), ("c", c), ("d", d)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be at least 1")
    if a * b != c * d:
        raise ValueError(f"equal-product condition failed: {a}*{b} != {c}*{d}")
    if not (a > c >= d > b):
        raise ValueError(f"ordering a > c >= d > b failed for {(a, b, c, d)}")


_WITNESS_POINTS = (
    Fraction(0),
    Fraction(1, 1000),
    Fraction(1, 10),
    Fraction(1, 2),
    Fraction(1),
    Fraction(2),
    Fraction(5),
    Fraction(20),
    Fraction(100),
    Fraction(10000),
)


def decide_coefficients(
    coefficients: IntPoly, escalate: bool = False
) -> tuple[str, tuple[int, ...], Fraction | None, Fraction | None, int | None]:
    """Apply the three-outcome contract to one exact coefficient list.

    Returns ``(status, negative_indices, witness_point, witness_value,
    sturm_roots)``.  Separated from the polynomial construction so the decision
    rule itself is unit-testable on hand-built inputs.
    """

    coefficients = _trim(coefficients)
    negative = tuple(index for index, value in enumerate(coefficients) if value < 0)
    constant_positive = bool(coefficients) and coefficients[0] > 0
    if not negative and constant_positive:
        return CERTIFIED, negative, None, None, None
    for point in _WITNESS_POINTS:
        value = poly_eval(coefficients, point)
        if value <= 0:
            return REFUTED, negative, point, value, None
    if not escalate:
        return INCONCLUSIVE, negative, None, None, None
    roots = sturm_positive_root_count(coefficients)
    if roots == 0 and constant_positive:
        return CERTIFIED_STURM, negative, None, None, roots
    return INCONCLUSIVE, negative, None, None, roots


def certify_cone(
    a: int,
    b: int,
    c: int,
    d: int,
    table: list[IntPoly] | None = None,
    escalate: bool = False,
    strict: bool = True,
    route: str = LINEAR,
) -> ConeCertificate:
    """Decide the cone for one four-corner quadruple, exactly.

    ``route='linear'`` (default) certifies ``D(v)``, degree ``a+b``.
    ``route='squared'`` certifies ``(a!b!c!d!)^2 G(3+w)``, degree ``2(a+b)``,
    the squared partition-polynomial route.  Either nonnegative coefficient
    list with a positive constant term proves the comparison on the
    whole half-line for that quadruple.

    ``strict=False`` drops the ``a > c >= d > b`` ordering guard so the same
    machinery can be pointed at a comparison known to be false; the equal
    product ``ab = cd`` is always required.
    """

    if strict:
        validate_quadruple(a, b, c, d)
    elif a * b != c * d:
        raise ValueError(f"equal-product condition failed: {a}*{b} != {c}*{d}")
    started = time.perf_counter()
    left, right = cone_sides(a, b, c, d, route, table)
    coefficients = _trim(poly_sub(left, right))
    digest = coefficient_digest(coefficients)
    constant_positive = bool(coefficients) and coefficients[0] > 0
    margin, argmin = cone_margin(left, right)
    status, negative, witness_point, witness_value, sturm_roots = decide_coefficients(
        coefficients, escalate
    )

    return ConeCertificate(
        quadruple=(a, b, c, d),
        route=route,
        status=status,
        degree=len(coefficients) - 1,
        constant_term_positive=constant_positive,
        negative_indices=negative,
        coefficient_sha256=digest,
        margin=margin,
        margin_argmin=argmin,
        witness_point=witness_point,
        witness_value=witness_value,
        sturm_roots=sturm_roots,
        seconds=time.perf_counter() - started,
    )


def _is_square(value: int) -> int | None:
    if value < 0:
        return None
    root = math.isqrt(value)
    return root if root * root == value else None


def gap_quadruples(n_max: int, gap: int) -> list[tuple[int, int, int, int]]:
    """Four-corner quadruples with ``(a+b) - (c+d) == gap``, ``a <= n_max``.

    For fixed product ``ab = cd``, the pair sum increases with the spread.
    Both built-in one-parameter families have gap 1.  This function enumerates
    the whole requested gap class rather than either one family.
    """

    if gap < 1:
        raise ValueError("gap must be at least 1")
    out = []
    for a in range(2, n_max + 1):
        for b in range(1, a):
            total = a + b - gap
            product = a * b
            root = _is_square(total * total - 4 * product)
            if root is None or (total + root) % 2:
                continue
            c = (total + root) // 2
            d = (total - root) // 2
            if a > c >= d > b:
                out.append((a, b, c, d))
    return out


def four_corner_quadruples(n_max: int) -> list[tuple[int, int, int, int]]:
    """Every ``(a,b,c,d)`` with ``ab=cd``, ``a>c>=d>b>=1``, ``a<=n_max``."""

    out = []
    for a in range(2, n_max + 1):
        for b in range(1, a):
            product = a * b
            for c in range(b + 1, a):
                if product % c:
                    continue
                d = product // c
                if c >= d > b:
                    out.append((a, b, c, d))
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact Delannoy four-corner cone certifier on x >= 1/2."
    )
    parser.add_argument(
        "--route",
        choices=(LINEAR, SQUARED, "both"),
        default=LINEAR,
        help="linear = D(v) (default); squared = (a!b!c!d!)^2 G(3+w)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("certify", help="certify one quadruple")
    one.add_argument("--a", required=True, type=int)
    one.add_argument("--b", required=True, type=int)
    one.add_argument("--c", required=True, type=int)
    one.add_argument("--d", required=True, type=int)
    one.add_argument("--escalate", action="store_true")
    one.add_argument("--coefficients", action="store_true")
    one.add_argument(
        "--allow-any-order",
        action="store_true",
        help="drop the a>c>=d>b guard; ab=cd is still required",
    )

    sweep = commands.add_parser("sweep", help="certify every quadruple to n_max")
    sweep.add_argument("--n-max", required=True, type=int)
    sweep.add_argument("--escalate", action="store_true")

    family = commands.add_parser("family", help="certify a near-extremal family")
    family.add_argument(
        "--shape",
        required=True,
        choices=("A", "B"),
        help="A = (4k+2, 2k, 4k, 2k+1); B = (4k, 2k-1, 4k-2, 2k)",
    )
    family.add_argument("--k-max", required=True, type=int)

    args = parser.parse_args()
    routes = (LINEAR, SQUARED) if args.route == "both" else (args.route,)

    if args.command == "certify":
        payloads = []
        for route in routes:
            certificate = certify_cone(
                args.a,
                args.b,
                args.c,
                args.d,
                escalate=args.escalate,
                strict=not args.allow_any_order,
                route=route,
            )
            payload = certificate.to_json()
            if args.coefficients:
                left, right = cone_sides(args.a, args.b, args.c, args.d, route)
                payload["coefficients"] = [str(value) for value in _trim(poly_sub(left, right))]
            payloads.append(payload)
        print(json.dumps(payloads[0] if len(payloads) == 1 else payloads, sort_keys=True))
        raise SystemExit(0 if all(p["status"].startswith("CERTIFIED") for p in payloads) else 1)

    if args.command == "sweep":
        quadruples = four_corner_quadruples(args.n_max)
        report = []
        failures = []
        for route in routes:
            table = cone_table(args.n_max, route)
            counts: dict[str, int] = {}
            started = time.perf_counter()
            for quad in quadruples:
                certificate = certify_cone(*quad, table=table, escalate=args.escalate, route=route)
                counts[certificate.status] = counts.get(certificate.status, 0) + 1
                if not certificate.status.startswith("CERTIFIED"):
                    failures.append(certificate.to_json())
            report.append(
                {
                    "route": route,
                    "status_counts": counts,
                    "seconds": round(time.perf_counter() - started, 3),
                }
            )
        print(
            json.dumps(
                {
                    "algorithm": "delannoy_cone_sweep",
                    "n_max": args.n_max,
                    "quadruples": len(quadruples),
                    "routes": report,
                    "non_certified": failures,
                },
                sort_keys=True,
            )
        )
        raise SystemExit(0 if not failures else 1)

    shapes = []
    for k in range(1, args.k_max + 1):
        if args.shape == "A":
            quad = (4 * k + 2, 2 * k, 4 * k, 2 * k + 1)
        else:
            quad = (4 * k, 2 * k - 1, 4 * k - 2, 2 * k)
        try:
            validate_quadruple(*quad)
        except ValueError:
            continue
        shapes.append(quad)
    rows = []
    bad = 0
    for route in routes:
        table = cone_table(max(max(q) for q in shapes), route)
        for quad in shapes:
            certificate = certify_cone(*quad, table=table, route=route)
            rows.append(certificate.to_json())
            if not certificate.status.startswith("CERTIFIED"):
                bad += 1
    print(
        json.dumps(
            {
                "algorithm": "delannoy_cone_family",
                "shape": args.shape,
                "members": len(rows),
                "non_certified": bad,
                "rows": rows,
            },
            sort_keys=True,
        )
    )
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
