"""The Delannoy function, its Green matrix, and its tridiagonal inverse."""

from __future__ import annotations

from fractions import Fraction
from typing import Sequence

from ._rationals import (
    Matrix,
    RationalInput,
    _require_dimension,
    _require_nonnegative,
    as_fraction,
)


def delannoy_t(x: RationalInput, n: int) -> Fraction:
    """Evaluate T(x,n) exactly from its defining three-term recurrence."""

    x_value = as_fraction(x)
    _require_nonnegative(x_value, "x")
    _require_dimension(n)
    t = 2 * x_value + 1
    if n == 0:
        return Fraction(1)
    previous = Fraction(1)
    current = t
    for index in range(1, n):
        following = (t * current + index * previous) / (index + 1)
        previous, current = current, following
    return current


def green_tails(n: int) -> tuple[Fraction, ...]:
    """Return s_j^(n), the diagonal Green-kernel tails, in O(n) rational operations."""

    _require_dimension(n)
    if n == 0:
        return ()
    tails = [Fraction(0) for _ in range(n)]
    tails[n - 1] = Fraction(1, n)
    if n >= 2:
        tails[n - 2] = Fraction(1, n * (n - 1))
    for index in range(n - 3, -1, -1):
        tails[index] = Fraction(1, (index + 1) * (index + 2)) + tails[index + 2]
    return tuple(tails)


def green_matrix(n: int) -> Matrix:
    """Construct the Delannoy parity Green matrix ``B_n`` explicitly."""

    tails = green_tails(n)
    return tuple(
        tuple(
            tails[max(row, column)] if row % 2 == column % 2 else Fraction(0) for column in range(n)
        )
        for row in range(n)
    )


def green_laplacian(n: int, parity: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(d, e)``, the inverse of one parity block of ``B_n``, as integers.

    ``B_n`` restricted to a parity block is a min kernel ``s[max(i,j)]``, so its
    inverse is tridiagonal.  For this particular tail sequence the inverse is
    also *integral*: with nodes ``j = parity, parity+2, ...`` the conductance
    between consecutive nodes ``j`` and ``j+2`` is ``c_j = (j+1)(j+2)``,

        off-diagonal  = -c_j
        diagonal at j = c_{j-2} + c_j      (``c_{-2} = 0``)

    except at the block's last node, where the right-hand term is ``1/s_last``.
    Over both blocks ``det`` is exactly ``(n!)^2``.

    Carrying this instead of ``B`` is what keeps the cardinality recurrence in
    plain integers: the ``lcm(1..n)`` denominators of ``green_tails`` are an
    artefact of the ``B`` representation, not of the problem.
    """

    _require_dimension(n)
    if isinstance(parity, bool) or parity not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    nodes = [j for j in range(n) if j % 2 == parity]
    if not nodes:
        return (), ()
    off = tuple((j + 1) * (j + 2) for j in nodes[:-1])
    diag = []
    for position, node in enumerate(nodes):
        left = 0 if position == 0 else (nodes[position - 1] + 1) * (nodes[position - 1] + 2)
        if position == len(nodes) - 1:
            right = n if node == n - 1 else (node + 1) * (node + 2)
        else:
            right = (node + 1) * (node + 2)
        diag.append(left + right)
    return tuple(diag), off


def _continuant_coefficients(diag: Sequence[int], off: Sequence[int], limit: int) -> list[int]:
    """Coefficients of ``det(Q + y I)`` in ``y``, truncated at ``limit``.

    ``D_i = (d_i + y) D_{i-1} - e_{i-1}^2 D_{i-2}`` with integer arithmetic only.
    """

    previous: list[int] = [0]
    current: list[int] = [1]
    for index in range(len(diag)):
        nxt = [diag[index] * c for c in current] + [0]
        for power, c in enumerate(current):
            nxt[power + 1] += c
        if index:
            square = off[index - 1] * off[index - 1]
            for power, c in enumerate(previous):
                nxt[power] -= square * c
        if len(nxt) > limit + 1:
            nxt = nxt[: limit + 1]
        previous, current = current, nxt
    return current


def _solve(matrix: Matrix, right: Sequence[Fraction]) -> tuple[Fraction, ...]:
    size = len(matrix)
    if size == 0:
        return ()
    rows = [list(matrix[index]) + [right[index]] for index in range(size)]
    for column in range(size):
        pivot = next((row for row in range(column, size) if rows[row][column]), None)
        if pivot is None:
            raise ValueError("singular matrix")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [value / scale for value in rows[column]]
        for row in range(size):
            if row == column:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [
                    left - factor * right_value
                    for left, right_value in zip(rows[row], rows[column])
                ]
    return tuple(rows[index][-1] for index in range(size))


def resolvent_remainder(block: Matrix, y: RationalInput) -> Fraction:
    """Compute 1^T(I+yB)^-1 1 exactly for an audit or a seed."""

    y_value = as_fraction(y)
    _require_nonnegative(y_value, "y")
    size = len(block)
    system = tuple(
        tuple((Fraction(row == column) + y_value * block[row][column]) for column in range(size))
        for row in range(size)
    )
    solution = _solve(system, [Fraction(1)] * size)
    return sum(solution, Fraction(0))


def effective_resistance(block: Matrix, left: int, right: int | None = None) -> Fraction:
    """Effective resistance between two nodes, or from one node to ground."""

    if right is None:
        return block[left][left]
    return block[left][left] + block[right][right] - 2 * block[left][right]
