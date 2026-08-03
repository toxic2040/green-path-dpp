"""The signed two-node Delannoy Green-kernel update with invariant auditing."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ._rationals import (
    Matrix,
    RationalInput,
    _require_dimension,
    _require_nonnegative,
    as_fraction,
)
from .dpp import _block_nodes, _submatrix
from .kernel import effective_resistance, green_matrix, resolvent_remainder


@dataclass(frozen=True)
class KernelBlock:
    nodes: tuple[int, ...]
    green: Matrix


@dataclass(frozen=True)
class IncrementalNetworkState:
    """Green blocks and resolvent state at one path dimension."""

    n: int
    y: Fraction
    plus: KernelBlock
    minus: KernelBlock
    q_plus: Fraction
    q_minus: Fraction

    def assert_invariant(self) -> None:
        if self.q_plus + (1 + self.y) * self.q_minus != self.n:
            raise AssertionError("network complement invariant failed")


@dataclass(frozen=True)
class NetworkUpdateAudit:
    n_before: int
    n_after: int
    direct_green_match: bool
    plus_old_resistances_preserved: bool
    minus_old_resistances_preserved: bool
    plus_ground_shift: Fraction
    minus_ground_shift: Fraction
    q_plus_direct_match: bool
    q_minus_direct_match: bool
    complement_before: Fraction
    complement_after: Fraction

    @property
    def passed(self) -> bool:
        return all(
            (
                self.direct_green_match,
                self.plus_old_resistances_preserved,
                self.minus_old_resistances_preserved,
                self.q_plus_direct_match,
                self.q_minus_direct_match,
                self.complement_before == 0,
                self.complement_after == 0,
            )
        )


def _direct_block(n: int, plus: bool) -> KernelBlock:
    parity = n % 2 if plus else 1 - n % 2
    nodes = _block_nodes(n, parity)
    return KernelBlock(nodes, _submatrix(green_matrix(n), nodes))


def seed_incremental_network(parity: int, y: RationalInput) -> IncrementalNetworkState:
    """Return the n=0 or n=1 seed for repeated two-node updates."""

    if isinstance(parity, bool) or parity not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    y_value = as_fraction(y)
    _require_nonnegative(y_value, "y")
    plus = _direct_block(parity, True)
    minus = _direct_block(parity, False)
    state = IncrementalNetworkState(
        n=parity,
        y=y_value,
        plus=plus,
        minus=minus,
        q_plus=resolvent_remainder(plus.green, y_value),
        q_minus=resolvent_remainder(minus.green, y_value),
    )
    state.assert_invariant()
    return state


def _append_plus(block: Matrix, alpha: Fraction) -> Matrix:
    size = len(block)
    return tuple(
        tuple(
            (block[row][column] + alpha) if row < size and column < size else alpha
            for column in range(size + 1)
        )
        for row in range(size + 1)
    )


def _append_minus(block: Matrix, alpha: Fraction, beta: Fraction) -> Matrix:
    size = len(block)
    return tuple(
        tuple(
            block[row][column] - alpha if row < size and column < size else beta
            for column in range(size + 1)
        )
        for row in range(size + 1)
    )


def _old_resistances_preserved(before: Matrix, after: Matrix) -> bool:
    return all(
        effective_resistance(before, left, right) == effective_resistance(after, left, right)
        for left in range(len(before))
        for right in range(len(before))
    )


def extend_incremental_network(
    state: IncrementalNetworkState,
) -> tuple[IncrementalNetworkState, NetworkUpdateAudit]:
    """Grow the grounded path by two nodes using the signed rank-one pair."""

    state.assert_invariant()
    n = state.n
    y = state.y
    alpha = Fraction(1, (n + 1) * (n + 2))
    beta = Fraction(1, n + 2)
    plus_green = _append_plus(state.plus.green, alpha)
    minus_green = _append_minus(state.minus.green, alpha, beta)
    plus = KernelBlock(state.plus.nodes + (n,), plus_green)
    minus = KernelBlock(state.minus.nodes + (n + 1,), minus_green)

    common_denominator = 1 + alpha * y * (1 + state.q_plus)
    q_plus = (1 + state.q_plus) / common_denominator
    negative_denominator = 1 + beta * y - alpha * y * (1 + y) * state.q_minus
    q_minus = (1 + (1 - Fraction(y, n + 1)) * state.q_minus) / negative_denominator
    following = IncrementalNetworkState(n + 2, y, plus, minus, q_plus, q_minus)
    following.assert_invariant()

    direct_plus = _direct_block(n + 2, True)
    direct_minus = _direct_block(n + 2, False)
    plus_shifts = {
        effective_resistance(plus_green, index) - effective_resistance(state.plus.green, index)
        for index in range(len(state.plus.green))
    }
    minus_shifts = {
        effective_resistance(minus_green, index) - effective_resistance(state.minus.green, index)
        for index in range(len(state.minus.green))
    }
    audit = NetworkUpdateAudit(
        n_before=n,
        n_after=n + 2,
        direct_green_match=plus == direct_plus and minus == direct_minus,
        plus_old_resistances_preserved=_old_resistances_preserved(state.plus.green, plus_green),
        minus_old_resistances_preserved=_old_resistances_preserved(state.minus.green, minus_green),
        plus_ground_shift=next(iter(plus_shifts), alpha),
        minus_ground_shift=next(iter(minus_shifts), -alpha),
        q_plus_direct_match=q_plus == resolvent_remainder(plus_green, y),
        q_minus_direct_match=q_minus == resolvent_remainder(minus_green, y),
        complement_before=state.q_plus + (1 + y) * state.q_minus - n,
        complement_after=q_plus + (1 + y) * q_minus - (n + 2),
    )
    if plus_shifts and plus_shifts != {alpha}:
        raise AssertionError("plus ground-resistance shift was not rank one")
    if minus_shifts and minus_shifts != {-alpha}:
        raise AssertionError("minus ground-resistance shift was not rank one")
    if not audit.passed:
        raise AssertionError("incremental network audit failed")
    return following, audit


def build_incremental_network(
    n: int, y: RationalInput
) -> tuple[IncrementalNetworkState, tuple[NetworkUpdateAudit, ...]]:
    """Build dimension n from its parity seed and retain every update audit."""

    _require_dimension(n)
    state = seed_incremental_network(n % 2, y)
    audits: list[NetworkUpdateAudit] = []
    while state.n < n:
        state, audit = extend_incremental_network(state)
        audits.append(audit)
    return state, tuple(audits)
