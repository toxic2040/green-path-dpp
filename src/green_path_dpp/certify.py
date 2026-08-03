"""Certified evaluation and two-sided rational enclosures for Delannoy T."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ._rationals import RationalInput, _require_dimension, _require_nonnegative, as_fraction
from .kernel import delannoy_t


@dataclass(frozen=True)
class RatioCertificate:
    """One certified two-step ratio and its two resolvent remainders."""

    n: int
    q_plus: Fraction
    q_minus: Fraction
    next_q_plus: Fraction
    ratio: Fraction
    lower: Fraction
    upper: Fraction

    def assert_valid(self, y: Fraction) -> None:
        alpha = Fraction(1, (self.n + 1) * (self.n + 2))
        if self.q_plus + (1 + y) * self.q_minus != self.n:
            raise AssertionError("resolvent complement identity failed")
        expected_ratio = 1 + alpha * y * (1 + self.q_plus)
        if self.ratio != expected_ratio:
            raise AssertionError("ratio identity failed")
        expected_next = (1 + self.q_plus) / expected_ratio
        if self.next_q_plus != expected_next:
            raise AssertionError("Q-plus recurrence failed")
        if not self.lower <= self.ratio <= self.upper:
            raise AssertionError("ratio escaped its enclosure")
        if self.n >= 2 and y > 0:
            if not self.lower < self.ratio < self.upper:
                raise AssertionError("strict n>=2 enclosure failed")
        elif self.lower != self.ratio or self.upper != self.ratio:
            raise AssertionError("endpoint enclosure should be exact")


@dataclass(frozen=True)
class DelannoyCertificate:
    """Exact value plus independently checkable rational enclosure data."""

    x: Fraction
    n: int
    t: Fraction
    y: Fraction
    value: Fraction
    recurrence_value: Fraction
    coarse_lower: Fraction
    coarse_upper: Fraction
    ratios: tuple[RatioCertificate, ...]

    def assert_valid(self) -> None:
        if self.t != 2 * self.x + 1 or self.y != self.t * self.t - 1:
            raise AssertionError("parameter conversion failed")
        if self.value != self.recurrence_value:
            raise AssertionError("ratio and recurrence evaluations disagree")
        if not self.coarse_lower <= self.value <= self.coarse_upper:
            raise AssertionError("value escaped the product enclosure")
        for step in self.ratios:
            step.assert_valid(self.y)


def certify_delannoy(x: RationalInput, n: int) -> DelannoyCertificate:
    """Certify T(x,n) using one remainder and the exact complement law.

    For rational ``x`` every field is exact.  The value is built from the
    two-step ratio law and independently replayed by ``delannoy_t``.
    """

    x_value = as_fraction(x)
    _require_nonnegative(x_value, "x")
    _require_dimension(n)
    t = 2 * x_value + 1
    y = t * t - 1
    parity = n % 2
    value = Fraction(1) if parity == 0 else t
    lower_product = value
    upper_product = value
    q_plus = Fraction(0)
    steps: list[RatioCertificate] = []

    for index in range(parity, n, 2):
        alpha = Fraction(1, (index + 1) * (index + 2))
        ratio = 1 + alpha * y * (1 + q_plus)
        q_minus = Fraction(index - q_plus, 1 + y)
        next_q_plus = (1 + q_plus) / ratio
        lower = 1 + alpha * y
        upper = 1 + alpha * y * (1 + index // 2)
        step = RatioCertificate(
            n=index,
            q_plus=q_plus,
            q_minus=q_minus,
            next_q_plus=next_q_plus,
            ratio=ratio,
            lower=lower,
            upper=upper,
        )
        step.assert_valid(y)
        steps.append(step)
        value *= ratio
        lower_product *= lower
        upper_product *= upper
        q_plus = next_q_plus

    certificate = DelannoyCertificate(
        x=x_value,
        n=n,
        t=t,
        y=y,
        value=value,
        recurrence_value=delannoy_t(x_value, n),
        coarse_lower=lower_product,
        coarse_upper=upper_product,
        ratios=tuple(steps),
    )
    certificate.assert_valid()
    return certificate


@dataclass(frozen=True)
class IntervalCertificate:
    """Rational enclosure for T(x,n) when x is known only in an interval."""

    n: int
    x_lower: Fraction
    x_upper: Fraction
    lower: DelannoyCertificate
    upper: DelannoyCertificate

    def assert_valid(self) -> None:
        if self.x_lower > self.x_upper:
            raise AssertionError("reversed x interval")
        self.lower.assert_valid()
        self.upper.assert_valid()
        if self.lower.value > self.upper.value:
            raise AssertionError("monotonic endpoint enclosure failed")


def certified_delannoy_interval(
    x_lower: RationalInput, x_upper: RationalInput, n: int
) -> IntervalCertificate:
    """Return a rigorous rational interval for T(x,n), x in [lower, upper]."""

    low = as_fraction(x_lower)
    high = as_fraction(x_upper)
    _require_nonnegative(low, "x_lower")
    if high < low:
        raise ValueError("x_upper must be at least x_lower")
    result = IntervalCertificate(
        n=n,
        x_lower=low,
        x_upper=high,
        lower=certify_delannoy(low, n),
        upper=certify_delannoy(high, n),
    )
    result.assert_valid()
    return result
