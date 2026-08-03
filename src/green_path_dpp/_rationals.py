"""Rational input handling and argument guards."""

from __future__ import annotations

from fractions import Fraction
from typing import Protocol

RationalInput = int | str | Fraction


Matrix = tuple[tuple[Fraction, ...], ...]


class IntegerRng(Protocol):
    """The part of random.Random used by the exact sampler."""

    def randrange(self, stop: int, /) -> int: ...


def as_fraction(value: RationalInput) -> Fraction:
    """Convert an integer, fraction, or rational string without using floats."""

    if isinstance(value, bool):
        raise TypeError("boolean values are not rational parameters")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, str)):
        return Fraction(value)
    raise TypeError("use int, Fraction, or a rational/decimal string")


def fraction_text(value: Fraction) -> str:
    """Return a stable JSON-friendly representation."""

    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _require_dimension(n: int) -> None:
    """Reject a non-integer, boolean, or negative dimension."""

    if isinstance(n, bool):
        raise TypeError("boolean values are not dimensions")
    if not isinstance(n, int):
        raise TypeError("n must be an integer")
    if n < 0:
        raise ValueError("n must be nonnegative")


def _require_nonnegative(value: Fraction, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
