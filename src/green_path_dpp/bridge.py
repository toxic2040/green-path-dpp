"""Exact fixed-budget designs from the two-boundary path Green kernel."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from ._rationals import IntegerRng, Matrix, RationalInput, _require_dimension, as_fraction
from .dpp import _choose_weighted, _require_fixed_size


def _validated_bridge_grid(
    times: Iterable[RationalInput], horizon: RationalInput
) -> tuple[tuple[Fraction, ...], Fraction]:
    points = tuple(as_fraction(time) for time in times)
    endpoint = as_fraction(horizon)
    if endpoint <= 0:
        raise ValueError("horizon must be positive")
    if any(time <= 0 or time >= endpoint for time in points):
        raise ValueError("checkpoint times must lie strictly between zero and horizon")
    if any(left >= right for left, right in zip(points, points[1:])):
        raise ValueError("checkpoint times must be strictly increasing")
    return points, endpoint


def bridge_kernel(times: Iterable[RationalInput], horizon: RationalInput) -> Matrix:
    """Return the Brownian-bridge Green matrix on an ordered rational grid.

    For ``0 < t_i < T``, the entries are

    ``G[i,j] = min(t_i,t_j) - t_i*t_j/T``.
    """

    points, endpoint = _validated_bridge_grid(times, horizon)
    return tuple(
        tuple(min(left, right) - left * right / endpoint for right in points) for left in points
    )


def _validated_subset(subset: Iterable[int], size: int) -> tuple[int, ...]:
    selected_unsorted = tuple(subset)
    if any(isinstance(index, bool) or not isinstance(index, int) for index in selected_unsorted):
        raise TypeError("subset checkpoints must be integers")
    selected = tuple(sorted(selected_unsorted))
    if len(set(selected)) != len(selected):
        raise ValueError("subset contains duplicate checkpoints")
    if any(index < 0 or index >= size for index in selected):
        raise ValueError(f"subset checkpoint outside 0..{size - 1}")
    return selected


def _bridge_gaps(
    points: tuple[Fraction, ...], endpoint: Fraction, subset: tuple[int, ...]
) -> tuple[Fraction, ...]:
    selected_times = tuple(points[index] for index in subset)
    boundaries = (Fraction(0), *selected_times, endpoint)
    return tuple(right - left for left, right in zip(boundaries, boundaries[1:]))


def bridge_subset_weight(
    times: Iterable[RationalInput],
    horizon: RationalInput,
    subset: Iterable[int],
) -> Fraction:
    """Return ``det(G[S])`` as the gap product divided by the horizon."""

    points, endpoint = _validated_bridge_grid(times, horizon)
    selected = _validated_subset(subset, len(points))
    return math.prod(_bridge_gaps(points, endpoint, selected), start=Fraction(1)) / endpoint


@dataclass(frozen=True)
class BridgeKDppPlan:
    """Reusable exact size-``k`` plan for an ordered two-boundary Green kernel."""

    times: tuple[Fraction, ...]
    horizon: Fraction
    k: int
    endpoint_coefficients: tuple[tuple[Fraction, ...], ...]
    partition: Fraction


@dataclass(frozen=True)
class BridgeKDppSample:
    """A fixed-budget bridge design with its exact determinantal probability."""

    n: int
    k: int
    subset: tuple[int, ...]
    checkpoints: tuple[Fraction, ...]
    gaps: tuple[Fraction, ...]
    weight: Fraction
    partition: Fraction
    probability: Fraction


@dataclass(frozen=True)
class RegularBridgeGapMoments:
    """Exact marginal gap moments for regular-grid bridge and uniform designs."""

    n: int
    k: int
    mean: Fraction
    variance: Fraction
    uniform_variance: Fraction
    variance_reduction: Fraction


def prepare_bridge_k_dpp(
    times: Iterable[RationalInput], horizon: RationalInput, k: int
) -> BridgeKDppPlan:
    """Prepare an exact size-``k`` bridge sampler in ``O(nk)`` operations."""

    points, endpoint = _validated_bridge_grid(times, horizon)
    _require_fixed_size(k, len(points))
    totals = [Fraction(0)] * (k + 1)
    weighted_totals = [Fraction(0)] * (k + 1)
    rows: list[tuple[Fraction, ...]] = []

    for position, time in enumerate(points):
        row = [Fraction(0)] * (k + 1)
        available = min(k, position + 1)
        if available:
            row[1] = time
        for cardinality in range(2, available + 1):
            row[cardinality] = time * totals[cardinality - 1] - weighted_totals[cardinality - 1]
        for cardinality in range(1, available + 1):
            totals[cardinality] += row[cardinality]
            weighted_totals[cardinality] += time * row[cardinality]
        rows.append(tuple(row))

    if k == 0:
        partition = Fraction(1)
    else:
        partition = sum(
            (row[k] * (endpoint - time) / endpoint for row, time in zip(rows, points)),
            Fraction(0),
        )
    return BridgeKDppPlan(points, endpoint, k, tuple(rows), partition)


def sample_prepared_bridge_k_dpp(
    plan: BridgeKDppPlan, rng: IntegerRng | None = None
) -> BridgeKDppSample:
    """Draw from a prepared bridge plan in one backward path scan."""

    source = rng if rng is not None else random.SystemRandom()
    if plan.k == 0:
        selected: tuple[int, ...] = ()
    else:
        last = _choose_weighted(
            (
                (
                    index,
                    plan.endpoint_coefficients[index][plan.k]
                    * (plan.horizon - plan.times[index])
                    / plan.horizon,
                )
                for index in range(len(plan.times) - 1, -1, -1)
            ),
            plan.partition,
            source,
        )
        chosen = [last]
        current = last
        remaining = plan.k
        while remaining > 1:
            predecessor = _choose_weighted(
                (
                    (
                        index,
                        plan.endpoint_coefficients[index][remaining - 1]
                        * (plan.times[current] - plan.times[index]),
                    )
                    for index in range(current - 1, -1, -1)
                ),
                plan.endpoint_coefficients[current][remaining],
                source,
            )
            chosen.append(predecessor)
            current = predecessor
            remaining -= 1
        selected = tuple(reversed(chosen))

    gaps = _bridge_gaps(plan.times, plan.horizon, selected)
    weight = math.prod(gaps, start=Fraction(1)) / plan.horizon
    return BridgeKDppSample(
        n=len(plan.times),
        k=plan.k,
        subset=selected,
        checkpoints=tuple(plan.times[index] for index in selected),
        gaps=gaps,
        weight=weight,
        partition=plan.partition,
        probability=weight / plan.partition,
    )


def sample_bridge_k_dpp(
    times: Iterable[RationalInput],
    horizon: RationalInput,
    k: int,
    rng: IntegerRng | None = None,
) -> BridgeKDppSample:
    """Prepare and draw one exact fixed-budget design on an ordered grid."""

    return sample_prepared_bridge_k_dpp(prepare_bridge_k_dpp(times, horizon, k), rng)


def bridge_k_inclusion_probabilities(
    times: Iterable[RationalInput], horizon: RationalInput, k: int
) -> tuple[Fraction, ...]:
    """Return every fixed-budget inclusion probability in ``O(nk)`` operations."""

    plan = prepare_bridge_k_dpp(times, horizon, k)
    size = len(plan.times)
    if k == 0:
        return (Fraction(0),) * size

    suffix_totals = [Fraction(0)] * (k + 1)
    suffix_weighted_totals = [Fraction(0)] * (k + 1)
    continuation_rows: list[tuple[Fraction, ...]] = [()] * size
    for index in range(size - 1, -1, -1):
        time = plan.times[index]
        row = [Fraction(0)] * (k + 1)
        row[0] = (plan.horizon - time) / plan.horizon
        available = min(k, size - index - 1)
        for cardinality in range(1, available + 1):
            row[cardinality] = (
                suffix_weighted_totals[cardinality - 1] - time * suffix_totals[cardinality - 1]
            )
        for cardinality in range(available + 1):
            suffix_totals[cardinality] += row[cardinality]
            suffix_weighted_totals[cardinality] += time * row[cardinality]
        continuation_rows[index] = tuple(row)

    probabilities = []
    for index in range(size):
        numerator = sum(
            (
                plan.endpoint_coefficients[index][rank] * continuation_rows[index][k - rank]
                for rank in range(1, k + 1)
                if rank < len(plan.endpoint_coefficients[index])
                and k - rank < len(continuation_rows[index])
            ),
            Fraction(0),
        )
        probabilities.append(numerator / plan.partition)
    return tuple(probabilities)


def regular_bridge_k_partition(n: int, k: int) -> Fraction:
    """Return the regular-grid size-``k`` normalizer in closed form."""

    _require_dimension(n)
    _require_fixed_size(k, n)
    return Fraction(math.comb(n + k + 1, n - k), n + 1)


def _weighted_positive_compositions(total: int, parts: int) -> int:
    if parts == 0:
        return int(total == 0)
    if total < parts:
        return 0
    return math.comb(total + parts - 1, total - parts)


def regular_bridge_k_inclusion_probabilities(n: int, k: int) -> tuple[Fraction, ...]:
    """Return regular-grid fixed-budget marginals from the closed gap law."""

    _require_dimension(n)
    _require_fixed_size(k, n)
    if k == 0:
        return (Fraction(0),) * n
    endpoint = n + 1
    denominator = math.comb(n + k + 1, n - k)
    return tuple(
        Fraction(
            sum(
                _weighted_positive_compositions(time, rank)
                * _weighted_positive_compositions(endpoint - time, k + 1 - rank)
                for rank in range(1, k + 1)
            ),
            denominator,
        )
        for time in range(1, endpoint)
    )


def regular_bridge_gap_moments(n: int, k: int) -> RegularBridgeGapMoments:
    """Compare one gap under the bridge design with a uniform size-``k`` subset."""

    _require_dimension(n)
    _require_fixed_size(k, n)
    boxes = k + 1
    residual = n - k
    mean = Fraction(n + 1, boxes)
    variance = Fraction(
        residual * (boxes - 1) * (residual + 2 * boxes),
        boxes * boxes * (2 * boxes + 1),
    )
    uniform_variance = Fraction(
        residual * (boxes - 1) * (residual + boxes),
        boxes * boxes * (boxes + 1),
    )
    return RegularBridgeGapMoments(
        n=n,
        k=k,
        mean=mean,
        variance=variance,
        uniform_variance=uniform_variance,
        variance_reduction=uniform_variance - variance,
    )


def sample_regular_bridge_k_dpp(n: int, k: int, rng: IntegerRng | None = None) -> BridgeKDppSample:
    """Draw the regular-grid bridge k-DPP by a symmetric Pólya urn.

    There are ``k+1`` gap colors, initially with two balls each.  After
    ``n-k`` reinforced draws, adding one to every color count gives the
    checkpoint gaps.  The urn makes exactly ``n-k`` calls to ``randrange``
    and takes ``O(n+k)`` list operations and storage.  The random-number
    generator's bit cost is outside this operation count.
    """

    _require_dimension(n)
    _require_fixed_size(k, n)
    source = rng if rng is not None else random.SystemRandom()
    colors = k + 1
    urn = [color for color in range(colors) for _ in range(2)]
    residual_counts = [0] * colors
    for _ in range(n - k):
        color = urn[source.randrange(len(urn))]
        residual_counts[color] += 1
        urn.append(color)
    integer_gaps = tuple(count + 1 for count in residual_counts)
    subset = []
    position = 0
    for gap in integer_gaps[:-1]:
        position += gap
        subset.append(position - 1)
    selected = tuple(subset)
    gaps = tuple(Fraction(gap) for gap in integer_gaps)
    weight = Fraction(math.prod(integer_gaps), n + 1)
    partition = regular_bridge_k_partition(n, k)
    return BridgeKDppSample(
        n=n,
        k=k,
        subset=selected,
        checkpoints=tuple(Fraction(index + 1) for index in selected),
        gaps=gaps,
        weight=weight,
        partition=partition,
        probability=weight / partition,
    )
