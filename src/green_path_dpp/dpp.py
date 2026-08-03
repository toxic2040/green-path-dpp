"""Exact cardinality weights, marginals, and samplers for Green-path DPPs."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

from ._rationals import (
    IntegerRng,
    Matrix,
    RationalInput,
    _require_dimension,
    _require_nonnegative,
    as_fraction,
)
from .kernel import _continuant_coefficients, green_laplacian, green_tails


def _block_nodes(n: int, parity: int) -> tuple[int, ...]:
    return tuple(index for index in range(n) if index % 2 == parity)


def _submatrix(matrix: Matrix, nodes: Sequence[int]) -> Matrix:
    return tuple(tuple(matrix[row][column] for column in nodes) for row in nodes)


def _block_subset_weight(nodes: Sequence[int], tails: Sequence[Fraction], y: Fraction) -> Fraction:
    if not nodes:
        return Fraction(1)
    weight = y ** len(nodes) * tails[nodes[-1]]
    for left, right in zip(nodes, nodes[1:]):
        weight *= tails[left] - tails[right]
    return weight


def dpp_subset_weight(n: int, y: RationalInput, subset: Iterable[int]) -> Fraction:
    """Return det((y B_n)[S]) from the explicit principal-minor formula."""

    y_value = as_fraction(y)
    _require_nonnegative(y_value, "y")
    selected = tuple(sorted(subset))
    if len(set(selected)) != len(selected):
        raise ValueError("subset contains duplicate nodes")
    if any(node < 0 or node >= n for node in selected):
        raise ValueError("subset node outside 0..n-1")
    tails = green_tails(n)
    even = tuple(node for node in selected if node % 2 == 0)
    odd = tuple(node for node in selected if node % 2 == 1)
    return _block_subset_weight(even, tails, y_value) * _block_subset_weight(odd, tails, y_value)


@dataclass(frozen=True)
class BlockDppPlan:
    """Single-pass dynamic program for one parity path."""

    nodes: tuple[int, ...]
    tails: tuple[Fraction, ...]
    endpoint_weights: tuple[Fraction, ...]
    partition: Fraction


@dataclass(frozen=True)
class BlockKDppPlan:
    """Cardinality-refined dynamic program for one min-kernel path."""

    nodes: tuple[int, ...]
    tails: tuple[Fraction, ...]
    endpoint_coefficients: tuple[tuple[Fraction, ...], ...]
    cardinality_weights: tuple[Fraction, ...]


@dataclass(frozen=True)
class PreparedMinKernelKDpp:
    """Reusable exact fixed-cardinality plan for one rational min kernel."""

    k: int
    tails: tuple[Fraction, ...]
    block: BlockKDppPlan
    partition: Fraction


@dataclass(frozen=True)
class PreparedPathKDpp:
    """Reusable exact fixed-cardinality plan for the Delannoy parity paths."""

    n: int
    k: int
    tails: tuple[Fraction, ...]
    even: BlockKDppPlan
    odd: BlockKDppPlan
    allocation: tuple[tuple[int, Fraction], ...]
    partition: Fraction


def _validated_min_kernel_tails(
    tails: Iterable[RationalInput],
) -> tuple[Fraction, ...]:
    values = tuple(as_fraction(tail) for tail in tails)
    if any(tail <= 0 for tail in values):
        raise ValueError("min-kernel tails must be positive")
    if any(left <= right for left, right in zip(values, values[1:])):
        raise ValueError("min-kernel tails must be strictly decreasing")
    return values


def min_kernel_laplacian(
    tails: Iterable[RationalInput],
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Return the diagonal and off-diagonal magnitudes of a min-kernel inverse.

    For ``B[i,j] = s[max(i,j)]`` with ``s_0 > ... > s_(n-1) > 0``, put
    ``c_i = 1/(s_i-s_(i+1))`` and ``g = 1/s_(n-1)``.  Then ``B^-1`` is the
    tridiagonal matrix with diagonal

    ``(c_0, c_0+c_1, ..., c_(n-2)+g)``

    and off-diagonal entries ``-c_i``.  This function returns the positive
    magnitudes ``c_i`` because the determinant and inverse-diagonal recurrences
    use their squares.
    """

    values = _validated_min_kernel_tails(tails)
    if not values:
        return (), ()
    conductances = tuple(1 / (left - right) for left, right in zip(values, values[1:]))
    if len(values) == 1:
        return (1 / values[0],), ()
    diagonal = [conductances[0]]
    diagonal.extend(
        conductances[index - 1] + conductances[index] for index in range(1, len(conductances))
    )
    diagonal.append(conductances[-1] + 1 / values[-1])
    return tuple(diagonal), conductances


def _cardinality_limit(size: int, max_size: int | None) -> int:
    if max_size is None:
        return size
    if isinstance(max_size, bool) or not isinstance(max_size, int):
        raise TypeError("max_size must be an integer or None")
    if max_size < 0:
        raise ValueError("max_size must be nonnegative")
    return min(size, max_size)


def _require_fixed_size(size: int, ground_size: int) -> None:
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError("k must be an integer")
    if not 0 <= size <= ground_size:
        raise ValueError(f"k must lie in 0..{ground_size}")


def min_kernel_subset_weight(tails: Iterable[RationalInput], subset: Iterable[int]) -> Fraction:
    """Return a principal minor of the kernel ``B[i,j]=s[max(i,j)]``."""

    values = _validated_min_kernel_tails(tails)
    selected = tuple(sorted(subset))
    if len(set(selected)) != len(selected):
        raise ValueError("subset contains duplicate nodes")
    if any(node < 0 or node >= len(values) for node in selected):
        raise ValueError(f"subset node outside 0..{len(values) - 1}")
    if not selected:
        return Fraction(1)
    weight = values[selected[-1]]
    for left, right in zip(selected, selected[1:]):
        weight *= values[left] - values[right]
    return weight


def _build_min_kernel_k_dpp_plan(
    nodes: tuple[int, ...], tails: tuple[Fraction, ...], max_size: int
) -> BlockKDppPlan:
    if len(nodes) != len(tails):
        raise ValueError("nodes and tails must have equal length")
    limit = min(max_size, len(nodes))
    sum_endpoints = [Fraction(0)] * (limit + 1)
    sum_weighted_endpoints = [Fraction(0)] * (limit + 1)
    endpoint_rows: list[tuple[Fraction, ...]] = []

    for position, tail in enumerate(tails):
        row = [Fraction(0)] * (limit + 1)
        available = min(limit, position + 1)
        if available:
            row[1] = Fraction(1)
        for size in range(2, available + 1):
            row[size] = sum_weighted_endpoints[size - 1] - tail * sum_endpoints[size - 1]
        for size in range(1, available + 1):
            sum_endpoints[size] += row[size]
            sum_weighted_endpoints[size] += row[size] * tail
        endpoint_rows.append(tuple(row))

    weights = (Fraction(1), *sum_weighted_endpoints[1:])
    return BlockKDppPlan(nodes, tails, tuple(endpoint_rows), weights)


def prepare_min_kernel_k_dpp(tails: Iterable[RationalInput], k: int) -> PreparedMinKernelKDpp:
    """Build the ``O(nk)`` state once for repeated exact size-``k`` draws."""

    values = _validated_min_kernel_tails(tails)
    _require_fixed_size(k, len(values))
    block = _build_min_kernel_k_dpp_plan(tuple(range(len(values))), values, k)
    return PreparedMinKernelKDpp(k, values, block, block.cardinality_weights[k])


def prepare_path_k_dpp(n: int, k: int) -> PreparedPathKDpp:
    """Build both Delannoy parity plans once for repeated exact size-``k`` draws."""

    _require_dimension(n)
    _require_fixed_size(k, n)
    tails = green_tails(n)
    even_nodes = _block_nodes(n, 0)
    odd_nodes = _block_nodes(n, 1)
    even = _build_min_kernel_k_dpp_plan(even_nodes, tuple(tails[node] for node in even_nodes), k)
    odd = _build_min_kernel_k_dpp_plan(odd_nodes, tuple(tails[node] for node in odd_nodes), k)
    minimum_even = max(0, k - len(odd_nodes))
    maximum_even = min(k, len(even_nodes))
    allocation = tuple(
        (
            size,
            even.cardinality_weights[size] * odd.cardinality_weights[k - size],
        )
        for size in range(minimum_even, maximum_even + 1)
    )
    partition = sum((weight for _, weight in allocation), Fraction(0))
    return PreparedPathKDpp(n, k, tails, even, odd, allocation, partition)


def min_kernel_cardinality_weights(
    tails: Iterable[RationalInput], max_size: int | None = None
) -> tuple[Fraction, ...]:
    """Return ``e_0(B),...,e_k(B)`` for a rational min kernel in O(nk) rational operations."""

    values = _validated_min_kernel_tails(tails)
    limit = _cardinality_limit(len(values), max_size)
    plan = _build_min_kernel_k_dpp_plan(tuple(range(len(values))), values, limit)
    return plan.cardinality_weights


def _tridiagonal_inclusion_probabilities(
    diagonal: Sequence[Fraction],
    off_diagonal: Sequence[Fraction],
    y: Fraction,
) -> tuple[Fraction, ...]:
    """Diagonal of ``y (Q+yI)^-1`` from leading and trailing continuants."""

    size = len(diagonal)
    if size == 0:
        return ()
    shifted = [value + y for value in diagonal]
    squares = [value * value for value in off_diagonal]
    theta = [Fraction(1), shifted[0]]
    for index in range(1, size):
        theta.append(shifted[index] * theta[index] - squares[index - 1] * theta[index - 1])
    phi = [Fraction(0)] * (size + 2)
    phi[size + 1] = Fraction(1)
    phi[size] = shifted[size - 1]
    for index in range(size - 1, 0, -1):
        phi[index] = shifted[index - 1] * phi[index + 1] - squares[index - 1] * phi[index + 2]
    denominator = theta[size]
    return tuple(y * theta[position] * phi[position + 2] / denominator for position in range(size))


def min_kernel_inclusion_probabilities(
    tails: Iterable[RationalInput], y: RationalInput
) -> tuple[Fraction, ...]:
    """Return every exact inclusion marginal for a rational min-kernel L-ensemble.

    The base matrix is ``B[i,j]=s[max(i,j)]`` and the L-ensemble matrix is
    ``yB``.  The computation uses the tridiagonal precision matrix
    ``Q=B^-1`` from :func:`min_kernel_laplacian` and takes ``O(n)`` exact
    rational operations.
    """

    values = _validated_min_kernel_tails(tails)
    rate = as_fraction(y)
    _require_nonnegative(rate, "y")
    diagonal, off_diagonal = min_kernel_laplacian(values)
    return _tridiagonal_inclusion_probabilities(diagonal, off_diagonal, rate)


def inclusion_probabilities(n: int, y: RationalInput) -> tuple[Fraction, ...]:
    """Return the exact marginals ``P(i in S)``, ``i = 0..n-1``, under ``y B_n``.

    The DPP marginal kernel is ``K = yB(I+yB)^{-1}``.  Writing ``Q = B^{-1}``
    (integral and tridiagonal, see :func:`green_laplacian`) and using
    ``I + yB = B(Q + yI)``,

        K = I - (I + yB)^{-1} = I - (Q + yI)^{-1} Q = y (Q + yI)^{-1},

    so ``P(i in S) = y [(Q + yI)^{-1}]_{ii}`` and ``B`` never has to be formed
    or inverted.  Every diagonal entry follows from two continuant
    recurrences: ``Theta`` forward over leading principal minors and ``Phi``
    backward over trailing ones.  With ``y = p/q`` the recurrences are
    rescaled to clear denominators,

        Theta_k = (q d_k + p) Theta_{k-1} - q^2 e_{k-1}^2 Theta_{k-2}
        Phi_k   = (q d_k + p) Phi_{k+1}   - q^2 e_k^2     Phi_{k+2}
        P       = p Theta_{k-1} Phi_{k+1} / Theta_m,

    every intermediate an ``int``, one ``Fraction`` per returned entry.  The
    operation count is linear in ``n``.  Exact integers grow with ``n``, so
    this is not a claim of linear bit complexity or wall time.

    ``sum(inclusion_probabilities(n, y)) == E|S|`` is an exact identity and is
    the cheapest correctness gate on this function.
    """

    _require_dimension(n)
    rate = as_fraction(y)
    _require_nonnegative(rate, "y")
    if n == 0:
        return ()
    p, q = rate.numerator, rate.denominator
    out = [Fraction(0)] * n
    for parity in (0, 1):
        nodes = [j for j in range(n) if j % 2 == parity]
        if not nodes:
            continue
        diag, off = green_laplacian(n, parity)
        size = len(diag)
        shifted = [q * value + p for value in diag]
        squares = [q * q * value * value for value in off]
        theta = [1, shifted[0]]
        for index in range(1, size):
            theta.append(shifted[index] * theta[index] - squares[index - 1] * theta[index - 1])
        phi = [0] * (size + 2)
        phi[size + 1] = 1
        phi[size] = shifted[size - 1]
        for index in range(size - 1, 0, -1):
            phi[index] = shifted[index - 1] * phi[index + 1] - squares[index - 1] * phi[index + 2]
        denominator = theta[size]
        for position, node in enumerate(nodes):
            k = position + 1
            out[node] = Fraction(p * theta[k - 1] * phi[k + 1], denominator)
    return tuple(out)


def _truncated_convolution(
    left: Sequence[Fraction], right: Sequence[Fraction], limit: int
) -> tuple[Fraction, ...]:
    result = [Fraction(0)] * (limit + 1)
    for left_size, left_weight in enumerate(left):
        for right_size, right_weight in enumerate(right):
            if left_size + right_size <= limit:
                result[left_size + right_size] += left_weight * right_weight
    return tuple(result)


def path_dpp_cardinality_weights(n: int, max_size: int | None = None) -> tuple[Fraction, ...]:
    """Return the cardinality coefficients of ``det(I+y B_n)`` exactly.

    Computed as ``det(Q + y I) / det(Q)`` where ``Q`` is the integral
    tridiagonal inverse from :func:`green_laplacian` and ``det(Q) = (n!)^2``.
    The recurrence therefore runs entirely in ``int``; the single rational
    division happens once, at the end.  The operation count is ``O(nk)``.
    This counts arithmetic operations, not the growing bit cost of the exact
    integers.
    """

    _require_dimension(n)
    if n == 0:
        return (Fraction(1),)
    limit = _cardinality_limit(n, max_size)
    weights = [1]
    for parity in (0, 1):
        diag, off = green_laplacian(n, parity)
        if not diag:
            continue
        block = _continuant_coefficients(diag, off, limit)
        combined = [0] * (min(limit, len(weights) + len(block) - 2) + 1)
        for i, left in enumerate(weights):
            if left:
                for j, right in enumerate(block):
                    if right and i + j < len(combined):
                        combined[i + j] += left * right
        weights = combined
    scale = Fraction(1, math.factorial(n) ** 2)
    return tuple(Fraction(value) * scale for value in weights)


@dataclass(frozen=True)
class DppCardinalityDistribution:
    """Exact size law for the L-ensemble ``y B_n``."""

    n: int
    y: Fraction
    coefficients: tuple[Fraction, ...]
    probabilities: tuple[Fraction, ...]
    partition: Fraction
    mean: Fraction
    variance: Fraction

    def assert_valid(self) -> None:
        if len(self.coefficients) != self.n + 1:
            raise AssertionError("cardinality coefficient count mismatch")
        if sum(self.probabilities, Fraction(0)) != 1:
            raise AssertionError("cardinality probabilities do not sum to one")
        if self.partition != path_dpp_partition(self.n, self.y):
            raise AssertionError("cardinality polynomial and partition disagree")
        if self.variance < 0:
            raise AssertionError("cardinality variance is negative")


def path_dpp_cardinality_distribution(n: int, y: RationalInput) -> DppCardinalityDistribution:
    """Return every size probability and the exact first two moments."""

    y_value = as_fraction(y)
    _require_nonnegative(y_value, "y")
    coefficients = path_dpp_cardinality_weights(n)
    masses = tuple(coefficient * y_value**size for size, coefficient in enumerate(coefficients))
    partition = sum(masses, Fraction(0))
    probabilities = tuple(mass / partition for mass in masses)
    mean = sum(
        (size * probability for size, probability in enumerate(probabilities)),
        Fraction(0),
    )
    variance = sum(
        (
            (Fraction(size) - mean) ** 2 * probability
            for size, probability in enumerate(probabilities)
        ),
        Fraction(0),
    )
    result = DppCardinalityDistribution(
        n=n,
        y=y_value,
        coefficients=coefficients,
        probabilities=probabilities,
        partition=partition,
        mean=mean,
        variance=variance,
    )
    result.assert_valid()
    return result


def _build_block_dpp_plan(n: int, y: Fraction, parity: int) -> BlockDppPlan:
    all_tails = green_tails(n)
    nodes = _block_nodes(n, parity)
    tails = tuple(all_tails[node] for node in nodes)
    endpoint_weights: list[Fraction] = []
    sum_a = Fraction(0)
    sum_as = Fraction(0)
    for tail in tails:
        endpoint = 1 + y * (sum_as - tail * sum_a)
        endpoint_weights.append(endpoint)
        sum_a += endpoint
        sum_as += endpoint * tail
    partition = 1 + y * sum_as
    return BlockDppPlan(nodes, tails, tuple(endpoint_weights), partition)


def path_dpp_partition(n: int, y: RationalInput) -> Fraction:
    """Return det(I+y B_n) in O(n) rational operations."""

    y_value = as_fraction(y)
    _require_nonnegative(y_value, "y")
    even = _build_block_dpp_plan(n, y_value, 0)
    odd = _build_block_dpp_plan(n, y_value, 1)
    return even.partition * odd.partition


def _rational_bernoulli(probability: Fraction, rng: IntegerRng) -> bool:
    if probability <= 0:
        return False
    if probability >= 1:
        return True
    return rng.randrange(probability.denominator) < probability.numerator


def _choose_weighted(
    items: Iterable[tuple[int, Fraction]], total: Fraction, rng: IntegerRng
) -> int:
    """Choose exactly by sequential rational hazards; no common denominator."""

    if total <= 0:
        raise ValueError("positive categorical total required")
    remaining = total
    for item, weight in items:
        if weight < 0:
            raise ValueError("negative categorical weight")
        if weight and _rational_bernoulli(weight / remaining, rng):
            return item
        remaining -= weight
    raise AssertionError("categorical weights did not exhaust their total")


def _sample_min_kernel_block(plan: BlockKDppPlan, size: int, rng: IntegerRng) -> tuple[int, ...]:
    if size == 0:
        return ()
    if size >= len(plan.cardinality_weights):
        raise ValueError("requested block size was not planned")

    last = _choose_weighted(
        (
            (
                index,
                plan.endpoint_coefficients[index][size] * plan.tails[index],
            )
            for index in range(len(plan.nodes) - 1, -1, -1)
        ),
        plan.cardinality_weights[size],
        rng,
    )
    chosen = [last]
    current = last
    remaining = size
    while remaining > 1:
        predecessor = _choose_weighted(
            (
                (
                    index,
                    plan.endpoint_coefficients[index][remaining - 1]
                    * (plan.tails[index] - plan.tails[current]),
                )
                for index in range(current - 1, -1, -1)
            ),
            plan.endpoint_coefficients[current][remaining],
            rng,
        )
        chosen.append(predecessor)
        current = predecessor
        remaining -= 1
    return tuple(plan.nodes[index] for index in reversed(chosen))


@dataclass(frozen=True)
class KDppSample:
    """A fixed-cardinality determinantal sample and its exact probability."""

    n: int
    k: int
    subset: tuple[int, ...]
    weight: Fraction
    partition: Fraction
    probability: Fraction


def _min_kernel_subset_weight_validated(
    tails: Sequence[Fraction], subset: Sequence[int]
) -> Fraction:
    if not subset:
        return Fraction(1)
    weight = tails[subset[-1]]
    for left, right in zip(subset, subset[1:]):
        weight *= tails[left] - tails[right]
    return weight


def _path_subset_weight_from_tails(tails: Sequence[Fraction], subset: Sequence[int]) -> Fraction:
    weight = Fraction(1)
    for parity in (0, 1):
        chain = tuple(node for node in subset if node % 2 == parity)
        if chain:
            weight *= _min_kernel_subset_weight_validated(tails, chain)
    return weight


def sample_prepared_min_kernel_k_dpp(
    plan: PreparedMinKernelKDpp,
    rng: IntegerRng | None = None,
) -> KDppSample:
    """Draw exactly from a prepared one-block size-``k`` plan in ``O(n+k)`` steps."""

    source = rng if rng is not None else random.SystemRandom()
    selected = _sample_min_kernel_block(plan.block, plan.k, source)
    weight = _min_kernel_subset_weight_validated(plan.tails, selected)
    return KDppSample(
        len(plan.tails),
        plan.k,
        selected,
        weight,
        plan.partition,
        weight / plan.partition,
    )


def sample_prepared_path_k_dpp(
    plan: PreparedPathKDpp,
    rng: IntegerRng | None = None,
) -> KDppSample:
    """Draw exactly from a prepared Delannoy size-``k`` plan in ``O(n+k)`` steps."""

    source = rng if rng is not None else random.SystemRandom()
    even_size = _choose_weighted(iter(plan.allocation), plan.partition, source)
    selected = tuple(
        sorted(
            _sample_min_kernel_block(plan.even, even_size, source)
            + _sample_min_kernel_block(plan.odd, plan.k - even_size, source)
        )
    )
    weight = _path_subset_weight_from_tails(plan.tails, selected)
    return KDppSample(
        plan.n,
        plan.k,
        selected,
        weight,
        plan.partition,
        weight / plan.partition,
    )


def sample_min_kernel_k_dpp(
    tails: Iterable[RationalInput],
    k: int,
    rng: IntegerRng | None = None,
) -> KDppSample:
    """Prepare and draw one exact size-``k`` sample from a rational min kernel."""

    return sample_prepared_min_kernel_k_dpp(prepare_min_kernel_k_dpp(tails, k), rng)


def sample_path_k_dpp(n: int, k: int, rng: IntegerRng | None = None) -> KDppSample:
    """Sample the size-k DPP induced by base matrix ``B_n`` in O(nk) exact steps.

    Conditioning the L-ensemble ``y B_n`` on cardinality k cancels the common
    factor ``y**k``, so the returned law is independent of positive activity.
    """

    return sample_prepared_path_k_dpp(prepare_path_k_dpp(n, k), rng)


def _sample_block(plan: BlockDppPlan, y: Fraction, rng: IntegerRng) -> tuple[int, ...]:
    nonempty_weight = plan.partition - 1
    if not _rational_bernoulli(nonempty_weight / plan.partition, rng):
        return ()

    last = _choose_weighted(
        (
            (index, y * plan.endpoint_weights[index] * plan.tails[index])
            for index in range(len(plan.nodes) - 1, -1, -1)
        ),
        nonempty_weight,
        rng,
    )
    chosen = [last]
    current = last
    while True:
        endpoint = plan.endpoint_weights[current]
        if _rational_bernoulli(1 / endpoint, rng):
            break
        predecessor_total = endpoint - 1
        predecessor = _choose_weighted(
            (
                (
                    index,
                    y * plan.endpoint_weights[index] * (plan.tails[index] - plan.tails[current]),
                )
                for index in range(current - 1, -1, -1)
            ),
            predecessor_total,
            rng,
        )
        chosen.append(predecessor)
        current = predecessor
    return tuple(plan.nodes[index] for index in reversed(chosen))


@dataclass(frozen=True)
class DppSample:
    """A sampled subset with its exact probability under the L-ensemble."""

    n: int
    y: Fraction
    subset: tuple[int, ...]
    weight: Fraction
    partition: Fraction
    probability: Fraction


def sample_path_dpp(n: int, y: RationalInput, rng: IntegerRng | None = None) -> DppSample:
    """Sample the DPP with L-ensemble matrix ``y B_n`` in O(n) exact rational steps."""

    _require_dimension(n)
    y_value = as_fraction(y)
    _require_nonnegative(y_value, "y")
    source = rng if rng is not None else random.SystemRandom()
    even = _build_block_dpp_plan(n, y_value, 0)
    odd = _build_block_dpp_plan(n, y_value, 1)
    selected = tuple(
        sorted(_sample_block(even, y_value, source) + _sample_block(odd, y_value, source))
    )
    partition = even.partition * odd.partition
    weight = dpp_subset_weight(n, y_value, selected)
    return DppSample(n, y_value, selected, weight, partition, weight / partition)
