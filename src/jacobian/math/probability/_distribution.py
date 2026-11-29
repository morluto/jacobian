"""Contracts for exact finite rational-distribution operations."""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise
from math import gcd, lcm
from typing import Final, Literal, Self

from pydantic import Field, StrictInt, model_validator

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian._execution import request_checkpoint
from jacobian._models import StrictModel
from jacobian.math.probability._models import (
    MAX_INPUT_RATIONAL_DIGITS,
    MAX_RESULT_RATIONAL_DIGITS,
    _require_strictly_increasing,
    _validation_error,
)

MAX_FINITE_INPUT_ATOMS = 256
MAX_FINITE_DISTRIBUTION_ATOMS = 32_768
MAX_FINITE_CONVOLUTION_PAIRS = 4096
MAX_FINITE_CONVOLUTION_OUTPUT_ATOMS = 256
MAX_FINITE_CONVOLUTION_POWER = 10**15
MAX_FINITE_DISTRIBUTION_SUM_DIGITS = MAX_RESULT_RATIONAL_DIGITS


def _remove_prime_power(value: int, prime: int) -> int:
    if value % prime:
        return value
    powers = [prime]
    square = prime * prime
    while value % square == 0:
        powers.append(square)
        if square > value // square:
            break
        square *= square
    for power in reversed(powers):
        if value % power == 0:
            value //= power
    return value


_SMALL_KERNEL_PRIMES: Final = tuple(
    candidate
    for candidate in range(2, 1_000)
    if all(candidate % divisor for divisor in range(2, int(candidate**0.5) + 1))
)


def _large_denominator_kernel(value: int) -> int:
    """Return the part of a denominator left after removing small prime factors.

    Charges that share a large factor (for example ``2p``, ``3p``, and ``6p``)
    collapse to one group so their exact sum can cancel before unrelated groups
    are combined. Removing a general small-prime set (rather than only two and
    three) also pairs masses whose reduction cancelled a shared middle prime,
    such as ``1/(5p)`` and ``(p-1)/(5p)``.
    """

    kernel = abs(value) or 1
    for prime in _SMALL_KERNEL_PRIMES:
        if prime * prime > kernel:
            break
        kernel = _remove_prime_power(kernel, prime)
    return kernel


_SUM_VALUE_LIMIT = 10**MAX_FINITE_DISTRIBUTION_SUM_DIGITS
# The cancellation scan is a mandatory phase: it is checkpointed periodically so
# a law with many unrelated denominators stays bounded by the request deadline
# instead of monopolizing a worker.
_CANCELLATION_CHECKPOINT_STRIDE: Final = 65_536


def _raise_normalization_bound(label: str) -> None:
    raise _validation_error(
        f"{label} normalization exceeds the "
        f"{MAX_FINITE_DISTRIBUTION_SUM_DIGITS}-digit intermediate bound"
    )


def _bounded_pair_sum(left: Fraction, right: Fraction, *, label: str) -> Fraction:
    """Add two rationals or refuse the intermediate they form.

    The numerator bound uses the absolute values, so a signed or cancelling
    pair cannot hide an unreduced intermediate taller than the plain sum.
    """

    if right == 0:
        return left
    if left == 0:
        return right
    common = gcd(left.denominator, right.denominator)
    left_denominator = left.denominator // common
    right_denominator = right.denominator // common
    scaled_numerator = (
        abs(left.numerator) * right_denominator
        + abs(right.numerator) * left_denominator
    )
    common_denominator = left_denominator * right.denominator
    if common_denominator >= _SUM_VALUE_LIMIT or scaled_numerator >= _SUM_VALUE_LIMIT:
        _raise_normalization_bound(label)
    return left + right


def _bounded_fraction_sum(
    values: tuple[Fraction, ...],
    *,
    label: str,
) -> Fraction:
    """Sum nonnegative rationals without paying source-order LCD growth.

    Equal denominators combine exactly first, where no denominator growth can
    occur at all. The reduced totals are bucketed by the small-prime-free kernel
    of each denominator so complementary masses such as ``1/(5p)`` and
    ``(p-1)/(5p)`` reduce before unrelated primes are combined. The bucket
    totals are then combined by repeatedly merging the pair whose denominators
    share the largest factor, which reaches cancellation through large primes
    that no fixed sieve covers.
    """

    if not values:
        return Fraction()

    grouped: dict[int, int] = {}
    for value in values:
        denominator = value.denominator
        grouped[denominator] = grouped.get(denominator, 0) + value.numerator
    terms = [
        Fraction(numerator, denominator)
        for denominator, numerator in grouped.items()
        if numerator
    ]
    if not terms:
        return Fraction()

    buckets: dict[int, Fraction] = {}
    for index, term in enumerate(terms):
        if index % 128 == 0:
            request_checkpoint("during finite-distribution normalization")
        kernel = _large_denominator_kernel(term.denominator)
        buckets[kernel] = _bounded_pair_sum(
            buckets.get(kernel, Fraction()),
            term,
            label=label,
        )
    return _merge_terms_by_largest_gcd(list(buckets.values()), label=label)


def _merge_terms_by_largest_gcd(
    terms: list[Fraction],
    *,
    label: str,
) -> Fraction:
    """Combine exact rationals by repeatedly merging the largest shared factor.

    Complementary masses need not reduce through a fixed small-prime set: any
    two denominators sharing a prime can cancel, so no fixed cutoff can replace
    this scan. The scan is checkpointed periodically and stops as soon as no
    pair shares a factor, so a law with unrelated denominators pays one scan and
    is then refused by the ordinary digit bound instead of a term-count cutoff.
    """

    pool = [term for term in terms if term != 0]
    while len(pool) > 1:
        request_checkpoint("during finite-distribution cancellation")
        best_left = -1
        best_right = -1
        best_shared = 1
        comparisons = 0
        for left in range(len(pool)):
            for right in range(left + 1, len(pool)):
                comparisons += 1
                if comparisons % _CANCELLATION_CHECKPOINT_STRIDE == 0:
                    request_checkpoint("during finite-distribution cancellation")
                shared = gcd(pool[left].denominator, pool[right].denominator)
                if shared > best_shared:
                    best_shared = shared
                    best_left, best_right = left, right
        if best_left < 0:
            break
        merged = _bounded_pair_sum(pool[best_left], pool[best_right], label=label)
        pool = [
            term
            for index, term in enumerate(pool)
            if index not in (best_left, best_right)
        ]
        if merged:
            pool.append(merged)
    total = Fraction()
    for term in pool:
        total = _bounded_pair_sum(total, term, label=label)
    return total


class FiniteDistributionAtom(StrictModel):
    value: CanonicalRational
    probability: CanonicalRational

    @model_validator(mode="after")
    def require_bounded_nonnegative_probability(self) -> Self:
        require_bounded_rational(
            self.value,
            max_digits=MAX_RESULT_RATIONAL_DIGITS,
            label="finite-distribution atom",
        )
        require_bounded_rational(
            self.probability,
            max_digits=MAX_RESULT_RATIONAL_DIGITS,
            label="finite-distribution probability",
        )
        if self.probability.as_fraction() < 0:
            raise _validation_error(
                "finite-distribution probabilities must be nonnegative",
                "probability.distribution.mass_negative",
            )
        return self


class FiniteRationalDistribution(StrictModel):
    atoms: tuple[FiniteDistributionAtom, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_DISTRIBUTION_ATOMS,
    )

    @model_validator(mode="after")
    def require_canonical_probability_distribution(self) -> Self:
        _require_strictly_increasing(
            tuple(atom.value for atom in self.atoms),
            label="finite-distribution support values",
        )
        return self


def require_input_distribution(
    atoms: tuple[FiniteDistributionAtom, ...],
    *,
    require_canonical: bool,
    max_digits: int | None = MAX_INPUT_RATIONAL_DIGITS,
) -> tuple[Fraction, ...]:
    values = tuple(atom.value.as_fraction() for atom in atoms)
    if len(values) != len(set(values)):
        raise _validation_error("finite-distribution support values must be unique")
    if require_canonical and any(left >= right for left, right in pairwise(values)):
        raise _validation_error(
            "finite-distribution support values must be strictly increasing"
        )
    if max_digits is not None:
        for atom in atoms:
            require_bounded_rational(
                atom.value,
                max_digits=max_digits,
                label="finite-distribution input atom",
            )
            require_bounded_rational(
                atom.probability,
                max_digits=max_digits,
                label="finite-distribution input probability",
            )
    masses = tuple(atom.probability.as_fraction() for atom in atoms)
    if any(mass < 0 for mass in masses):
        raise _validation_error("finite-distribution probabilities must be nonnegative")
    if (
        _bounded_fraction_sum(masses, label="finite-distribution input probability")
        != 1
    ):
        raise _validation_error(
            "finite-distribution probabilities must sum exactly to 1"
        )
    return values


def _power_at_most(base: int, exponent: int, limit: int) -> int | None:
    """Return an exact nonnegative power, stopping once it exceeds ``limit``."""

    result = 1
    factor = base
    remaining = exponent
    while remaining:
        if remaining & 1:
            result *= factor
            if result > limit:
                return None
        remaining >>= 1
        if remaining:
            factor *= factor
            if factor > limit:
                factor = limit + 1
    return result


def _bounded_raw_moment_power(value: Fraction, order: int) -> Fraction | None:
    limit = _SUM_VALUE_LIMIT - 1
    numerator = _power_at_most(abs(value.numerator), order, limit)
    denominator = _power_at_most(value.denominator, order, limit)
    if numerator is None or denominator is None:
        return None
    if value < 0 and order % 2:
        numerator = -numerator
    return Fraction(numerator, denominator)


def _sum_claim_masses(masses: list[Fraction]) -> Fraction:
    """Sum one bounded ledger bucket without assuming any cancellation.

    Every caller supplies at most 256 terms of at most 512 digits. Pairwise
    addition keeps intermediate denominators within the product of those terms.
    """
    while len(masses) > 1:
        request_checkpoint("during finite-distribution result summation")
        pairs = [
            left + right for left, right in zip(masses[::2], masses[1::2], strict=False)
        ]
        if len(masses) % 2:
            pairs.append(masses[-1])
        masses = pairs
    return masses[0] if masses else Fraction()


def _require_aggregated_claim(
    distribution: FiniteRationalDistribution,
    grouped: dict[Fraction, list[Fraction]],
    *,
    label: str,
) -> None:
    if len(grouped) != len(distribution.atoms):
        raise _validation_error(
            f"{label} distribution must match the contribution ledger"
        )
    output_masses: list[Fraction] = []
    for atom in distribution.atoms:
        mass = atom.probability.as_fraction()
        bucket = grouped.get(atom.value.as_fraction())
        if bucket is None or _sum_claim_masses(bucket) != mass:
            raise _validation_error(
                f"{label} distribution must match the contribution ledger"
            )
        output_masses.append(mass)
    if _sum_claim_masses(output_masses) != 1:
        raise _validation_error(f"{label} probabilities must sum exactly to 1")


class FiniteRawMomentRequest(StrictModel):
    atoms: tuple[FiniteDistributionAtom, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_INPUT_ATOMS,
    )
    order: StrictInt = Field(ge=0, le=128)


class FiniteRawMomentContribution(StrictModel):
    value: CanonicalRational
    probability: CanonicalRational
    powered_value: CanonicalRational
    contribution: CanonicalRational


class FiniteRawMomentResult(StrictModel):
    order: StrictInt = Field(ge=0, le=128)
    moment: CanonicalRational
    contributions: tuple[FiniteRawMomentContribution, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_INPUT_ATOMS,
    )

    @model_validator(mode="after")
    def bind_moment_to_contributions(self) -> Self:
        require_bounded_rational(
            self.moment,
            max_digits=MAX_RESULT_RATIONAL_DIGITS,
            label="raw-moment result",
        )
        values: set[Fraction] = set()
        masses: list[Fraction] = []
        terms: list[Fraction] = []
        denominator = 1
        for row in self.contributions:
            request_checkpoint("during raw-moment result validation")
            for label, scalar in (
                ("raw-moment source value", row.value),
                ("raw-moment source probability", row.probability),
                ("raw-moment powered value", row.powered_value),
                ("raw-moment contribution", row.contribution),
            ):
                require_bounded_rational(
                    scalar, max_digits=MAX_RESULT_RATIONAL_DIGITS, label=label
                )
            value = row.value.as_fraction()
            mass = row.probability.as_fraction()
            powered = row.powered_value.as_fraction()
            term = row.contribution.as_fraction()
            if value in values or mass < 0:
                raise _validation_error(
                    "raw-moment source must retain distinct values and nonnegative masses"
                )
            if (
                _bounded_raw_moment_power(value, self.order) != powered
                or mass * powered != term
            ):
                raise _validation_error(
                    "raw-moment contributions must match the retained source and order"
                )
            denominator = lcm(denominator, term.denominator)
            if denominator >= _SUM_VALUE_LIMIT:
                raise _validation_error(
                    "raw-moment aggregate denominator exceeds its digit bound"
                )
            values.add(value)
            masses.append(mass)
            terms.append(term)
        if (
            _sum_claim_masses(masses) != 1
            or sum(terms, Fraction()) != self.moment.as_fraction()
        ):
            raise _validation_error(
                "raw-moment result must match its normalized contribution ledger"
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        order: int,
        moment: CanonicalRational,
        contributions: tuple[FiniteRawMomentContribution, ...],
    ) -> Self:
        return cls.model_construct(
            order=order, moment=moment, contributions=contributions
        )


class FiniteEventRequest(StrictModel):
    distribution: FiniteRationalDistribution
    event_values: tuple[CanonicalRational, ...] = Field(
        max_length=MAX_FINITE_INPUT_ATOMS
    )


class FiniteConditionRequest(FiniteEventRequest):
    """A finite event known to have positive exact probability."""


class FiniteEventProbabilityResult(StrictModel):
    event_probability: CanonicalRational
    selected_atoms: tuple[FiniteDistributionAtom, ...] = Field(
        max_length=MAX_FINITE_INPUT_ATOMS
    )

    @model_validator(mode="after")
    def bind_event_to_selected_mass(self) -> Self:
        require_bounded_rational(
            self.event_probability,
            max_digits=MAX_RESULT_RATIONAL_DIGITS,
            label="finite event probability",
        )
        _require_strictly_increasing(
            tuple(atom.value for atom in self.selected_atoms),
            label="selected event values",
        )
        mass = self.event_probability.as_fraction()
        if (
            not 0 <= mass <= 1
            or _sum_claim_masses(
                [atom.probability.as_fraction() for atom in self.selected_atoms]
            )
            != mass
        ):
            raise _validation_error(
                "event probability must match the selected atom masses"
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        event_probability: CanonicalRational,
        selected_atoms: tuple[FiniteDistributionAtom, ...],
    ) -> Self:
        return cls.model_construct(
            event_probability=event_probability,
            selected_atoms=selected_atoms,
        )


class FiniteConditionalContribution(StrictModel):
    value: CanonicalRational
    source_probability: CanonicalRational
    conditioned_probability: CanonicalRational

    @model_validator(mode="after")
    def require_bounded_nonnegative_masses(self) -> Self:
        for label, value in (
            ("conditional value", self.value),
            ("conditional source probability", self.source_probability),
            ("conditioned probability", self.conditioned_probability),
        ):
            require_bounded_rational(
                value,
                max_digits=MAX_RESULT_RATIONAL_DIGITS,
                label=label,
            )
        if (
            self.source_probability.as_fraction() < 0
            or self.conditioned_probability.as_fraction() < 0
        ):
            raise _validation_error(
                "conditional contribution masses must be nonnegative"
            )
        return self


class FiniteConditionResult(StrictModel):
    event_probability: CanonicalRational
    distribution: FiniteRationalDistribution
    contributions: tuple[FiniteConditionalContribution, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_INPUT_ATOMS,
    )

    @model_validator(mode="after")
    def bind_condition_to_event(self) -> Self:
        require_bounded_rational(
            self.event_probability,
            max_digits=MAX_RESULT_RATIONAL_DIGITS,
            label="finite conditioning event",
        )
        mass = self.event_probability.as_fraction()
        if not 0 < mass <= 1 or len(self.contributions) != len(self.distribution.atoms):
            raise _validation_error(
                "conditioning requires a positive event and aligned contributions"
            )
        probabilities: list[Fraction] = []
        for row, atom in zip(self.contributions, self.distribution.atoms, strict=True):
            conditioned = row.conditioned_probability.as_fraction()
            if (
                row.value != atom.value
                or row.conditioned_probability != atom.probability
                or conditioned * mass != row.source_probability.as_fraction()
            ):
                raise _validation_error(
                    "conditional contributions must match the law and event probability"
                )
            probabilities.append(conditioned)
        if _sum_claim_masses(probabilities) != 1:
            raise _validation_error("conditioned probabilities must sum exactly to 1")
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        event_probability: CanonicalRational,
        distribution: FiniteRationalDistribution,
        contributions: tuple[FiniteConditionalContribution, ...],
    ) -> Self:
        return cls.model_construct(
            event_probability=event_probability,
            distribution=distribution,
            contributions=contributions,
        )


class FinitePushforwardMapEntry(StrictModel):
    source: CanonicalRational
    target: CanonicalRational


class FinitePushforwardRequest(StrictModel):
    distribution: FiniteRationalDistribution
    mapping: tuple[FinitePushforwardMapEntry, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_INPUT_ATOMS,
    )


class FinitePushforwardContribution(StrictModel):
    source: CanonicalRational
    target: CanonicalRational
    probability: CanonicalRational

    @model_validator(mode="after")
    def require_bounded_nonnegative_mass(self) -> Self:
        for label, value in (
            ("pushforward source", self.source),
            ("pushforward target", self.target),
            ("pushforward probability", self.probability),
        ):
            require_bounded_rational(
                value,
                max_digits=MAX_RESULT_RATIONAL_DIGITS,
                label=label,
            )
        if self.probability.as_fraction() < 0:
            raise _validation_error("pushforward contribution mass must be nonnegative")
        return self


class FinitePushforwardResult(StrictModel):
    distribution: FiniteRationalDistribution
    contributions: tuple[FinitePushforwardContribution, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_INPUT_ATOMS,
    )

    @model_validator(mode="after")
    def bind_pushforward_to_contributions(self) -> Self:
        _require_strictly_increasing(
            tuple(row.source for row in self.contributions),
            label="pushforward contribution source values",
        )
        grouped: dict[Fraction, list[Fraction]] = {}
        for row in self.contributions:
            grouped.setdefault(row.target.as_fraction(), []).append(
                row.probability.as_fraction()
            )
        _require_aggregated_claim(self.distribution, grouped, label="pushforward")
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        distribution: FiniteRationalDistribution,
        contributions: tuple[FinitePushforwardContribution, ...],
    ) -> Self:
        return cls.model_construct(
            distribution=distribution,
            contributions=contributions,
        )


class FiniteConvolutionRequest(StrictModel):
    left: FiniteRationalDistribution
    right: FiniteRationalDistribution


class FiniteConvolutionPowerRequest(StrictModel):
    """One positive i.i.d. convolution exponent over an exact source law."""

    distribution: FiniteRationalDistribution
    exponent: StrictInt = Field(ge=1, le=MAX_FINITE_CONVOLUTION_POWER)


class FiniteConvolutionPowerResult(StrictModel):
    """The complete exact law of an i.i.d. sum, bound to its source."""

    source: FiniteRationalDistribution
    exponent: StrictInt = Field(ge=1, le=MAX_FINITE_CONVOLUTION_POWER)
    distribution: FiniteRationalDistribution

    @classmethod
    def _from_kernel(
        cls,
        *,
        source: FiniteRationalDistribution,
        exponent: int,
        distribution: FiniteRationalDistribution,
    ) -> Self:
        return cls.model_construct(
            source=source,
            exponent=exponent,
            distribution=distribution,
        )


class FiniteConvolutionPeakResult(StrictModel):
    """Every maximizer and the exact largest mass of an i.i.d. sum."""

    source: FiniteRationalDistribution
    exponent: StrictInt = Field(ge=1, le=MAX_FINITE_CONVOLUTION_POWER)
    maximum_probability: CanonicalRational
    maximizing_values: tuple[CanonicalRational, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_DISTRIBUTION_ATOMS,
    )

    @model_validator(mode="after")
    def require_canonical_peak_shape(self) -> Self:
        require_bounded_rational(
            self.maximum_probability,
            max_digits=MAX_RESULT_RATIONAL_DIGITS,
            label="convolution-power maximum probability",
        )
        if self.maximum_probability.as_fraction() <= 0:
            raise _validation_error(
                "convolution-power maximum probability must be positive"
            )
        _require_strictly_increasing(
            self.maximizing_values,
            label="convolution-power maximizing values",
        )
        for value in self.maximizing_values:
            require_bounded_rational(
                value,
                max_digits=MAX_RESULT_RATIONAL_DIGITS,
                label="convolution-power maximizing value",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        source: FiniteRationalDistribution,
        exponent: int,
        maximum_probability: CanonicalRational,
        maximizing_values: tuple[CanonicalRational, ...],
    ) -> Self:
        return cls.model_construct(
            source=source,
            exponent=exponent,
            maximum_probability=maximum_probability,
            maximizing_values=maximizing_values,
        )


class FiniteConvolutionContribution(StrictModel):
    left_value: CanonicalRational
    right_value: CanonicalRational
    sum_value: CanonicalRational
    probability: CanonicalRational

    @model_validator(mode="after")
    def require_bounded_nonnegative_mass(self) -> Self:
        for label, value in (
            ("convolution left value", self.left_value),
            ("convolution right value", self.right_value),
            ("convolution sum value", self.sum_value),
            ("convolution probability", self.probability),
        ):
            require_bounded_rational(
                value,
                max_digits=MAX_RESULT_RATIONAL_DIGITS,
                label=label,
            )
        if self.probability.as_fraction() < 0:
            raise _validation_error("convolution contribution mass must be nonnegative")
        return self


class FiniteConvolutionResult(StrictModel):
    distribution: FiniteRationalDistribution
    contributions: tuple[FiniteConvolutionContribution, ...] = Field(
        min_length=1,
        max_length=MAX_FINITE_CONVOLUTION_PAIRS,
    )
    independence: Literal["PRODUCT_MEASURE"] = "PRODUCT_MEASURE"

    @model_validator(mode="after")
    def bind_convolution_to_product_ledger(self) -> Self:
        if len(self.distribution.atoms) > MAX_FINITE_CONVOLUTION_OUTPUT_ATOMS:
            raise _validation_error("convolution distribution exceeds its atom bound")
        joints: dict[tuple[Fraction, Fraction], Fraction] = {}
        left_values: set[Fraction] = set()
        right_values: set[Fraction] = set()
        grouped: dict[Fraction, list[Fraction]] = {}
        for row in self.contributions:
            request_checkpoint("during convolution contribution validation")
            left, right = row.left_value.as_fraction(), row.right_value.as_fraction()
            pair = (left, right)
            target = row.sum_value.as_fraction()
            if pair in joints or target != left + right:
                raise _validation_error(
                    "convolution contributions must bind unique pairs to their exact sums"
                )
            probability = row.probability.as_fraction()
            joints[pair] = probability
            left_values.add(left)
            right_values.add(right)
            grouped.setdefault(target, []).append(probability)
        if len(joints) != len(left_values) * len(right_values):
            raise _validation_error(
                "convolution contributions must cover the full support product"
            )
        # Each term in a fixed-sum bucket uses a different left and right value.
        # The full product has at most 4096 rows, so each bucket has at most 64.
        _require_aggregated_claim(self.distribution, grouped, label="convolution")
        pivot = next(pair for pair, mass in joints.items() if mass > 0)
        pivot_left, pivot_right = pivot
        pivot_mass = joints[pivot]
        for (left, right), probability in joints.items():
            request_checkpoint("during convolution product-measure validation")
            # All minors anchored at a nonzero pivot vanish exactly when this
            # normalized joint law is the product of its own marginals.
            if (
                probability * pivot_mass
                != joints[left, pivot_right] * joints[pivot_left, right]
            ):
                raise _validation_error(
                    "convolution joint masses must form a product measure"
                )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        distribution: FiniteRationalDistribution,
        contributions: tuple[FiniteConvolutionContribution, ...],
    ) -> Self:
        return cls.model_construct(
            distribution=distribution,
            contributions=contributions,
            independence="PRODUCT_MEASURE",
        )


__all__ = [
    "MAX_FINITE_CONVOLUTION_OUTPUT_ATOMS",
    "MAX_FINITE_CONVOLUTION_PAIRS",
    "MAX_FINITE_CONVOLUTION_POWER",
    "MAX_FINITE_DISTRIBUTION_ATOMS",
    "MAX_FINITE_DISTRIBUTION_SUM_DIGITS",
    "MAX_FINITE_INPUT_ATOMS",
    "FiniteConditionRequest",
    "FiniteConditionResult",
    "FiniteConditionalContribution",
    "FiniteConvolutionContribution",
    "FiniteConvolutionPeakResult",
    "FiniteConvolutionPowerRequest",
    "FiniteConvolutionPowerResult",
    "FiniteConvolutionRequest",
    "FiniteConvolutionResult",
    "FiniteDistributionAtom",
    "FiniteEventProbabilityResult",
    "FiniteEventRequest",
    "FinitePushforwardContribution",
    "FinitePushforwardMapEntry",
    "FinitePushforwardRequest",
    "FinitePushforwardResult",
    "FiniteRationalDistribution",
    "FiniteRawMomentContribution",
    "FiniteRawMomentRequest",
    "FiniteRawMomentResult",
    "require_input_distribution",
]
