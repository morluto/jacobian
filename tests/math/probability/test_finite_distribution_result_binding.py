"""Defining-invariant tests for trusted finite-distribution producers."""

from __future__ import annotations

from fractions import Fraction

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.probability._distribution import (
    FiniteConditionResult,
    FiniteConvolutionResult,
    FiniteDistributionAtom,
    FiniteEventProbabilityResult,
    FinitePushforwardMapEntry,
    FinitePushforwardResult,
    FiniteRationalDistribution,
    FiniteRawMomentResult,
)
from jacobian.math.probability.operations import (
    condition,
    convolution,
    event_probability,
    pushforward,
    raw_moment,
)


def _q(numerator: int, denominator: int = 1) -> CanonicalRational:
    return CanonicalRational(num=numerator, den=denominator)


def _distribution() -> FiniteRationalDistribution:
    return FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(value=_q(0), probability=_q(1, 3)),
            FiniteDistributionAtom(value=_q(2), probability=_q(2, 3)),
        )
    )


def test_raw_moment_producer_satisfies_its_contribution_identity() -> None:
    source = _distribution()
    result = raw_moment(source.atoms, 2)
    assert all(
        item.powered_value.as_fraction() == item.value.as_fraction() ** result.order
        and item.contribution.as_fraction()
        == item.probability.as_fraction() * item.powered_value.as_fraction()
        for item in result.contributions
    )
    assert result.moment.as_fraction() == sum(
        (item.contribution.as_fraction() for item in result.contributions),
        start=0,
    )


def test_raw_moment_accepts_low_order_two_hundred_digit_probabilities() -> None:
    denominator = 10**200 + 1
    atoms = (
        FiniteDistributionAtom(value=_q(0), probability=_q(1, denominator)),
        FiniteDistributionAtom(value=_q(1), probability=_q(1, denominator)),
        FiniteDistributionAtom(
            value=_q(2), probability=_q(denominator - 2, denominator)
        ),
    )

    result = raw_moment(atoms, 1)

    assert result.moment.as_fraction() == Fraction(2 * denominator - 3, denominator)


def test_condition_producer_binds_distribution_to_contributions() -> None:
    source = _distribution()
    result = condition(source, (_q(0), _q(2)))
    event_probability = result.event_probability.as_fraction()
    assert all(
        item.conditioned_probability.as_fraction()
        == item.source_probability.as_fraction() / event_probability
        for item in result.contributions
    )
    assert tuple(
        (atom.value, atom.probability) for atom in result.distribution.atoms
    ) == tuple(
        (item.value, item.conditioned_probability) for item in result.contributions
    )


def test_pushforward_producer_aggregates_its_contributions() -> None:
    source = _distribution()
    result = pushforward(
        source,
        (
            FinitePushforwardMapEntry(source=_q(0), target=_q(1)),
            FinitePushforwardMapEntry(source=_q(2), target=_q(1)),
        ),
    )
    expected: dict[Fraction, Fraction] = {}
    for item in result.contributions:
        target = item.target.as_fraction()
        expected[target] = expected.get(target, 0) + item.probability.as_fraction()
    assert {
        atom.value.as_fraction(): atom.probability.as_fraction()
        for atom in result.distribution.atoms
    } == expected


def test_convolution_support_collisions_at_the_output_boundary() -> None:
    def uniform(count: int, stride: int) -> FiniteRationalDistribution:
        return FiniteRationalDistribution(
            atoms=tuple(
                FiniteDistributionAtom(
                    value=_q(index * stride), probability=_q(1, count)
                )
                for index in range(count)
            )
        )

    left = uniform(16, 1)
    for stride in (1, 14, 15, 16, 17):
        right = uniform(17, stride)
        if stride >= 16:
            with pytest.raises(OperationDomainValidationError, match="256-atom"):
                convolution(left, right)
            continue
        result = convolution(left, right)
        # Each right atom translates an interval of 16 consecutive integers.
        masses = {
            Fraction(t): Fraction(
                sum(0 <= t - j * stride < 16 for j in range(17)), 16 * 17
            )
            for t in range(16 * stride + 16)
        }
        assert [
            (atom.value.as_fraction(), atom.probability.as_fraction())
            for atom in result.distribution.atoms
        ] == list(masses.items())
        assert [
            (
                c.left_value.as_fraction(),
                c.right_value.as_fraction(),
                c.sum_value.as_fraction(),
                c.probability.as_fraction(),
            )
            for c in result.contributions
        ] == [
            (
                Fraction(i),
                Fraction(j * stride),
                Fraction(i + j * stride),
                Fraction(1, 272),
            )
            for i in range(16)
            for j in range(17)
        ]


@pytest.mark.parametrize("negative", [1, 3, 17])
def test_native_event_probability_rejects_normalized_signed_mass(negative: int) -> None:
    source = _distribution()
    forged = source.model_copy(
        update={
            "atoms": tuple(
                atom.model_copy(update={"probability": _q(mass)})
                for atom, mass in zip(
                    source.atoms, (-negative, 1 + negative), strict=True
                )
            )
        }
    )
    with pytest.raises(OperationDomainValidationError, match="nonnegative"):
        event_probability(forged, (_q(0),))


def test_normalization_is_admitted_by_consuming_operations() -> None:
    malformed = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(value=_q(0), probability=_q(1, 2)),
            FiniteDistributionAtom(value=_q(2), probability=_q(1, 3)),
        )
    )
    with pytest.raises(OperationDomainValidationError):
        condition(malformed, (_q(0),))


def test_exact_lcm_is_measured_before_rejecting_the_boundary() -> None:
    """An in-envelope normalized law is admitted at the digit boundary.

    With ``g = 2*10**99+3`` and ``a = 6*10**411+3`` the merged denominator is
    exactly 512 digits, while a bit-length estimate reports 513.
    """
    from jacobian.math.probability._distribution import _bounded_fraction_sum
    from jacobian.math.probability._models import MAX_RESULT_RATIONAL_DIGITS

    g = 2 * 10**99 + 3
    a = 6 * 10**411 + 3
    limit = g * a
    merged = 5 * limit
    assert len(str(merged)) == MAX_RESULT_RATIONAL_DIGITS
    values = (
        Fraction(1, limit),
        Fraction(1, 5 * g),
        1 - Fraction(1, limit) - Fraction(1, 5 * g),
    )
    assert _bounded_fraction_sum(values, label="boundary law") == 1


@pytest.mark.parametrize("p", [Fraction(1, 3), Fraction(1, 2), Fraction(3, 4)])
@pytest.mark.parametrize(
    "operation", ["moment", "event", "condition", "pushforward", "convolution"]
)
def test_finite_distribution_result_decoding_binds_retained_rows(
    p: Fraction, operation: str
) -> None:
    import json

    from pydantic import ValidationError

    source = FiniteRationalDistribution(
        atoms=tuple(
            FiniteDistributionAtom(
                value=_q(value), probability=_q(mass.numerator, mass.denominator)
            )
            for value, mass in ((-1, p), (2, 1 - p))
        )
    )
    result: (
        FiniteRawMomentResult
        | FiniteEventProbabilityResult
        | FiniteConditionResult
        | FinitePushforwardResult
        | FiniteConvolutionResult
    )
    if operation == "moment":
        result = raw_moment(source.atoms, 3)
        assert result.moment.as_fraction() == 8 - 9 * p
        payload = result.model_dump(mode="json")
        payload["contributions"][0]["contribution"] = {"num": "0", "den": "1"}
    elif operation == "event":
        result = event_probability(source, (_q(-1),))
        assert result.event_probability.as_fraction() == p
        payload = result.model_dump(mode="json")
        payload["event_probability"] = {"num": "1", "den": "1"}
    elif operation == "condition":
        result = condition(source, (_q(-1), _q(2)))
        assert result.distribution == source
        payload = result.model_dump(mode="json")
        payload["contributions"][0]["conditioned_probability"] = {
            "num": "1",
            "den": "1",
        }
    elif operation == "pushforward":
        result = pushforward(
            source,
            tuple(
                FinitePushforwardMapEntry(source=value, target=_q(0))
                for value in (_q(-1), _q(2))
            ),
        )
        assert result.distribution.atoms[0].probability.as_fraction() == 1
        payload = result.model_dump(mode="json")
        payload["contributions"][0]["target"] = {"num": "1", "den": "1"}
    else:
        result = convolution(source, source)
        assert result.distribution.atoms[0].probability.as_fraction() == p * p
        payload = result.model_dump(mode="json")
        # Swap the off-diagonal joint mass while preserving every sum and output atom.
        rows = payload["contributions"]
        rows[1]["probability"] = {"num": "0", "den": "1"}
        mass = 2 * p * (1 - p)
        rows[2]["probability"] = {
            "num": str(mass.numerator),
            "den": str(mass.denominator),
        }
    assert type(result).model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        type(result).model_validate_json(json.dumps(payload))
