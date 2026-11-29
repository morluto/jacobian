"""Tests for exact Poisson-binomial count distributions."""

import json
from fractions import Fraction
from itertools import product
from math import prod

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.probability.stochastic_processes import (
    poisson_binomial,
    verify_poisson_binomial,
)
from jacobian.math.probability.stochastic_processes._poisson_binomial_models import (
    PoissonBinomialRequest,
    PoissonBinomialResult,
)
from jacobian.math.probability.stochastic_processes._tools import (
    compute_poisson_binomial,
)


def test_count_law_matches_independent_bernoulli_trials() -> None:
    grid = (Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1))
    for size in range(1, 4):
        for probabilities in product(grid, repeat=size):
            request = PoissonBinomialRequest(
                probabilities=tuple(map(CanonicalRational.from_fraction, probabilities))
            )
            masses = [Fraction(0)] * (size + 1)
            for outcome in product((0, 1), repeat=size):
                masses[sum(outcome)] += prod(
                    p if success else 1 - p
                    for p, success in zip(probabilities, outcome, strict=True)
                )

            result = compute_poisson_binomial(request)
            distribution = poisson_binomial(request.probabilities)
            assert distribution == result.count_distribution
            assert [
                (atom.value.as_fraction(), atom.probability.as_fraction())
                for atom in distribution.atoms
            ] == [(Fraction(index), mass) for index, mass in enumerate(masses)]
            assert verify_poisson_binomial(result)

            # Move positive mass to a different count, preserving support and total.
            donor = next(index for index, mass in enumerate(masses) if mass)
            delta = masses[donor] / 2
            masses[donor] -= delta
            masses[(donor + 1) % len(masses)] += delta
            payload = result.model_dump(mode="json")
            for atom, mass in zip(
                payload["count_distribution"]["atoms"], masses, strict=True
            ):
                atom["probability"] = CanonicalRational.from_fraction(mass).model_dump(
                    mode="json"
                )
            assert not verify_poisson_binomial(
                PoissonBinomialResult.model_validate_json(json.dumps(payload))
            )


def test_native_admission_rejects_probabilities_outside_the_unit_interval() -> None:
    with pytest.raises(ValueError, match="closed unit interval"):
        poisson_binomial((CanonicalRational.from_integer_ratio(-1, 2),))
    with pytest.raises(ValueError, match="closed unit interval"):
        poisson_binomial((CanonicalRational.from_integer_ratio(2, 1),))


def test_operation_admission_uses_the_typed_domain_error() -> None:
    request = PoissonBinomialRequest(
        probabilities=(CanonicalRational.from_integer_ratio(-1, 2),)
    )

    with pytest.raises(OperationDomainValidationError) as caught:
        compute_poisson_binomial(request)

    assert caught.value.errors()[0]["loc"] == ("probabilities",)


def test_native_admission_rejects_result_digit_growth_before_execution() -> None:
    denominator = 10**97 + 3
    with pytest.raises(ValueError, match="exact result digit budget"):
        poisson_binomial((CanonicalRational(num=1, den=denominator),) * 45)


def test_native_result_probabilities_compose_into_request() -> None:
    result = compute_poisson_binomial(
        PoissonBinomialRequest(
            probabilities=(
                CanonicalRational.from_integer_ratio(1, 2),
                CanonicalRational.from_integer_ratio(1, 3),
            )
        )
    )

    composed = compute_poisson_binomial(
        PoissonBinomialRequest(probabilities=result.probabilities)
    )

    assert composed == result


def test_serialized_result_probabilities_compose_into_request() -> None:
    result = compute_poisson_binomial(
        PoissonBinomialRequest(
            probabilities=(CanonicalRational.from_integer_ratio(1, 2),)
        )
    )
    payload = {"probabilities": result.model_dump(mode="json")["probabilities"]}

    request = PoissonBinomialRequest.model_validate_json(json.dumps(payload))

    assert request.probabilities == result.probabilities


def test_result_distribution_round_trips_into_finite_raw_moment() -> None:
    result = compute_poisson_binomial(
        PoissonBinomialRequest(
            probabilities=(
                CanonicalRational.from_integer_ratio(1, 2),
                CanonicalRational.from_integer_ratio(1, 3),
            )
        )
    )
    restored = type(result).model_validate_json(result.model_dump_json())

    from jacobian.math.probability.operations import raw_moment

    moment = raw_moment(restored.count_distribution.atoms, 1)
    assert moment.moment.as_fraction() == Fraction(5, 6)


def test_result_requires_a_nonempty_bernoulli_source() -> None:
    with pytest.raises(ValidationError) as caught:
        PoissonBinomialResult.model_validate_json(
            json.dumps(
                {
                    "probabilities": [],
                    "count_distribution": {
                        "atoms": [
                            {
                                "value": {"num": "0", "den": "1"},
                                "probability": {"num": "1", "den": "1"},
                            }
                        ]
                    },
                }
            )
        )
    assert caught.value.errors()[0]["loc"] == ("probabilities",)
