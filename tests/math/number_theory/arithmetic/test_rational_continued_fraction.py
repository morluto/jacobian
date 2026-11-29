"""Regression tests for canonical rational continued fractions (#2312)."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import product
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.number_theory.arithmetic import (
    continued_fraction as native_expansion,
)
from jacobian.math.number_theory.arithmetic import verify_continued_fraction
from jacobian.math.number_theory.arithmetic._rational_models import (
    MAX_RATIONAL_CONTINUED_FRACTION_TERMS,
    RationalContinuedFractionResult,
    RationalValueRequest,
)
from jacobian.math.number_theory.arithmetic._rationals import continued_fraction


def _request(num: int, den: int) -> RationalValueRequest:
    return RationalValueRequest(value=CanonicalRational(num=num, den=den))


@pytest.mark.parametrize("length", range(1, 5))
def test_producer_recovers_canonical_coefficients_and_honors_term_limit(
    length: int,
) -> None:
    for head in range(-3, 4):
        for tail in product((1, 2, 3), repeat=length - 1):
            if tail and tail[-1] == 1:
                continue
            coefficients = (head, *tail)
            value = Fraction(coefficients[-1])
            for term in reversed(coefficients[:-1]):
                value = term + 1 / value
            request = _request(value.numerator, value.denominator)
            result = continued_fraction(request)
            assert result.terms == coefficients
            assert result.value == request.value
            assert verify_continued_fraction(
                RationalContinuedFractionResult.model_validate_json(
                    result.model_dump_json()
                )
            )
            assert native_expansion(value, max_terms=length) == coefficients
            with pytest.raises(OperationDomainValidationError) as raised:
                native_expansion(value, max_terms=length - 1)
            assert (
                raised.value.errors()[0]["type"]
                == "arithmetic.continued_fraction_terms_exceed_limit"
            )


@pytest.mark.parametrize("limit", [-1, 2.5, True, False])
def test_native_limit_requires_a_nonnegative_integer(limit: Any) -> None:
    with pytest.raises(OperationDomainValidationError) as raised:
        native_expansion(Fraction(7, 3), max_terms=limit)
    assert raised.value.errors()[0]["loc"] == ("max_terms",)


@pytest.mark.parametrize("value", [0.1, "3/2", True])
def test_native_arithmetic_requires_an_exact_rational(value: Any) -> None:
    with pytest.raises(OperationDomainValidationError) as raised:
        native_expansion(value)
    assert raised.value.errors()[0]["type"] == "arithmetic.invalid_rational"


@pytest.mark.parametrize("term", [True, 1.0])
def test_verifier_rejects_noninteger_quotients_equal_to_one(term: Any) -> None:
    claim = continued_fraction(_request(3, 2))
    assert not verify_continued_fraction(claim.model_copy(update={"terms": (term, 2)}))


def test_two_representation_boundary_is_canonical() -> None:
    """The expansion never ends in 1; the merged form is the accepted one."""

    result = continued_fraction(_request(7, 3))
    assert result.terms[-1] != 1
    with pytest.raises(ValidationError) as exc_info:
        RationalContinuedFractionResult(
            value=CanonicalRational(num=7, den=3),
            terms=(2, 2, 1),
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "arithmetic.continued_fraction_trailing_one"
    )


def test_result_rejects_nonpositive_tail_term() -> None:
    with pytest.raises(ValidationError) as exc_info:
        RationalContinuedFractionResult(
            value=CanonicalRational(num=7, den=3),
            terms=(0, 0),
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "arithmetic.continued_fraction_nonpositive_term"
    )


def test_consumer_rejects_terms_for_a_different_rational() -> None:
    claim = RationalContinuedFractionResult.model_validate_json(
        json.dumps({"value": {"num": "7", "den": "3"}, "terms": ["2", "2"]})
    )
    assert not verify_continued_fraction(claim)


def test_producer_rejects_expansion_beyond_result_term_bound() -> None:
    previous, current = 0, 1
    for _ in range(MAX_RATIONAL_CONTINUED_FRACTION_TERMS + 2):
        previous, current = current, previous + current

    with pytest.raises(OperationDomainValidationError) as exc_info:
        continued_fraction(_request(current, previous))

    assert exc_info.value.errors() == (
        {
            "loc": ("value",),
            "type": "arithmetic.continued_fraction_terms_exceed_limit",
            "msg": (
                "continued fraction exceeds the "
                f"{MAX_RATIONAL_CONTINUED_FRACTION_TERMS}-term result bound"
            ),
        },
    )
