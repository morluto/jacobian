"""Exact contract tests for rational Hermite reduction."""

from __future__ import annotations

import json

import pytest
from sympy import Symbol, cancel, diff

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math import polynomials
from jacobian.math.polynomials._conversions import (
    rational_function_from_sympy,
    rational_function_to_sympy,
)
from jacobian.math.polynomials.rational_functions._models import (
    HermiteReductionRequest,
    HermiteReductionResult,
)
from jacobian.math.polynomials.rational_functions._tools import (
    TOOLS,
    compute_hermite_reduction,
)
from jacobian.math.polynomials.rational_functions.operations import (
    partial_fractions,
    verify_hermite_reduction,
    verify_partial_fractions,
)
from jacobian.math.polynomials.values import (
    RationalFunction,
    require_canonical_rational_function,
)

x = Symbol("x")


def _request(expression: object) -> HermiteReductionRequest:
    return HermiteReductionRequest(
        function=rational_function_from_sympy(expression, ("x",))
    )


@pytest.mark.parametrize(
    ("expression", "status"),
    [
        (x**2 + 1, "RATIONAL_PRIMITIVE"),
        (1 / (x - 1) ** 2, "RATIONAL_PRIMITIVE"),
        (1 / (x - 1), "NO_RATIONAL_PRIMITIVE"),
        (1 / (x**2 + 1), "NO_RATIONAL_PRIMITIVE"),
        (1 / ((x - 1) ** 2 * (x + 1)), "NO_RATIONAL_PRIMITIVE"),
    ],
)
def test_hermite_reduction_reconstructs_source(
    expression: object,
    status: str,
) -> None:
    result = compute_hermite_reduction(_request(expression))

    rational_part = rational_function_to_sympy(result.rational_part)
    remainder = rational_function_to_sympy(result.remainder)
    assert cancel(diff(rational_part, x) + remainder - expression) == 0
    assert result.rational_primitive_status == status
    assert (result.rational_primitive is not None) == (status == "RATIONAL_PRIMITIVE")


def test_native_hermite_reduction_uses_canonical_polynomial_owner() -> None:
    function = rational_function_from_sympy(1 / (x - 1) ** 2, ("x",))

    rational_part, remainder = polynomials.hermite_reduction(function)

    assert cancel(rational_function_to_sympy(rational_part) + 1 / (x - 1)) == 0
    assert not remainder.numerator.terms


@pytest.mark.parametrize("alias", [True, 1.0])
def test_hermite_claim_verifies_only_native_exact_components(alias: object) -> None:
    result = compute_hermite_reduction(_request(1))
    decoded = HermiteReductionResult.model_validate_json(result.model_dump_json())
    assert verify_hermite_reduction(decoded)
    term = decoded.rational_part.numerator.terms[0]
    for row in (
        term.model_copy(update={"exponents": (alias,)}),
        term.model_copy(
            update={"coefficient": term.coefficient.model_copy(update={"num": alias})}
        ),
    ):
        part = decoded.rational_part.model_copy(
            update={
                "numerator": decoded.rational_part.numerator.model_copy(
                    update={"terms": (row,)}
                )
            }
        )
        assert not verify_hermite_reduction(
            decoded.model_copy(
                update={"rational_part": part, "rational_primitive": part}
            )
        )
    assert not verify_hermite_reduction(
        decoded.model_copy(update={"remainder": decoded.rational_part})
    )


def test_reduction_verifiers_reject_missing_and_malformed_retained_source() -> None:
    source = _request(1).function
    term = source.numerator.terms[0]
    wrong_exponent = source.model_copy(
        update={
            "numerator": source.numerator.model_copy(
                update={"terms": (term.model_copy(update={"exponents": (False,)}),)}
            )
        }
    )
    hermite = compute_hermite_reduction(HermiteReductionRequest(function=source))
    partial = partial_fractions(source)
    assert not verify_hermite_reduction(type(hermite).model_construct())
    assert not verify_partial_fractions(type(partial).model_construct())
    for bad in (None, wrong_exponent):
        assert not verify_hermite_reduction(
            hermite.model_copy(update={"function": bad})
        )
        assert not verify_partial_fractions(
            partial.model_copy(update={"function": bad})
        )


def test_hermite_reduction_uses_zero_integration_constant() -> None:
    result = compute_hermite_reduction(_request(x**2 + 1))

    assert (
        cancel(rational_function_to_sympy(result.rational_part) - (x**3 / 3 + x)) == 0
    )
    assert not result.remainder.numerator.terms


def test_adding_exact_derivative_preserves_remainder() -> None:
    source = compute_hermite_reduction(_request(1 / (x - 1)))
    translated = compute_hermite_reduction(
        _request(1 / (x - 1) + diff(-1 / (x + 1), x))
    )

    assert translated.remainder == source.remainder
    assert (
        cancel(
            rational_function_to_sympy(translated.rational_part)
            - rational_function_to_sympy(source.rational_part)
            + 1 / (x + 1)
        )
        == 0
    )


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (x**64, "numerator exponent"),
        (1 / (x**4 + 1), "denominator exponent"),
        (100 / (x + 1), "numerator coefficient"),
    ],
)
def test_request_rejects_above_conservative_work_envelope(
    expression: object,
    message: str,
) -> None:
    request = _request(expression)
    with pytest.raises(OperationDomainValidationError, match=message):
        compute_hermite_reduction(request)


def test_native_api_rejects_before_backend_result_growth() -> None:
    denominator = 10**128 - 1
    function = rational_function_from_sympy(x**64 / denominator, ("x",))

    with pytest.raises(ValueError, match="Hermite-reduction numerator"):
        polynomials.hermite_reduction(function)


def test_request_rejects_multivariate_function() -> None:
    y = Symbol("y")
    function = rational_function_from_sympy(x + y, ("x", "y"))

    request = HermiteReductionRequest(function=function)
    with pytest.raises(OperationDomainValidationError):
        compute_hermite_reduction(request)


def test_nonreduced_request_parses_then_owner_admission_rejects_it() -> None:
    function = RationalFunction.model_validate_json(
        json.dumps(
            {
                "variables": ["x"],
                "numerator": {
                    "terms": [
                        {
                            "coefficient": {"num": "1", "den": "1"},
                            "exponents": [1],
                        }
                    ]
                },
                "denominator": {
                    "terms": [
                        {
                            "coefficient": {"num": "1", "den": "1"},
                            "exponents": [1],
                        }
                    ]
                },
            }
        )
    )
    request = HermiteReductionRequest(function=function)

    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_hermite_reduction(request)
    assert exc_info.value.errors()[0]["type"] == "polynomial.not_coprime"


def test_result_round_trip_remains_canonical_for_the_next_consumer() -> None:
    result = compute_hermite_reduction(_request(1 / (x - 1) ** 2))
    parsed = type(result).model_validate_json(result.model_dump_json())

    assert (
        require_canonical_rational_function(parsed.rational_part)
        is parsed.rational_part
    )
    assert require_canonical_rational_function(parsed.remainder) is parsed.remainder


def test_example_description_states_input_preconditions() -> None:
    """The published example teaches the canonical QQ(x) wire contract."""

    tool = next(
        candidate
        for candidate in TOOLS
        if candidate.operation_id == "rational_function.hermite_reduction.compute"
    )
    assert "envelope admits numerator degree 6" in tool.description.lower()
    for example_spec in tool.examples:
        text = str(example_spec.description).lower()
        assert "canonical univariate qq(x)" in text
        assert "one variable x" in text
        assert "numerator degree" in text
        assert "denominator degree" in text
        assert "two-digit rational coefficient components" in text


def test_request_accepts_repeated_pole_work_envelope_boundary() -> None:
    numerator = sum((99 - exponent) * x**exponent for exponent in range(7))
    result = compute_hermite_reduction(_request(numerator / (x - 3) ** 3))

    rational_part = rational_function_to_sympy(result.rational_part)
    remainder = rational_function_to_sympy(result.remainder)
    assert cancel(diff(rational_part, x) + remainder - numerator / (x - 3) ** 3) == 0
    for value in (result.rational_part, result.remainder):
        for polynomial in (value.numerator, value.denominator):
            for term in polynomial.terms:
                coefficient = term.coefficient
                assert abs(coefficient.num) < 10**128
                assert coefficient.den < 10**128


def test_polynomial_hermite_reduction_admits_three_digit_constant() -> None:
    result = compute_hermite_reduction(_request(100))
    assert rational_function_to_sympy(result.rational_part) == 100 * x
    assert verify_hermite_reduction(
        HermiteReductionResult.model_validate_json(result.model_dump_json())
    )


def test_hermite_verifier_preserves_nonpolynomial_resource_refusal() -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError

    function = rational_function_from_sympy(100 / (x**2 + 1), ("x",))
    claim = HermiteReductionResult(
        function=function,
        rational_part=rational_function_from_sympy(0, ("x",)),
        remainder=function,
        rational_primitive_status="NO_RATIONAL_PRIMITIVE",
        rational_primitive=None,
    )
    with pytest.raises(OperationResourceAdmissionError):
        verify_hermite_reduction(
            HermiteReductionResult.model_validate_json(claim.model_dump_json())
        )


@pytest.mark.parametrize(
    "expression",
    [100 * x**6, sum((10**126 + degree) * x**degree for degree in range(7))],
)
def test_degree_six_polynomial_primitive_round_trips(expression: object) -> None:
    result = compute_hermite_reduction(_request(expression))
    parsed = HermiteReductionResult.model_validate_json(result.model_dump_json())
    primitive = rational_function_to_sympy(parsed.rational_part)

    assert max(term.exponents[0] for term in parsed.rational_part.numerator.terms) == 7
    assert len(parsed.rational_part.numerator.terms) <= 7
    assert primitive.subs(x, 0) == 0
    assert cancel(diff(primitive, x) - expression) == 0
    assert verify_hermite_reduction(parsed)
