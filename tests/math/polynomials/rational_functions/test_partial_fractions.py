"""Exact contract tests for rational partial-fraction decomposition."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest
from pydantic import ValidationError
from sympy import Poly, Rational, Symbol, cancel

from jacobian.math.polynomials import rational_partial_fraction_decomposition
from jacobian.math.polynomials._conversions import (
    rational_function_from_sympy,
    rational_polynomial_from_sympy,
    rational_polynomial_to_sympy,
)
from jacobian.math.polynomials.rational_functions._models import (
    PartialFractionsRequest,
    PartialFractionsResult,
    PartialFractionTerm,
)
from jacobian.math.polynomials.rational_functions._tools import (
    TOOLS,
)
from jacobian.math.polynomials.rational_functions.operations import (
    partial_fractions,
    verify_partial_fractions,
)
from jacobian.math.polynomials.rational_functions.structured_models import (
    RationalPrimitiveResult,
)
from jacobian.math.polynomials.values import RationalPolynomial

x = Symbol("x")


def _decompose(expression: object) -> PartialFractionsResult:
    function = rational_function_from_sympy(expression, ("x",))
    return partial_fractions(function)


def _term_key(term: PartialFractionTerm) -> tuple[str, int]:
    return (str(rational_polynomial_to_sympy(term.factor).as_expr()), term.exponent)


def _terms_by_pole(result: PartialFractionsResult) -> dict[tuple[str, int], Poly]:
    return {
        _term_key(term): rational_polynomial_to_sympy(term.numerator)
        for term in result.terms
    }


def test_repeated_pole_known_answer() -> None:
    expression = 1 / ((x - 1) ** 2 * (x + 1))

    result = _decompose(expression)

    assert rational_polynomial_to_sympy(result.polynomial_part).as_expr() == 0
    assert {
        (str(rational_polynomial_to_sympy(factor.factor).as_expr()), factor.exponent)
        for factor in result.factors
    } == {("x - 1", 2), ("x + 1", 1)}
    assert _terms_by_pole(result) == {
        ("x - 1", 1): Poly(Rational(-1, 4), x, domain="QQ"),
        ("x - 1", 2): Poly(Rational(1, 2), x, domain="QQ"),
        ("x + 1", 1): Poly(Rational(1, 4), x, domain="QQ"),
    }
    assert result.hermite_agreement


def test_decomposition_reconstructs_source_by_common_denominator() -> None:
    expression = 1 / ((x - 1) ** 2 * (x + 1))

    result = _decompose(expression)

    assert result.reconstructed == result.function
    replayed = rational_polynomial_to_sympy(result.polynomial_part).as_expr()
    for term in result.terms:
        replayed += rational_polynomial_to_sympy(term.numerator).as_expr() / (
            rational_polynomial_to_sympy(term.factor).as_expr() ** term.exponent
        )
    assert cancel(replayed - expression) == 0


@pytest.mark.parametrize("scale", [-3, 2])
@pytest.mark.parametrize("denominator", [1, 2, 3, 5])
def test_common_factors_and_units_preserve_rational_quotients(
    scale: int, denominator: int
) -> None:
    def polynomial(expression: object) -> RationalPolynomial:
        return rational_polynomial_from_sympy(Poly(expression, x, domain="QQ"), ("x",))

    # Q + 1/(x - 1) must retain the same quotient and unit residue after
    # multiplying both inputs by any nonzero scalar and common polynomial.
    common = scale * denominator * (x - 2)
    for quotient in (Rational(1, denominator), x**2 + x + Rational(1, denominator)):
        numerator = quotient * (x - 1) + 1
        result = rational_partial_fraction_decomposition(
            polynomial(common * numerator), polynomial(common * (x - 1))
        )
        assert result.polynomial_part == polynomial(quotient)
        (term,) = result.terms
        assert term.numerator == polynomial(1)
        assert term.denominator_factor == polynomial(x - 1)
        assert term.denominator_exponent == 1
        assert result.reconstruction_numerator == polynomial(numerator)
        assert result.reconstruction_denominator == polynomial(x - 1)

        profile = _decompose(quotient + 1 / (x - 1))
        assert profile.polynomial_part == result.polynomial_part
        (pole,) = profile.terms
        assert (pole.numerator, pole.factor, pole.exponent) == (
            polynomial(1),
            polynomial(x - 1),
            1,
        )


def test_irreducible_quadratic_is_not_split_into_roots() -> None:
    result = _decompose(1 / ((x**2 + 1) * (x + 1)))

    assert {
        (str(rational_polynomial_to_sympy(factor.factor).as_expr()), factor.exponent)
        for factor in result.factors
    } == {("x**2 + 1", 1), ("x + 1", 1)}
    assert result.hermite_agreement


def test_polynomial_input_is_pure_polynomial_part() -> None:
    result = _decompose(2)

    assert rational_polynomial_to_sympy(result.polynomial_part).as_expr() == 2
    assert result.terms == ()
    assert result.factors == ()
    assert result.reconstructed == result.function


def test_serialized_claim_is_source_bound_and_verifiable() -> None:
    result = _decompose(1 / ((x - 1) ** 2 * (x + 1)))
    decoded = PartialFractionsResult.model_validate_json(result.model_dump_json())

    assert verify_partial_fractions(decoded)

    forged_terms = tuple(
        term.model_copy(update={"numerator": term.numerator}) for term in decoded.terms
    )
    swapped = (forged_terms[1], forged_terms[0], *forged_terms[2:])
    forged = decoded.model_copy(update={"terms": swapped})
    assert not verify_partial_fractions(forged)


def test_partial_fraction_claim_uses_typed_exponents_and_agreement() -> None:
    profile = _decompose(1 / x)
    (factor,) = profile.factors
    (term,) = profile.terms
    for alias in (True, 1.0, Fraction(1)):
        for update in (
            {"terms": (term.model_copy(update={"exponent": alias}),)},
            {"factors": (factor.model_copy(update={"exponent": alias}),)},
        ):
            assert not verify_partial_fractions(profile.model_copy(update=update))
    assert not verify_partial_fractions(
        profile.model_copy(update={"hermite_agreement": 1})
    )


def test_contradictory_rational_primitive_state_is_rejected() -> None:
    function = rational_function_from_sympy(1 / (x - 1), ("x",))
    with pytest.raises(ValidationError):
        RationalPrimitiveResult(
            source=function,
            status="RATIONAL_PRIMITIVE",
            rational_part=function,
            remainder=function,
        )
    payload = {
        "source": function.model_dump(mode="json"),
        "status": "RATIONAL_PRIMITIVE",
        "rational_part": function.model_dump(mode="json"),
        "remainder": function.model_dump(mode="json"),
    }
    with pytest.raises(ValidationError):
        RationalPrimitiveResult.model_validate_json(json.dumps(payload))


def test_published_example_reconstructs_the_function() -> None:
    tool = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "rational_function.partial_fractions.compute"
    )

    example_request = PartialFractionsRequest.model_validate_json(
        json.dumps(dict(tool.examples[0].input))
    )
    result = tool.run(example_request)
    assert isinstance(result, PartialFractionsResult)
    assert result.reconstructed == result.function
