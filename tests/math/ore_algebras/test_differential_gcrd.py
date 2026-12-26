"""Exact order-one GCRD fixtures and ambient Ore identities."""

from collections.abc import Mapping
from fractions import Fraction
from itertools import product

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.ore_algebras._models import (
    DifferentialOreOperator,
    DifferentialOreTerm,
)
from jacobian.math.ore_algebras.differential_gcrd._models import (
    DifferentialOperatorGCRDResult,
)
from jacobian.math.ore_algebras.differential_gcrd.operations import (
    differential_operator_gcrd,
)
from jacobian.math.ore_algebras.operations import differential_operator_multiply
from jacobian.math.polynomials.values import (
    RationalFunction,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


def _constant(value: Fraction | int) -> RationalFunction:
    scalar = CanonicalRational.from_fraction(Fraction(value))
    return RationalFunction(
        domain="QQ",
        variables=("x",),
        numerator=SparseRationalPolynomial(
            terms=(RationalPolynomialTerm(coefficient=scalar, exponents=(0,)),)
        ),
        denominator=SparseRationalPolynomial(
            terms=(
                RationalPolynomialTerm(
                    coefficient=CanonicalRational.from_fraction(Fraction(1)),
                    exponents=(0,),
                ),
            )
        ),
    )


def _operator(coefficients: Mapping[int, Fraction | int]) -> DifferentialOreOperator:
    return DifferentialOreOperator(
        variable="x",
        terms=tuple(
            DifferentialOreTerm(order=order, coefficient=_constant(value))
            for order, value in sorted(coefficients.items())
            if value
        ),
    )


def _linear(operator: DifferentialOreOperator) -> tuple[Fraction, Fraction]:
    assert operator.variable == "x" and operator.order <= 1
    coefficients = [Fraction(0), Fraction(0)]
    for term in operator.terms:
        (scalar,) = term.coefficient.numerator.terms
        assert scalar.exponents == (0,)
        assert term.coefficient.denominator == _UNIT
        coefficients[term.order] = scalar.coefficient.as_fraction()
    return coefficients[0], coefficients[1]


_UNIT = _constant(1).denominator


def _check_relations(result: DifferentialOperatorGCRDResult) -> None:
    assert (
        differential_operator_multiply(result.left_cofactor, result.divisor).product
        == result.left
    )
    assert (
        differential_operator_multiply(result.right_cofactor, result.divisor).product
        == result.right
    )
    a, b = _linear(
        differential_operator_multiply(result.bezout_left, result.left).product
    )
    c, d = _linear(
        differential_operator_multiply(result.bezout_right, result.right).product
    )
    assert (a + c, b + d) == _linear(result.divisor)


def _check_constant_identities(result: DifferentialOperatorGCRDResult) -> None:
    operators = (
        result.left,
        result.right,
        result.divisor,
        result.left_cofactor,
        result.right_cofactor,
        result.bezout_left,
        result.bezout_right,
    )
    coefficients = tuple(map(_linear, operators))
    if result.divisor.terms:
        assert coefficients[2][result.divisor.order] == 1
    # Constant coefficients commute with D. Three evaluations determine
    # each product exactly since its degree in D is at most two.
    for d in (-1, 0, 1):
        left, right, gcd, a, b, u, v = (c + m * d for c, m in coefficients)
        assert a * gcd == left and b * gcd == right
        assert u * left + v * right == gcd


def test_coprime_first_order_operators_have_exact_bezout_identity() -> None:
    result = differential_operator_gcrd(
        _operator({1: 1, 0: 1}), _operator({1: 1, 0: -1})
    )

    assert result.divisor == _operator({0: 1})
    assert result.bezout_left == _operator({0: Fraction(1, 2)})
    assert result.bezout_right == _operator({0: Fraction(-1, 2)})
    _check_relations(result)


def test_shared_first_order_right_divisor_is_monic_and_maximal() -> None:
    left = _operator({1: 2, 0: 6})
    right = _operator({1: -3, 0: -9})
    result = differential_operator_gcrd(left, right)

    assert result.divisor == _operator({1: 1, 0: 3})
    assert result.left_cofactor == _operator({0: 2})
    assert result.right_cofactor == _operator({0: -3})
    _check_relations(result)


def test_small_rational_constant_family_replays_exact_gcd_and_bezout() -> None:
    operators = [_operator({}), _operator({1: 1})]
    scalars = (Fraction(-2), Fraction(-1, 2), Fraction(1), Fraction(3, 2))
    operators.extend(_operator({0: scalar}) for scalar in scalars)
    operators.extend(
        _operator({1: leading, 0: constant})
        for leading, constant in product(
            (Fraction(-2), Fraction(1), Fraction(3, 2)), scalars
        )
    )

    for left, right in product(operators, repeat=2):
        result = differential_operator_gcrd(left, right)
        assert (result.left, result.right) == (left, right)
        _check_constant_identities(result)
        if left in operators[:2] and right in operators[:2]:
            _check_relations(result)


def test_nonconstant_or_higher_order_inputs_are_outside_the_slice() -> None:
    x = RationalFunction(
        domain="QQ",
        variables=("x",),
        numerator=SparseRationalPolynomial(
            terms=(
                RationalPolynomialTerm(
                    coefficient=CanonicalRational.from_fraction(Fraction(1)),
                    exponents=(1,),
                ),
            )
        ),
        denominator=_constant(1).denominator,
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        differential_operator_gcrd(
            DifferentialOreOperator(
                variable="x",
                terms=(DifferentialOreTerm(order=0, coefficient=x),),
            ),
            _operator({1: 1}),
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.differential_gcrd_constant_coefficients"
    )

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        differential_operator_gcrd(_operator({2: 1}), _operator({1: 1}))
    assert exc_info.value.errors()[0]["type"] == "ore_algebra.differential_gcrd_order"


def test_large_inputs_with_small_exact_outputs_are_accepted() -> None:
    result = differential_operator_gcrd(
        _operator({1: 1, 0: 10**20}),
        _operator({1: 1, 0: 10**20 + 1}),
    )
    assert result.divisor == _operator({0: 1})
    _check_relations(result)


def test_twenty_digit_inputs_remain_composable_with_bounded_outputs() -> None:
    result = differential_operator_gcrd(
        _operator({1: 1, 0: 10**19}), _operator({1: 1, 0: -(10**19)})
    )

    assert result.divisor == _operator({0: 1})
    _check_relations(result)
    assert all(
        max(
            len(str(abs(term.coefficient.numerator.terms[0].coefficient.num))),
            len(str(term.coefficient.numerator.terms[0].coefficient.den)),
        )
        <= 64
        for operator in (
            result.divisor,
            result.left_cofactor,
            result.right_cofactor,
            result.bezout_left,
            result.bezout_right,
        )
        for term in operator.terms
    )
