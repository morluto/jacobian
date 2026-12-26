from fractions import Fraction

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.ore_algebras._models import DifferentialOreOperator
from jacobian.math.ore_algebras.operations import (
    differential_operator_normalize_polynomial_coefficients,
)
from jacobian.math.polynomials.values import RationalFunction


def _rf(terms: tuple[tuple[int | Fraction, int], ...]) -> RationalFunction:
    return RationalFunction.model_validate(
        {
            "domain": "QQ",
            "variables": ["x"],
            "numerator": {
                "terms": [
                    {
                        "coefficient": {
                            "num": Fraction(value).numerator,
                            "den": Fraction(value).denominator,
                        },
                        "exponents": [degree],
                    }
                    for value, degree in sorted(
                        terms, key=lambda pair: pair[1], reverse=True
                    )
                ]
            },
            "denominator": {
                "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]
            },
        }
    )


def _operator(
    terms: tuple[tuple[int, RationalFunction], ...],
) -> DifferentialOreOperator:
    return DifferentialOreOperator.model_validate(
        {
            "variable": "x",
            "terms": [
                {"order": order, "coefficient": coefficient}
                for order, coefficient in terms
            ],
        }
    )


def test_normalization_extracts_exact_content_and_reconstructs_every_coefficient() -> (
    None
):
    source = _operator(
        (
            (0, _rf(((Fraction(4, 3), 0), (Fraction(2, 3), 1)))),
            (2, _rf(((Fraction(-2, 3), 0),))),
        )
    )

    result = differential_operator_normalize_polynomial_coefficients(source)

    assert result.operator == source
    assert result.scale == _rf(((Fraction(-2, 3), 0),))
    assert result.normalized == _operator(
        ((0, _rf(((-2, 0), (-1, 1)))), (2, _rf(((1, 0),))))
    )


def test_normalization_is_positive_at_the_leading_ore_monomial() -> None:
    # The leading order has coefficients of opposite signs.
    source = _operator(((0, _rf(((-3, 0),))), (1, _rf(((-1, 1), (2, 0))))))
    result = differential_operator_normalize_polynomial_coefficients(source)
    assert result.scale == _rf(((-1, 0),))
    assert result.normalized == _operator(
        ((0, _rf(((3, 0),))), (1, _rf(((1, 1), (-2, 0)))))
    )


def test_normalization_admits_large_shared_content_after_exact_division() -> None:
    content = 10**63 + 7
    first_denominator = 10**63 + 9
    second_denominator = 10**63 + 11
    source = _operator(
        (
            (0, _rf(((content, 0),))),
            (1, _rf(((Fraction(content, first_denominator), 0),))),
            (2, _rf(((Fraction(content, second_denominator), 0),))),
        )
    )

    result = differential_operator_normalize_polynomial_coefficients(source)

    product = first_denominator * second_denominator
    assert result.operator == source
    assert result.scale == _rf(((Fraction(content, product), 0),))
    assert result.normalized == _operator(
        (
            (0, _rf(((product, 0),))),
            (1, _rf(((second_denominator, 0),))),
            (2, _rf(((first_denominator, 0),))),
        )
    )


def test_zero_operator_normalizes_to_itself_with_unit_scale() -> None:
    zero = _operator(())

    result = differential_operator_normalize_polynomial_coefficients(zero)

    assert result.normalized == zero
    assert result.scale == _rf(((1, 0),))


def test_normalization_rejects_nonpolynomial_rational_function_coefficients() -> None:
    rational = RationalFunction.model_validate(
        {
            "domain": "QQ",
            "variables": ["x"],
            "numerator": {
                "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]
            },
            "denominator": {
                "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [1]}]
            },
        }
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        differential_operator_normalize_polynomial_coefficients(
            _operator(((0, rational),))
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.differential_polynomial_coefficients"
    )
