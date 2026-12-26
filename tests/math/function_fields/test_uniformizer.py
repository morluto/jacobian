"""Uniformizers checked against independent polynomial valuation arithmetic."""

import pytest
from tests.math.function_fields._examples import rational_field as _field

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.function_fields import function_field_place_uniformizer
from jacobian.math.function_fields._models import (
    FunctionFieldPlace,
    PrimeFieldPolynomial,
)


def _place(coefficients: tuple[int, ...]) -> FunctionFieldPlace:
    polynomial = PrimeFieldPolynomial(characteristic=5, coefficients=coefficients)
    return FunctionFieldPlace(
        field=_field(),
        kind="FINITE",
        prime_polynomial=polynomial,
        degree=polynomial.degree,
    )


def _order(poly: tuple[int, ...], q: tuple[int, ...]) -> int:
    # Independent long division by a known monic polynomial over GF(5).
    assert any(poly)
    order = 0
    while len(poly) >= len(q):
        work = list(poly)
        quotient = [0] * (len(poly) - len(q) + 1)
        for shift in reversed(range(len(quotient))):
            scale = quotient[shift] = work[shift + len(q) - 1]
            for i, coefficient in enumerate(q):
                work[shift + i] = (work[shift + i] - scale * coefficient) % 5
        if any(work):
            break
        order += 1
        poly = tuple(quotient)
    return order


@pytest.mark.parametrize("coefficients,q", [((2, 2), (1, 1)), ((4, 0, 2), (2, 0, 1))])
def test_finite_uniformizer_has_independent_q_adic_order_one(
    coefficients: tuple[int, ...],
    q: tuple[int, ...],
) -> None:
    result = function_field_place_uniformizer(_place(coefficients))
    assert result.place == _place(q)
    rational = result.uniformizer.coordinates[0]
    assert _order(rational.numerator.coefficients, q) == 1
    assert _order(rational.denominator.coefficients, q) == 0


def test_infinite_uniformizer_has_degree_difference_one() -> None:
    place = FunctionFieldPlace(field=_field(), kind="INFINITE", degree=1)
    result = function_field_place_uniformizer(place)
    rational = result.uniformizer.coordinates[0]
    assert rational.numerator.coefficients == (1,)
    assert rational.denominator.coefficients == (0, 1)
    assert result.place == place


def test_reducible_polynomial_is_not_a_place() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        function_field_place_uniformizer(_place((1, 0, 1)))
    assert exc_info.value.errors()[0]["type"] == "function_field.place_not_prime"
