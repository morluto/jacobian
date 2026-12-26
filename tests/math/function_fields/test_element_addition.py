"""Contracts and exact finite-field oracle for function-field addition."""

from __future__ import annotations

from typing import NoReturn

import pytest
from tests.math.function_fields._examples import element as _element
from tests.math.function_fields._examples import evaluate as _evaluate_rational_function
from tests.math.function_fields._examples import rational as _rational
from tests.math.function_fields._examples import rational_field as _rational_field
from tests.math.function_fields._examples import square_root_x as _quadratic_field

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.function_fields import (
    FiniteFunctionFieldElement,
    function_field_element_add,
)


def test_rational_function_sum_is_reduced_and_retains_its_field_parent() -> None:
    field = _rational_field(7)
    left = _element(field, (_rational(7, (2,), (2, 2)),))
    right = _element(field, (_rational(7, (1,), (2, 1)),))

    result = function_field_element_add(left, right)

    assert result.field == field
    assert result.coordinates == (_rational(7, (3, 2), (2, 3, 1)),)


def _evaluate_quadratic_element(
    value: FiniteFunctionFieldElement, point: int, generator_value: int
) -> int:
    prime = value.field.characteristic
    return (
        sum(
            _evaluate_rational_function(coordinate, point)
            * pow(generator_value, power, prime)
            for power, coordinate in enumerate(value.coordinates)
        )
        % prime
    )


def test_addition_matches_independent_finite_field_specializations() -> None:
    prime = 7
    field = _quadratic_field(prime)
    x_plus_one_over_x_plus_two = _rational(prime, (1, 1), (2, 1))
    inverse_x_plus_one = _rational(prime, (1,), (1, 1))
    two_over_x_plus_two = _rational(prime, (2,), (2, 1))
    x_over_x_plus_one = _rational(prime, (0, 1), (1, 1))
    left = _element(field, (x_plus_one_over_x_plus_two, inverse_x_plus_one))
    right = _element(field, (two_over_x_plus_two, x_over_x_plus_one))

    result = function_field_element_add(left, right)

    # Evaluate in GF(7) at every available rational point in this small sample
    # whose denominators are nonzero. This oracle uses field specialization and
    # y^2=x directly, independently of the rational-function addition kernel.
    for point in (0, 1, 2, 4):
        roots = tuple(value for value in range(prime) if value * value % prime == point)
        assert roots
        for generator_value in roots:
            expected = (
                _evaluate_quadratic_element(left, point, generator_value)
                + _evaluate_quadratic_element(right, point, generator_value)
            ) % prime
            assert (
                _evaluate_quadratic_element(result, point, generator_value) == expected
            )


def test_addition_rejects_different_field_parents() -> None:
    left = _element(_rational_field(5), (_rational(5, (1,)),))
    right = _element(_rational_field(7), (_rational(7, (1,)),))

    with pytest.raises(OperationDomainValidationError) as error:
        function_field_element_add(left, right)

    assert error.value.errors()[0]["type"] == "function_field.element_field_mismatch"


@pytest.mark.parametrize(
    "limit,reason",
    [
        (None, "addition_coefficient_growth"),
        ("MAX_ELEMENT_ADDITION_WORK", "element_addition_work"),
        ("MAX_ELEMENT_VALUE_BYTES", "element_addition_output"),
    ],
)
def test_admission_precedes_coordinate_addition(
    monkeypatch: pytest.MonkeyPatch, limit: str | None, reason: str
) -> None:
    import jacobian.math.function_fields.operations as operations

    field = _rational_field(7)
    if limit is None:
        left = _element(
            field, (_rational(7, (0,) * 12 + (1,), (1,) + (0,) * 11 + (1,)),)
        )
        right = _element(field, (_rational(7, (1,), (1, 1) + (0,) * 10 + (1,)),))
    else:
        left = _element(field, (_rational(7, (1, 1)),))
        right = _element(field, (_rational(7, (2, 1)),))
        monkeypatch.setattr(
            operations, limit, 0 if limit == "MAX_ELEMENT_ADDITION_WORK" else 1
        )

    def unexpected_addition(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("admission must run before rational-function addition")

    monkeypatch.setattr(operations, "rf_add", unexpected_addition)
    with pytest.raises(OperationResourceAdmissionError) as error:
        function_field_element_add(left, right)
    assert (
        error.value.errors()[0]["type"] == f"function_field.{reason}_exceeds_envelope"
    )
