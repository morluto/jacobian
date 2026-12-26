"""Exact inversion over bounded finite function fields."""

from __future__ import annotations

import pytest
from tests.math.function_fields._examples import artin_schreier_field as _field
from tests.math.function_fields._examples import binary_ratio as _rf
from tests.math.function_fields._examples import rational_field

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.function_fields import (
    FiniteFunctionFieldElement,
    PrimeFieldRationalFunction,
    function_field_element_inverse,
    function_field_element_multiply,
)
from jacobian.math.function_fields._models import FiniteFunctionField
from jacobian.math.function_fields._tools import TOOLS

OPERATION_ID = "function_field.element.inverse.compute"


def _element(
    coordinates: tuple[PrimeFieldRationalFunction, ...],
) -> FiniteFunctionFieldElement:
    return FiniteFunctionFieldElement(field=_field(), coordinates=coordinates)


def test_generator_inverse_multiplies_to_the_parent_unit() -> None:
    generator = _element((_rf((0,)), _rf((1,))))
    inverse = function_field_element_inverse(generator)

    assert inverse.field == generator.field
    assert function_field_element_multiply(generator, inverse).product.coordinates == (
        _rf((1,)),
        _rf((0,)),
    )


@pytest.mark.parametrize("field", [rational_field(2), _field()])
def test_rational_function_inverse_is_exact_and_parent_bound(
    field: FiniteFunctionField,
) -> None:
    padding = (_rf((0,)),) * (field.degree - 1)
    value = FiniteFunctionFieldElement(field=field, coordinates=(_rf((1, 1)), *padding))
    inverse = function_field_element_inverse(value)
    assert inverse.field == field
    assert inverse.coordinates == (_rf((1,), (1, 1)), *padding)


def test_zero_has_no_inverse() -> None:
    zero = _element((_rf((0,)), _rf((0,))))

    with pytest.raises(OperationDomainValidationError) as exc_info:
        function_field_element_inverse(zero)
    assert exc_info.value.errors()[0]["type"] == "function_field.zero_not_invertible"


def test_reducible_parent_is_a_domain_error() -> None:
    field = FiniteFunctionField(
        characteristic=2,
        variable="x",
        generator="y",
        defining_polynomial=(_rf((0,)), _rf((1,)), _rf((1,))),
    )
    value = FiniteFunctionFieldElement(field=field, coordinates=(_rf((1,)), _rf((0,))))

    with pytest.raises(OperationDomainValidationError) as exc_info:
        function_field_element_inverse(value)
    assert (
        exc_info.value.errors()[0]["type"]
        == "function_field.extension_not_admitted_irreducible"
    )


def test_conservative_coefficient_growth_boundary_rejects_before_inversion() -> None:
    value = _element((_rf((1, 0, 0, 1)), _rf((1,))))

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        function_field_element_inverse(value)
    assert (
        exc_info.value.errors()[0]["type"]
        == "function_field.inverse_coefficient_growth_exceeds_envelope"
    )


def test_published_inverse_example_divides_y_plus_one_by_x() -> None:
    tool = next(tool for tool in TOOLS if tool.operation_id == OPERATION_ID)
    request = tool.request_type.model_validate(tool.examples[0].input)
    # y(y + 1) = x in this characteristic-two extension.
    assert tool.run(request) == _element((_rf((1,), (0, 1)),) * 2)
