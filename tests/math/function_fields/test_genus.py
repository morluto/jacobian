import pytest
from tests.math.function_fields._examples import (
    artin_schreier_field,
    mod_five_ratio,
    rational,
    rational_field,
)
from tests.math.function_fields._examples import (
    quadratic_extension as _hyperelliptic_field,
)

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.function_fields._models import (
    FiniteFunctionField,
    FiniteFunctionFieldElement,
)
from jacobian.math.function_fields.operations import (
    function_field_element_multiply,
    function_field_genus,
)


@pytest.mark.parametrize("characteristic", (2, 3, 5, 257))
def test_rational_function_field_has_genus_zero(characteristic: int) -> None:
    field = FiniteFunctionField(
        characteristic=characteristic,
        variable="t",
        defining_polynomial=(rational(characteristic, (1,)),),
    )

    result = function_field_genus(field)

    assert result.field == field
    assert result.genus == 0


def test_genus_rejects_a_nontrivial_algebraic_extension() -> None:
    field = artin_schreier_field()
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_genus(field)

    assert error.value.errors()[0]["type"] == (
        "function_field.genus_requires_supported_model"
    )


def test_genus_rejects_composite_characteristic_before_classifying_field() -> None:
    field = rational_field(4)
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_genus(field)

    assert error.value.errors()[0]["type"] == (
        "function_field.characteristic_not_prime"
    )


@pytest.mark.parametrize(
    ("branch", "genus"),
    [
        ((0, 4, 0, 1), 1),
        ((4, 0, 0, 0, 1), 1),
        ((1, 1, 0, 0, 0, 1), 2),
        ((0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1), 5),
    ],
)
def test_hyperelliptic_function_field_genus_and_parent_composition(
    branch: tuple[int, ...], genus: int
) -> None:
    field = _hyperelliptic_field(branch)

    result = function_field_genus(field)

    assert result.field == field
    assert result.genus == genus
    zero = mod_five_ratio((0,))
    y = FiniteFunctionFieldElement(
        field=field, coordinates=(zero, mod_five_ratio((1,)))
    )
    square = function_field_element_multiply(y, y)
    assert square.product.field == field
    assert square.product.coordinates == (mod_five_ratio(branch), zero)


@pytest.mark.parametrize(
    "field",
    [
        _hyperelliptic_field((0, 0, 0, 1)),  # repeated root
        _hyperelliptic_field((1, 4, 4, 1)),  # (x - 1)^2 (x + 1)
        _hyperelliptic_field((1, 1, 0, 1), characteristic=2),
        _hyperelliptic_field((2,)),  # constant branch polynomial
        _hyperelliptic_field((0, 4, 0, 1), denominator=(1, 1)),
    ],
)
def test_genus_rejects_unsupported_quadratic_curve_models(
    field: FiniteFunctionField,
) -> None:
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_genus(field)

    assert error.value.errors()[0]["type"] == (
        "function_field.genus_requires_supported_model"
    )
