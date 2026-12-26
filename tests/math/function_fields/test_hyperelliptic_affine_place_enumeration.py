import pytest
from tests.math.function_fields._examples import affine_cubic as _field
from tests.math.function_fields._examples import mod_five_ratio as _rf
from tests.math.function_fields._examples import quadratic_extension, rational

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.function_fields._models import (
    FiniteFunctionField,
    FiniteFunctionFieldElement,
)
from jacobian.math.function_fields.hyperelliptic_affine_places import (
    enumerate_hyperelliptic_affine_places,
)
from jacobian.math.function_fields.operations import (
    function_field_hyperelliptic_affine_valuation,
)


def test_enumeration_is_complete_canonical_and_composes_with_valuation() -> None:
    field = _field()
    result = enumerate_hyperelliptic_affine_places(field)
    coordinates = tuple((place.x, place.y) for place in result.places)
    expected = tuple(
        (x, y) for x in range(5) for y in range(5) if (y * y - (x**3 - x)) % 5 == 0
    )
    assert coordinates == expected
    assert len(coordinates) == 7
    assert all(place.field == field for place in result.places)
    assert all(
        place.local_parameter == ("y" if place.y == 0 else "x_minus_x0")
        for place in result.places
    )
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert decoded == result
    element = FiniteFunctionFieldElement(
        field=field, coordinates=(_rf((1,)), _rf((0,)))
    )
    for place in decoded.places:
        valued = function_field_hyperelliptic_affine_valuation(place, element)
        assert valued.place == place
        assert valued.valuation.kind == "FINITE"
        assert valued.valuation.value == 0


def test_composite_characteristic_is_rejected_before_rational_normalization() -> None:
    # Native malformed values must fail prime-field admission before rational
    # coefficient normalization attempts inversion modulo a composite.
    field = quadratic_extension((2,), characteristic=4)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        enumerate_hyperelliptic_affine_places(field)
    assert (
        exc_info.value.errors()[0]["type"] == "function_field.characteristic_not_prime"
    )


def test_non_squarefree_model_is_rejected_by_shape_recognition() -> None:
    field = FiniteFunctionField(
        characteristic=5,
        variable="x",
        generator="y",
        defining_polynomial=(_rf((0, 0, 1)), _rf((0,)), _rf((1,))),
    )
    # y^2=x^2 is reducible and its branch polynomial is not squarefree.
    # Enumeration rejects it at the cheap model-recognition boundary rather
    # than invoking generic rational-function irreducibility factorization.
    with pytest.raises(OperationDomainValidationError) as exc_info:
        enumerate_hyperelliptic_affine_places(field)
    assert (
        exc_info.value.errors()[0]["type"] == "function_field.affine_enumeration_model"
    )


@pytest.mark.parametrize("large", [False, True])
def test_complete_scan_at_maximum_prime(large: bool) -> None:
    prime = 257
    if large:
        # Keep the maximum polynomial degree and long variable names.
        field = FiniteFunctionField(
            characteristic=prime,
            variable="coordinate_var_1",
            generator="extension_gen1",
            defining_polynomial=(
                rational(prime, (0, prime - 1, *([0] * 10), prime - 1)),
                rational(prime, (0,)),
                rational(prime, (1,)),
            ),
        )
    else:
        field = quadratic_extension((0, prime - 1, 0, 1), characteristic=prime)
    result = enumerate_hyperelliptic_affine_places(field)
    expected: list[tuple[int, int]] = []
    for x in range(prime):
        rhs = x**12 + x if large else x**3 - x
        expected.extend((x, y) for y in range(prime) if (y * y - rhs) % prime == 0)
    assert [(place.x, place.y) for place in result.places] == expected
    assert result.field == field
