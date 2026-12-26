"""Residue maps for rational function fields, checked by quotient arithmetic."""

import pytest
from tests.math.function_fields._examples import binary_ratio
from tests.math.function_fields._examples import mod_five_ratio as _rf
from tests.math.function_fields._examples import rational_field as _field

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.finite_fields.values import FiniteFieldPresentation
from jacobian.math.function_fields._models import (
    FiniteFunctionFieldElement,
    FunctionFieldPlace,
    PrimeFieldPolynomial,
)
from jacobian.math.function_fields.operations import (
    function_field_place_residue,
    function_field_place_valuation,
)


def _finite_place(coefficients: tuple[int, ...]) -> FunctionFieldPlace:
    return FunctionFieldPlace(
        field=_field(),
        kind="FINITE",
        prime_polynomial=PrimeFieldPolynomial(
            characteristic=5, coefficients=coefficients
        ),
        degree=len(coefficients) - 1,
    )


def _element(
    numerator: tuple[int, ...], denominator: tuple[int, ...] = (1,)
) -> FiniteFunctionFieldElement:
    field = _field()
    return FiniteFunctionFieldElement(
        field=field, coordinates=(_rf(numerator, denominator),)
    )


def test_finite_residue_is_exact_reduction_in_irreducible_quotient() -> None:
    place = _finite_place((1, 1, 1))
    result = function_field_place_residue(place, _element((0, 0, 1)))

    assert result.residue.presentation == FiniteFieldPresentation.model_construct(
        characteristic=5, modulus_coefficients=(1, 1, 1), generator="z"
    )
    # z^2 = -z - 1 in GF(5)[z]/(z^2+z+1).
    assert result.residue.coordinates == (4, 4)
    # z^3 = 1, so the inverse of z is also z^2.
    assert function_field_place_residue(
        place, _element((1,), (0, 1))
    ).residue.coordinates == (4, 4)


def test_cubic_place_residue_uses_exact_extension_field_coordinates() -> None:
    # x^3 + x + 1 is irreducible over GF(2). In its quotient, z^3 = z + 1,
    # hence z^5 = z^2 + z + 1. The residue carrier must retain all three
    # power-basis coordinates and the exact place modulus.
    field = _field(2)
    place = FunctionFieldPlace(
        field=field,
        kind="FINITE",
        prime_polynomial=PrimeFieldPolynomial(
            characteristic=2, coefficients=(1, 1, 0, 1)
        ),
        degree=3,
    )
    x_to_fifth = FiniteFunctionFieldElement(
        field=field, coordinates=(binary_ratio((0, 0, 0, 0, 0, 1)),)
    )

    assert function_field_place_valuation(place, x_to_fifth) == 0
    result = function_field_place_residue(place, x_to_fifth)

    assert result.residue.presentation == FiniteFieldPresentation.model_construct(
        characteristic=2, modulus_coefficients=(1, 1, 0, 1), generator="z"
    )
    assert result.residue.coordinates == (1, 1, 1)


def test_residue_cancels_a_common_factor_before_reduction() -> None:
    # (x^2 - 1)/(x - 1) is regular at x=1 and has residue 2.
    result = function_field_place_residue(
        _finite_place((4, 1)), _element((4, 0, 1), (4, 1))
    )
    assert result.residue.coordinates == (2,)


def test_infinite_residue_of_regular_functions() -> None:
    infinity = FunctionFieldPlace(field=_field(), kind="INFINITE", degree=1)
    assert function_field_place_residue(
        infinity, _element((0, 1), (1, 0, 1))
    ).residue.coordinates == (0,)
    assert function_field_place_residue(
        infinity, _element((3,))
    ).residue.coordinates == (3,)

    # Equal degrees give the ratio of leading coefficients, 3/2 = 4.
    assert function_field_place_residue(
        infinity, _element((1, 3), (1, 2))
    ).residue.coordinates == (4,)


def test_residue_detects_zero_before_the_valuation_routine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The order-division routine cannot express the valuation of zero.  The
    # residue operation must detect the zero rational function structurally
    # rather than relying on the routine to mishandle it.
    import jacobian.math.function_fields.operations as operations

    def forbidden(value: object, place: object) -> int:
        raise AssertionError("zero element reached the valuation routine")

    # Patch the consumer's imported alias so every call made by the residue
    # operation is observable, even though the routine lives in another module.
    monkeypatch.setattr(operations, "place_valuation_of_rational_function", forbidden)
    zero = _element((0,))
    for place in (
        _finite_place((0, 1)),
        _finite_place((2, 1)),
        FunctionFieldPlace(field=_field(), kind="INFINITE", degree=1),
    ):
        assert function_field_place_residue(place, zero).residue.coordinates == (0,)


def test_residue_rejects_a_pole() -> None:
    infinity = FunctionFieldPlace(field=_field(), kind="INFINITE", degree=1)
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_place_residue(infinity, _element((0, 1)))
    assert (
        error.value.errors()[0]["type"]
        == "function_field.residue_requires_integral_element"
    )
