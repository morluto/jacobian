from __future__ import annotations

import pytest
from pydantic import ValidationError
from tests.math.function_fields._examples import finite_value
from tests.math.function_fields._examples import (
    quadratic_extension as _hyperelliptic_field,
)
from tests.math.function_fields._examples import rational as _rf

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.finite_fields.values import FiniteFieldPresentation
from jacobian.math.function_fields._models import (
    FiniteFunctionField,
    FiniteFunctionFieldElement,
    FunctionFieldDivisor,
    FunctionFieldDivisorTerm,
    FunctionFieldPlace,
    HyperellipticInfinityPlace,
    PrimeFieldPolynomial,
)
from jacobian.math.function_fields.operations import (
    function_field_genus,
    function_field_hyperelliptic_infinity_valuation,
    function_field_riemann_roch_membership,
    function_field_riemann_roch_space,
)


def _infinity(field: FiniteFunctionField) -> FunctionFieldPlace:
    return FunctionFieldPlace(field=field, kind="INFINITE", degree=1)


def _divisor(field: FiniteFunctionField, multiplicity: int) -> FunctionFieldDivisor:
    if multiplicity == 0:
        return FunctionFieldDivisor(field=field, terms=())
    return FunctionFieldDivisor(
        field=field,
        terms=(
            FunctionFieldDivisorTerm(place=_infinity(field), multiplicity=multiplicity),
        ),
    )


def _valuation_place(field: FiniteFunctionField) -> HyperellipticInfinityPlace:
    return HyperellipticInfinityPlace(
        field=field,
        residue_field=FiniteFieldPresentation(
            characteristic=field.characteristic,
            modulus_coefficients=(0, 1),
            generator="z",
        ),
    )


@pytest.mark.parametrize(
    "branch,genus,orders",
    [((0, 4, 0, 1), 1, (0, 2, 3, 4)), ((0, 4, 0, 0, 0, 1), 2, (0, 2, 4, 5, 6))],
)
def test_infinity_basis_has_all_and_only_nongap_orders(
    branch: tuple[int, ...], genus: int, orders: tuple[int, ...]
) -> None:
    field = _hyperelliptic_field(branch)
    place = _valuation_place(field)
    assert function_field_genus(field).genus == genus
    for multiplicity in range(orders[-1] + 1):
        divisor = _divisor(field, multiplicity)
        result = function_field_riemann_roch_space(divisor)
        assert result.divisor == divisor
        assert type(result).model_validate_json(result.model_dump_json()) == result
        expected = [order for order in orders if order <= multiplicity]
        assert result.dimension == len(result.basis) == len(expected)
        if multiplicity >= 2 * genus - 1:
            assert result.dimension == multiplicity + 1 - genus
        # Distinct pole orders imply independence. Also feed the generic
        # support returned for 2P directly into the valuation operation.
        support = result.divisor.terms[0].place if multiplicity == 2 else place
        poles = [
            -finite_value(
                function_field_hyperelliptic_infinity_valuation(
                    support, element
                ).valuation
            )
            for element in result.basis
        ]
        assert sorted(poles) == expected
        if multiplicity == 0:
            assert result.basis[0].coordinates == (_rf(5, (1,)), _rf(5, (0,)))
        if genus == 2 and multiplicity == 5:
            assert poles == expected
            assert [element.coordinates for element in result.basis] == [
                (_rf(5, a), _rf(5, b))
                for a, b in [
                    ((1,), (0,)),
                    ((0, 1), (0,)),
                    ((0, 0, 1), (0,)),
                    ((0,), (1,)),
                ]
            ]


def test_riemann_roch_canonicalizes_equivalent_unreduced_field_parent() -> None:
    canonical = _hyperelliptic_field((0, 4, 0, 1))
    equivalent = FiniteFunctionField(
        characteristic=5,
        variable="x",
        generator="y",
        defining_polynomial=(
            _rf(5, (0, 2, 0, 3), (2,)),
            _rf(5, (0,)),
            _rf(5, (1,)),
        ),
    )
    divisor = _divisor(equivalent, 3)

    result = function_field_riemann_roch_space(divisor)

    assert result.dimension == 3
    assert result.divisor.field == canonical
    assert result.divisor.terms[0].place.field == canonical
    assert all(element.field == canonical for element in result.basis)


@pytest.mark.parametrize("y", [0, 1])
def test_membership_rejects_extension_elements_before_zero_shortcut(y: int) -> None:
    field = _hyperelliptic_field((0, 4, 0, 1))
    element = FiniteFunctionFieldElement(
        field=field,
        coordinates=(_rf(5, (0,)), _rf(5, (y,))),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        function_field_riemann_roch_membership(element, _divisor(field, 0))
    assert (
        exc_info.value.errors()[0]["type"]
        == "function_field.riemann_roch_membership_requires_rational_field"
    )


def test_negative_infinity_divisor_has_empty_space() -> None:
    field = _hyperelliptic_field((0, 4, 0, 1))
    negative_space = function_field_riemann_roch_space(_divisor(field, -1))
    assert negative_space.dimension == 0
    assert negative_space.basis == ()


def test_basis_growth_is_rejected_before_construction() -> None:
    field = _hyperelliptic_field((0, 4, 0, 1))

    boundary = function_field_riemann_roch_space(_divisor(field, 13))
    assert boundary.dimension == 13

    genus_two = _hyperelliptic_field((0, 4, 0, 0, 0, 1))
    assert function_field_riemann_roch_space(_divisor(genus_two, 14)).dimension == 13
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        function_field_riemann_roch_space(_divisor(genus_two, 15))
    assert (
        exc_info.value.errors()[0]["type"]
        == "function_field.riemann_roch_basis_exceeds_envelope"
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        function_field_riemann_roch_space(_divisor(field, 100_000))
    assert (
        exc_info.value.errors()[0]["type"]
        == "function_field.riemann_roch_basis_exceeds_envelope"
    )


def test_request_keeps_signed_divisor_coefficient_as_canonical_decimal() -> None:
    field = _hyperelliptic_field((0, 4, 0, 1))
    term = FunctionFieldDivisorTerm(place=_infinity(field), multiplicity=-3)

    assert term.multiplicity == -3
    assert '"multiplicity":"-3"' in term.model_dump_json()
    assert FunctionFieldDivisorTerm.model_validate_json(term.model_dump_json()) == term
    with pytest.raises(ValidationError):
        FunctionFieldDivisorTerm(place=_infinity(field), multiplicity=True)


def test_multiplicity_bound_is_checked_before_place_admission() -> None:
    field = _hyperelliptic_field((0, 4, 0, 1))
    forged = FunctionFieldDivisor.model_construct(
        field=field,
        terms=(
            FunctionFieldDivisorTerm.model_construct(
                place=None, multiplicity=1 << 4096
            ),
        ),
    )

    with pytest.raises(OperationResourceAdmissionError) as error:
        function_field_riemann_roch_space(forged)

    assert error.value.errors()[0]["type"] == (
        "function_field.riemann_roch_multiplicity_exceeds_envelope"
    )


def test_parent_mismatch_is_rejected_by_the_private_path() -> None:
    field = _hyperelliptic_field((0, 4, 0, 1))
    other = _hyperelliptic_field((0, 4, 0, 0, 0, 1))
    mismatched = FunctionFieldDivisor.model_construct(
        field=field,
        terms=(
            FunctionFieldDivisorTerm.model_construct(
                place=_infinity(other), multiplicity=1
            ),
        ),
    )

    with pytest.raises(OperationDomainValidationError) as error:
        function_field_riemann_roch_space(mismatched)

    assert error.value.errors()[0]["type"] == "function_field.divisor_parent"


def test_even_degree_and_finite_support_are_rejected_by_the_private_path() -> None:
    even_field = _hyperelliptic_field((1, 0, 0, 0, 1))  # y^2=x^4+1
    with pytest.raises(OperationDomainValidationError) as odd_model:
        function_field_riemann_roch_space(_divisor(even_field, 1))
    assert odd_model.value.errors()[0]["type"] == (
        "function_field.hyperelliptic_riemann_roch_requires_odd_model"
    )

    field = _hyperelliptic_field((0, 4, 0, 1))
    finite = FunctionFieldPlace(
        field=field,
        kind="FINITE",
        prime_polynomial=PrimeFieldPolynomial(characteristic=5, coefficients=(0, 1)),
        degree=1,
    )
    finite_divisor = FunctionFieldDivisor(
        field=field,
        terms=(FunctionFieldDivisorTerm(place=finite, multiplicity=1),),
    )
    with pytest.raises(OperationDomainValidationError) as finite_support:
        function_field_riemann_roch_space(finite_divisor)
    assert finite_support.value.errors()[0]["type"] == (
        "function_field.hyperelliptic_riemann_roch_requires_infinity_support"
    )


def test_unsupported_extension_model_is_rejected() -> None:
    extension = FiniteFunctionField(
        characteristic=2,
        defining_polynomial=(
            _rf(2, (0, 1)),
            _rf(2, (1,)),
            _rf(2, (1,)),
        ),
    )

    with pytest.raises(OperationDomainValidationError) as error:
        function_field_riemann_roch_space(
            FunctionFieldDivisor(field=extension, terms=())
        )

    assert error.value.errors()[0]["type"] == (
        "function_field.riemann_roch_requires_supported_model"
    )


def test_non_squarefree_hyperelliptic_model_is_rejected() -> None:
    field = _hyperelliptic_field((0, 0, 0, 1))  # y²=x³

    with pytest.raises(OperationDomainValidationError) as error:
        function_field_riemann_roch_space(_divisor(field, 0))

    assert error.value.errors()[0]["type"] == (
        "function_field.riemann_roch_requires_supported_model"
    )
