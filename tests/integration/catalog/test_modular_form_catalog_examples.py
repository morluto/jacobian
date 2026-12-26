"""Modular-form coordinate transport and u-prime catalog evidence."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import product
from math import gcd
from typing import Final

import pytest

from jacobian._exact import CanonicalRational
from jacobian.canonical import encode_strict_json
from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation
from jacobian.math.matrices.cyclic_linear import (
    RationalCyclotomicElement,
    RationalCyclotomicField,
)
from jacobian.math.number_theory.characters.operations import (
    character_group,
    dirichlet_character,
    dirichlet_character_value,
)
from jacobian.math.number_theory.characters.values import DirichletCharacter
from jacobian.math.number_theory.modular_forms import (
    cyclotomic,
    modular_character_coordinates_u_prime,
    modular_form_space_inclusion,
)
from jacobian.math.number_theory.modular_forms.character_basis import (
    modular_character_basis_q_expansions,
)
from jacobian.math.number_theory.modular_forms.character_basis_models import (
    ModularCharacterUPrimeRequest,
)
from jacobian.math.number_theory.modular_forms.values import (
    ModularFormCoordinates,
    ModularFormSpace,
    ModularFormSpaceInclusion,
)

_FIELD = RationalCyclotomicField(order=6)

_GENERIC_BASIS: Final = "gamma0-cyclotomic-character-sturm-rref-v1"

_EXPECTED = {
    (2, 26, 2): (((0, 0), (0, -2)), ((1, 0), (-1, -1))),
    (10, 26, 2): (((0, 0), (-2, 2)), ((1, 0), (-2, 1))),
    (2, 26, 13): (((-1, -3), (0, 0)), ((0, 0), (-1, -3))),
    (10, 26, 13): (((-4, 3), (0, 0)), ((0, 0), (-4, 3))),
    (2, 39, 3): (
        ((0, 0), (2, -1), (0, -3)),
        ((0, 0), (1, -1), (-2, -2)),
        ((1, 0), (-1, -1), (-2, 2)),
    ),
    (10, 39, 3): (
        ((0, 0), (1, 1), (-3, 3)),
        ((0, 0), (0, 1), (-4, 2)),
        ((1, 0), (-2, 1), (0, -2)),
    ),
    (2, 39, 13): (
        ((4, -1), (0, 0), (7, -5)),
        ((4, -1), (-1, -3), (3, -4)),
        ((0, 0), (0, 0), (-1, -3)),
    ),
    (10, 39, 13): (
        ((3, 1), (0, 0), (2, 5)),
        ((3, 1), (-4, 3), (-1, 4)),
        ((0, 0), (0, 0), (-4, 3)),
    ),
}


def _space(coordinate: int, level: int) -> ModularFormSpace:
    return ModularFormSpace(
        level=level,
        weight=2,
        kind="S",
        character=_inflated_character(coordinate, level),
        coefficient_domain=_FIELD,
    )


def _element(a: int, b: int) -> RationalCyclotomicElement:
    return RationalCyclotomicElement(
        field=_FIELD,
        coefficients_ascending=(
            CanonicalRational(num=a, den=1),
            CanonicalRational(num=b, den=1),
        ),
    )


def _inflated_character(coordinate: int, level: int) -> DirichletCharacter:
    source = dirichlet_character(character_group(13), (coordinate,))
    group = character_group(level)
    for candidate_coordinates in product(
        *(range(order) for order in group.generator_orders)
    ):
        candidate = dirichlet_character(group, candidate_coordinates)
        if all(
            dirichlet_character_value(candidate, residue).value
            == dirichlet_character_value(source, residue).value
            for residue in range(level)
            if gcd(residue, level) == 1
        ):
            return candidate
    raise AssertionError("the exact character inflation must exist")


def _sum(values: Iterable[RationalCyclotomicElement]) -> RationalCyclotomicElement:
    result = _element(0, 0)
    for value in values:
        result = cyclotomic.add(result, value)
    return result


@pytest.mark.parametrize("character_coordinate,level,prime", tuple(_EXPECTED))
def test_u_prime_matches_independent_q_prefix_action_and_target_coordinates(
    character_coordinate: int, level: int, prime: int
) -> None:
    space = _space(character_coordinate, level)
    # Weight two, indices 42 and 56. Include the constant term.
    sturm_precision = {26: 8, 39: 10}[level]
    source_precision = prime * (sturm_precision - 1) + 1
    source_basis = modular_character_basis_q_expansions(space, source_precision)
    target_basis = modular_character_basis_q_expansions(space)
    catalog = Catalog.open()
    tool = catalog.operation("modular_form.character_coordinates.u_prime.apply")
    assert tool is not None and "order-six" in tool.description
    expected = _EXPECTED[character_coordinate, level, prime]
    assert len(target_basis.elements) == len(expected)
    for basis_index, column in enumerate(expected):
        form = ModularFormCoordinates(
            space=space,
            basis_id=_GENERIC_BASIS,
            coordinates=tuple(
                _element(int(row == basis_index), 0) for row in range(len(expected))
            ),
        )
        result = modular_character_coordinates_u_prime(form, prime)
        assert result.space == space
        assert result.basis_id == _GENERIC_BASIS
        assert (
            ModularFormCoordinates.model_validate_json(result.model_dump_json())
            == result
        )
        exact_column = tuple(_element(a, b) for a, b in column)
        assert result.coordinates == exact_column
        if basis_index == 0:
            request = ModularCharacterUPrimeRequest(form=form, prime=prime)
            applied = invoke_operation(
                tool.operation_id, request.model_dump(mode="json"), catalog
            )
            assert (
                tool.result_type.model_validate_json(
                    encode_strict_json(applied.output), strict=True
                )
                == result
            )

        source_coefficients = source_basis.elements[basis_index].expansion.coefficients
        expected_prefix = tuple(
            source_coefficients[prime * exponent] for exponent in range(sturm_precision)
        )
        # Expand the checked coordinates using the public exact target basis.
        target_prefix = tuple(
            _sum(
                cyclotomic.multiply(
                    exact_column[row],
                    target_basis.elements[row].expansion.coefficients[exponent],
                )
                for row in range(len(result.coordinates))
            )
            for exponent in range(sturm_precision)
        )
        assert target_prefix == expected_prefix


def test_transport_catalog_operation_round_trips_target_coordinates() -> None:
    source = ModularFormCoordinates(
        space=ModularFormSpace(level=1, weight=4, kind="M"),
        basis_id="level-one-e4-e6-monomials-v1",
        coordinates=(CanonicalRational(num=1, den=1),),
    )
    catalog = Catalog.open()
    inclusion_result = invoke_operation(
        "modular_form.space.inclusion.compute",
        {
            "source_space": source.space.model_dump(mode="json"),
            "target_space": {"level": 2, "weight": 4, "kind": "M"},
        },
        catalog,
    )
    decoded = ModularFormSpaceInclusion.model_validate_json(
        encode_strict_json(inclusion_result.output)
    )
    assert decoded == modular_form_space_inclusion(
        source.space, ModularFormSpace(level=2, weight=4, kind="M")
    )

    result = invoke_operation(
        "modular_form.coordinates.transport.compute",
        {"form": source.model_dump(mode="json"), "inclusion": inclusion_result.output},
        catalog,
    )

    transported = ModularFormCoordinates.model_validate_json(
        encode_strict_json(result.output)
    )
    assert transported.space == decoded.target_space
    assert transported.basis_id == "gamma0-two-weight-2-4-monomials-v1"
    assert transported.coordinates == (
        CanonicalRational(num=0, den=1),
        CanonicalRational(num=1, den=1),
    )
