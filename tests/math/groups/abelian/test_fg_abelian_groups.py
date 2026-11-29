"""Tests for finitely generated abelian group operations."""

import json

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.groups.abelian._models import (
    AbelianPresentation,
    CyclicFactorPresentation,
    ElementEqualRequest,
    ElementOrderRequest,
    ElementReduceRequest,
    PresentationNormalizeRequest,
)
from jacobian.math.groups.abelian._tools import TOOLS
from jacobian.math.groups.abelian.operations import (
    element_order,
    elements_equal,
    generated_subgroup,
    normalize_presentation,
    quotient_group,
    reduce_element,
    verify_element_order,
    verify_element_reduction,
    verify_elements_equal,
    verify_generated_subgroup,
    verify_presentation_normalization,
    verify_quotient_group,
)


def test_catalog_contains_only_audited_operations() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "abelian_group.element.equal.decide",
        "abelian_group.element.order.compute",
        "abelian_group.element.reduce",
        "abelian_group.presentation.normalize",
        "abelian_group.quotient.compute",
        "abelian_group.subgroup.generated.compute",
    }


def test_trivial_group_element_operations_use_empty_coordinates() -> None:
    group = AbelianPresentation(invariant_factors=())
    reduced = reduce_element(group, ())
    assert reduced.reduced.coordinates == ()
    assert elements_equal(group, (), ()).equal
    assert element_order(group, ()).order == 1

    assert ElementReduceRequest(group=group, coordinates=()).coordinates == ()
    assert (
        ElementEqualRequest(
            group=group, coordinates_a=(), coordinates_b=()
        ).coordinates_a
        == ()
    )
    assert ElementOrderRequest(group=group, coordinates=()).coordinates == ()


def test_element_reduce_modular() -> None:
    result = reduce_element(
        group=AbelianPresentation(invariant_factors=(6,)), coordinates=(7,)
    )
    assert result.reduced.coordinates == (1,)
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert verify_element_reduction(decoded)
    payload = result.model_dump(mode="json")
    payload["reduced"]["coordinates"] = ["2"]
    assert not verify_element_reduction(
        type(result).model_validate_json(json.dumps(payload))
    )


def test_element_equal_same() -> None:
    result = elements_equal(
        group=AbelianPresentation(invariant_factors=(6,)),
        coordinates_a=(1,),
        coordinates_b=(7,),
    )
    assert result.equal is True
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert verify_elements_equal(decoded)

    payload = result.model_dump(mode="json")
    payload["equal"] = False
    assert not verify_elements_equal(
        type(result).model_validate_json(json.dumps(payload))
    )


def test_element_equal_different() -> None:
    result = elements_equal(
        group=AbelianPresentation(invariant_factors=(6,)),
        coordinates_a=(1,),
        coordinates_b=(2,),
    )
    assert result.equal is False


def test_element_order_in_z6() -> None:
    result = element_order(
        group=AbelianPresentation(invariant_factors=(6,)), coordinates=(2,)
    )
    assert result.order == 3
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert verify_element_order(decoded)

    payload = result.model_dump(mode="json")
    payload["order"] = "6"
    assert not verify_element_order(
        type(result).model_validate_json(json.dumps(payload))
    )


def test_element_order_identity() -> None:
    result = element_order(
        group=AbelianPresentation(invariant_factors=(6,)), coordinates=(0,)
    )
    assert result.order == 1


def test_generators_validate_on_the_parent_coordinate_axis_before_reduction() -> None:
    group = AbelianPresentation(invariant_factors=(6,))
    for generators in [((1, 2),), ((),), ((True,),), ((1,),) * 33]:
        with pytest.raises(OperationDomainValidationError):
            generated_subgroup(group, generators)
        with pytest.raises(OperationDomainValidationError):
            quotient_group(group, generators)
    with pytest.raises(OperationDomainValidationError):
        element_order(group, (True,))
    with pytest.raises(OperationDomainValidationError):
        elements_equal(group, (True,), (1,))


def _enumerated_subgroup(
    factors: tuple[int, ...], generators: tuple[tuple[int, ...], ...]
) -> set[tuple[int, ...]]:
    subgroup = {tuple(0 for _ in factors)}
    frontier = list(subgroup)
    while frontier:
        element = frontier.pop()
        for generator in generators:
            candidate = tuple(
                (coordinate + step) % factor
                for coordinate, step, factor in zip(
                    element, generator, factors, strict=True
                )
            )
            if candidate not in subgroup:
                subgroup.add(candidate)
                frontier.append(candidate)
    return subgroup


def test_smith_quotients_match_explicit_finite_group_enumeration() -> None:
    factors = (2, 4)
    group = AbelianPresentation(invariant_factors=factors)
    elements = tuple((left, right) for left in range(2) for right in range(4))
    for first in elements:
        for second in elements:
            # Change representatives by signed multiples of the parent factors.
            generators = ((first[0] - 2, first[1] + 4), (second[0] + 6, second[1] - 8))
            subgroup = _enumerated_subgroup(factors, generators)
            expected_index = 8 // len(subgroup)
            assert generated_subgroup(group, generators).index == expected_index
            quotient = quotient_group(group, generators)
            assert quotient.quotient_order == expected_index
            assert quotient.quotient.group == group
            assert tuple(
                element.coordinates for element in quotient.quotient.subgroup.generators
            ) == (first, second)
            product = 1
            for factor in quotient.quotient.invariant_factors:
                product *= factor
            assert product == expected_index


def test_presentation_normalize_z6_z4() -> None:
    result = normalize_presentation(CyclicFactorPresentation(invariant_factors=(6, 4)))
    assert result.order == 24
    assert len(result.invariant_factors) == 2
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert verify_presentation_normalization(decoded)
    payload = result.model_dump(mode="json")
    payload["presentation"]["invariant_factors"] = ["2", "6"]
    assert not verify_presentation_normalization(
        type(result).model_validate_json(json.dumps(payload))
    )


def test_invariant_factor_divisibility_canonical_order_accepted() -> None:
    """d_1 | d_2: (2, 4) is the canonical presentation of Z/2 x Z/4."""
    p = AbelianPresentation(invariant_factors=(2, 4))
    assert p.invariant_factors == (2, 4)


def test_invariant_factor_divisibility_reversed_order_rejected() -> None:
    """(4, 2) violates d_1 | d_2 since 4 does not divide 2."""
    with pytest.raises(ValidationError) as error:
        AbelianPresentation(invariant_factors=(4, 2))
    assert error.value.errors()[0]["type"] == "abelian_presentation.factor_divisibility"


def test_invariant_factor_rejects_zero_free_summand() -> None:
    """Zero (free) summands are not admitted by the finite-group contract."""
    with pytest.raises(ValidationError) as error:
        AbelianPresentation(invariant_factors=(0, 6))
    assert error.value.errors()[0]["type"] == "abelian_presentation.factor_not_finite"


def test_invariant_factor_rejects_trivial_one() -> None:
    """Trivial factors of 1 must be omitted."""
    with pytest.raises(ValidationError) as error:
        AbelianPresentation(invariant_factors=(1, 6))
    assert error.value.errors()[0]["type"] == "abelian_presentation.factor_not_finite"


def test_parent_rejects_unbounded_group_order() -> None:
    with pytest.raises(ValidationError) as error:
        AbelianPresentation(invariant_factors=(4_097,))
    assert error.value.errors()[0]["type"] == "abelian_presentation.group_order_bound"


def test_subgroup_generated_z2_x_z4() -> None:
    """Subgroup <(1,0)> in Z/2 x Z/4 has index 4."""
    result = generated_subgroup(
        group=AbelianPresentation(invariant_factors=(2, 4)), generators=((1, 0),)
    )
    assert result.index == 4
    assert verify_generated_subgroup(
        type(result).model_validate_json(result.model_dump_json())
    )

    payload = result.model_dump(mode="json")
    payload["index"] = "2"
    assert not verify_generated_subgroup(
        type(result).model_validate_json(json.dumps(payload))
    )


def test_quotient_claim_round_trips_and_rejects_a_forged_order() -> None:
    result = quotient_group(AbelianPresentation(invariant_factors=(6,)), ((2,),))
    assert verify_quotient_group(
        type(result).model_validate_json(result.model_dump_json())
    )

    payload = result.model_dump(mode="json")
    payload["quotient_order"] = "3"
    assert not verify_quotient_group(
        type(result).model_validate_json(json.dumps(payload))
    )


@pytest.mark.parametrize(
    "invariant_factors",
    ((1,), (0,), tuple(range(2, 35)), (4_097,)),
)
def test_normalization_catalog_request_rejects_invalid_or_unbounded_presentations(
    invariant_factors: tuple[int, ...],
) -> None:
    normalization = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "abelian_group.presentation.normalize"
    )

    assert normalization.request_type is PresentationNormalizeRequest
    with pytest.raises(ValidationError):
        normalization.request_type.model_validate(
            {"invariant_factors": invariant_factors}
        )


def test_normalization_catalog_request_accepts_noncanonical_finite_presentation() -> (
    None
):
    normalization = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "abelian_group.presentation.normalize"
    )

    request = normalization.request_type.model_validate({"invariant_factors": (6, 4)})
    assert normalization.run(request).invariant_factors == (2, 12)
