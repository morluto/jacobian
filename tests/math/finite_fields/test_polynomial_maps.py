from __future__ import annotations

import json
from collections.abc import Callable
from itertools import product
from typing import Any

import pytest
from tests.error_assertions import error_code

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.finite_fields import (
    FiniteFieldElement,
    FiniteFieldPresentation,
    FiniteMapTable,
    FinitePolynomialMap,
    analyze_collisions,
    analyze_permutation,
    element,
    evaluate_finite_polynomial,
    fiber_partition,
    finite_field,
    finite_map_table,
    finite_polynomial,
    finite_polynomial_map,
    verify_collisions,
    verify_fiber_partition,
    verify_permutation,
)

pytestmark = pytest.mark.requires_backend("flint")


def _max_point_evaluation() -> tuple[FinitePolynomialMap, FiniteFieldElement]:
    presentation = finite_field(
        2,
        (1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1),
    )
    one = element(presentation, (1,) + (0,) * 15)
    polynomial = finite_polynomial(presentation, (one,) * 65_536)
    return finite_polynomial_map(polynomial), element(presentation, (0,) * 16)


def _map(*exponents: int) -> FinitePolynomialMap:
    presentation = finite_field(2, (1, 1, 1))
    zero = element(presentation, (0, 0))
    one = element(presentation, (1, 0))
    coefficients = tuple(one if power in exponents else zero for power in range(4))
    return finite_polynomial_map(finite_polynomial(presentation, coefficients))


def test_complete_table_and_fibers_reuse_exact_slice_a_field_identity() -> None:
    polynomial_map = _map(3)

    table = finite_map_table(polynomial_map)
    partition = fiber_partition(table)
    collision = analyze_collisions(table)

    assert len(table.entries) == polynomial_map.domain.order == 4
    assert all(
        source.presentation is polynomial_map.domain for source, _ in table.entries
    )
    assert all(
        target.presentation is polynomial_map.codomain for _, target in table.entries
    )
    assert partition.table is table and collision.table is table
    assert sorted(len(sources) for _, sources in partition.fibers) == [1, 3]
    assert collision.left != collision.right
    assert (
        next(target for source, target in table.entries if source == collision.left)
        == collision.image
    )
    assert tuple(target for _source, target in table.entries) == tuple(
        evaluate_finite_polynomial(polynomial_map.polynomial, source)
        for source, _target in table.entries
    )


def test_map_table_keeps_its_old_row_cap_after_field_presentation_widens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    presentation = finite_field(65_537, (0, 1))
    constant = finite_polynomial_map(
        finite_polynomial(presentation, (element(presentation, (1,)),))
    )

    def unexpected_enumeration(
        _presentation: FiniteFieldPresentation,
    ) -> tuple[object, ...]:
        raise AssertionError("an over-bound map table must fail before enumeration")

    monkeypatch.setattr(
        "jacobian.math.finite_fields.operations._field_elements",
        unexpected_enumeration,
    )
    with pytest.raises(OperationResourceAdmissionError) as error:
        finite_map_table(constant)

    assert error.value.errors()[0]["type"] == (
        "finite_field.finite_map_table_exceeds_supported_domain_bound"
    )


def test_native_point_evaluation_recognizes_field_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.finite_fields import _admission

    polynomial_map = _map(3)
    calls = 0
    original = _admission.require_field

    def tracked(presentation: FiniteFieldPresentation) -> Any:
        nonlocal calls
        calls += 1
        return original(presentation)

    monkeypatch.setattr(_admission, "require_field", tracked)

    assert evaluate_finite_polynomial(
        polynomial_map.polynomial,
        element(polynomial_map.domain, (0, 1)),
    ).coordinates == (1, 0)
    assert calls == 1


def test_native_point_evaluation_rejects_maximum_degree_work() -> None:
    polynomial_map, value = _max_point_evaluation()

    with pytest.raises(OperationResourceAdmissionError) as error:
        evaluate_finite_polynomial(polynomial_map.polynomial, value)

    assert error.value.errors() == (
        {
            "loc": ("polynomial",),
            "type": "finite_field.finite_polynomial_evaluation_exceeds_operation_work_budget",
            "msg": "finite polynomial evaluation exceeds the operation work budget",
        },
    )


def test_native_point_evaluation_rejects_mismatched_parent_with_typed_error() -> None:
    field = finite_field(2, (1, 1, 1))
    other = finite_field(3, (0, 1))
    polynomial = finite_polynomial(
        field, (element(field, (1, 0)), element(field, (1, 0)))
    )

    with pytest.raises(OperationDomainValidationError) as error:
        evaluate_finite_polynomial(polynomial, element(other, (0,)))

    assert error.value.errors() == (
        {
            "loc": ("value", "presentation"),
            "type": "finite_field.finite_polynomial_evaluation_parent_mismatch",
            "msg": "polynomial and value must share their exact presentation",
        },
    )


def test_frobenius_map_is_a_permutation() -> None:
    table = finite_map_table(_map(2))

    result = analyze_permutation(table)

    assert result.status == "PERMUTATION"
    assert len(result.inverse_entries) == 4
    assert {target.digest for _, target in table.entries} == {
        source.digest for source, _ in result.inverse_entries
    }
    assert {source.digest: target.digest for source, target in table.entries} == {
        target.digest: source.digest for target, source in result.inverse_entries
    }
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_polynomial_normalization_checks_parent_of_discarded_zero() -> None:
    field = finite_field(2, (1, 1, 1))
    other = finite_field(3, (0, 1))
    one = element(field, (1, 0))
    foreign_zero = element(other, (0,))
    with pytest.raises(ValueError, match="coefficients must share their parent"):
        finite_polynomial(field, (one, foreign_zero))
    zero = element(field, (0, 0))
    polynomial = finite_polynomial(field, (one, zero, zero))
    assert polynomial.coefficients == (one,)
    assert (
        type(polynomial).model_validate_json(polynomial.model_dump_json()) == polynomial
    )


def test_slice_b_values_reject_wrong_parent_and_incomplete_table() -> None:
    polynomial_map = _map(3)
    table = finite_map_table(polynomial_map)
    other = finite_field(2, (1, 1, 1), generator="z")
    wrong_polynomial = finite_polynomial(
        other,
        (element(other, (0, 0)), element(other, (1, 0))),
    )

    with pytest.raises(ValueError) as exc_info:
        FinitePolynomialMap(
            domain=polynomial_map.domain,
            codomain=polynomial_map.codomain,
            polynomial=wrong_polynomial,
        )
    assert (
        error_code(exc_info.value)
        == "finite_field.finite_polynomial_map_one_exact_presentation"
    )
    with pytest.raises(ValueError) as exc_info:
        FiniteMapTable(map=polynomial_map, entries=table.entries[:-1])
    assert (
        error_code(exc_info.value)
        == "finite_field.finite_map_table_enumerate_complete_domain"
    )
    with pytest.raises(ValueError) as exc_info:
        FiniteMapTable(map=polynomial_map, entries=tuple(reversed(table.entries)))
    assert (
        error_code(exc_info.value)
        == "finite_field.finite_map_table_inputs_canonical_domain_order"
    )


def _check_map_decisions(table: FiniteMapTable) -> None:
    expected_by_source = {x.coordinates: y.coordinates for x, y in table.entries}
    partition = fiber_partition(table)
    collision = analyze_collisions(table)
    permutation = analyze_permutation(table)

    expected_fibers = {
        image: tuple(x for x, y in expected_by_source.items() if y == image)
        for image in expected_by_source.values()
    }
    assert {
        image.coordinates: tuple(x.coordinates for x in sources)
        for image, sources in partition.fibers
    } == expected_fibers
    assert len(partition.fibers) == len(expected_fibers)
    injective = len(expected_fibers) == len(table.entries)
    assert (collision.status == "INJECTIVE") == injective
    assert (permutation.status == "PERMUTATION") == injective
    if injective:
        assert len(permutation.inverse_entries) == len(table.entries)
        assert {
            y.coordinates: x.coordinates for y, x in permutation.inverse_entries
        } == {y: x for x, y in expected_by_source.items()}
    else:
        assert collision.left is not None and collision.right is not None
        assert collision.left != collision.right and collision.image is not None
        assert (
            expected_by_source[collision.left.coordinates]
            == collision.image.coordinates
        )
        assert (
            expected_by_source[collision.right.coordinates]
            == collision.image.coordinates
        )


def test_exhaustive_four_element_maps_and_single_row_substitutions() -> None:
    field = finite_field(2, (1, 1, 1))
    elements = tuple(
        element(field, coordinates) for coordinates in product(range(2), repeat=2)
    )
    images = set()
    for coefficients in product(elements, repeat=4):
        table = finite_map_table(
            finite_polynomial_map(finite_polynomial(field, coefficients))
        )
        images.add(tuple(y.coordinates for _, y in table.entries))
        _check_map_decisions(table)
        for index, (x, y) in enumerate(table.entries):
            for other in elements:
                if other == y:
                    continue
                entries = list(table.entries)
                entries[index] = (x, other)
                changed = FiniteMapTable(map=table.map, entries=tuple(entries))
                for consume in (
                    fiber_partition,
                    analyze_collisions,
                    analyze_permutation,
                ):
                    with pytest.raises(OperationDomainValidationError) as error:
                        consume(changed)
                    assert (
                        error_code(error.value)
                        == "finite_field.finite_map_table_targets_match_bound_polynomial"
                    )
    assert len(images) == len(elements) ** len(elements)


@pytest.mark.parametrize(
    "consumer", [fiber_partition, analyze_collisions, analyze_permutation]
)
def test_consumers_reject_tables_bound_to_a_different_polynomial(
    consumer: Callable[[FiniteMapTable], object],
) -> None:
    table = finite_map_table(_map(2))
    payload = table.model_dump(mode="json")
    payload["map"]["polynomial"]["coefficients"] = [payload["entries"][0][0]]
    candidate = FiniteMapTable.model_validate_json(json.dumps(payload))

    with pytest.raises(OperationDomainValidationError) as error:
        consumer(candidate)
    assert error.value.errors()[0]["type"] == (
        "finite_field.finite_map_table_targets_match_bound_polynomial"
    )


@pytest.mark.parametrize(
    "consumer", [fiber_partition, analyze_collisions, analyze_permutation]
)
def test_table_authentication_rejects_unadmitted_evaluation_work(
    consumer: Callable[[FiniteMapTable], object],
) -> None:
    field = finite_field(2, (1, 1, 0, 1, 1, 0, 0, 0, 1))
    one = element(field, (1,) + (0,) * 7)
    table = finite_map_table(finite_polynomial_map(finite_polynomial(field, (one,))))
    candidate_map = finite_polynomial_map(finite_polynomial(field, (one,) * 512))
    candidate = FiniteMapTable(map=candidate_map, entries=table.entries)

    with pytest.raises(OperationDomainValidationError) as error:
        consumer(candidate)
    assert error.value.errors()[0]["type"] == (
        "finite_field.finite_map_exceeds_operation_work_budget"
    )


@pytest.mark.parametrize("exponents", [(), (2,), (3,)])
def test_serialized_producer_tables_enter_every_consumer(
    exponents: tuple[int, ...],
) -> None:
    table = finite_map_table(_map(*exponents))
    candidate = FiniteMapTable.model_validate_json(table.model_dump_json())
    assert candidate == table
    for consumer in (fiber_partition, analyze_collisions, analyze_permutation):
        result = consumer(candidate)
        assert result == consumer(table)
        assert result.table is candidate


def test_serialized_fiber_partition_is_explicitly_verifiable() -> None:
    partition = fiber_partition(finite_map_table(_map(3)))
    decoded = type(partition).model_validate_json(partition.model_dump_json())
    assert decoded == partition
    assert verify_fiber_partition(decoded)

    forged = partition.model_dump(mode="json")
    forged["fibers"][1][1] = [forged["fibers"][1][1][0]]
    forged_decoded = type(partition).model_validate_json(json.dumps(forged))
    assert not verify_fiber_partition(forged_decoded)


def test_serialized_collision_is_explicitly_verifiable() -> None:
    collision = analyze_collisions(finite_map_table(_map(3)))
    decoded = type(collision).model_validate_json(collision.model_dump_json())
    assert decoded == collision
    assert verify_collisions(decoded)

    forged = collision.model_dump(mode="json")
    forged["image"] = forged["table"]["entries"][0][1]
    forged_decoded = type(collision).model_validate_json(json.dumps(forged))
    assert not verify_collisions(forged_decoded)


def test_serialized_permutation_is_explicitly_verifiable() -> None:
    permutation = analyze_permutation(finite_map_table(_map(2)))
    decoded = type(permutation).model_validate_json(permutation.model_dump_json())
    assert decoded == permutation
    assert verify_permutation(decoded)

    forged = permutation.model_dump(mode="json")
    forged["inverse_entries"][0][1] = forged["inverse_entries"][1][1]
    forged_decoded = type(permutation).model_validate_json(json.dumps(forged))
    assert not verify_permutation(forged_decoded)
