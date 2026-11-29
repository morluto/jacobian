"""Exact order for field elements at a recognized real embedding."""

from __future__ import annotations

import json
from contextlib import nullcontext
from fractions import Fraction
from time import monotonic

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian._execution import request_execution
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.number_theory.number_fields import (
    SimpleNumberFieldElement,
    SimpleNumberFieldPresentation,
    SimpleNumberFieldRealEmbeddingBinding,
    SimpleNumberFieldRealEmbeddingOrder,
    compare_real_embedding_elements,
    embeddings,
)
from jacobian.math.number_theory.number_fields._models import (
    NumberFieldRealEmbeddingOrderRequest,
)
from jacobian.math.number_theory.number_fields._real_embedding_order import (
    NumberFieldRealEmbeddingOrderError,
)
from jacobian.math.number_theory.number_fields._tools import TOOLS
from jacobian.math.number_theory.number_fields.values import (
    RealNumberFieldEmbeddingRecord,
)


def _field(*coefficients: str) -> SimpleNumberFieldPresentation:
    return SimpleNumberFieldPresentation(
        coefficients_descending=tuple(int(coefficient) for coefficient in coefficients)
    )


def _element(
    field: SimpleNumberFieldPresentation,
    *coordinates: int | Fraction,
) -> SimpleNumberFieldElement:
    return SimpleNumberFieldElement(
        presentation=field,
        coefficients_ascending=tuple(
            CanonicalRational.from_fraction(Fraction(coordinate))
            for coordinate in coordinates
        ),
    )


@pytest.fixture(scope="module")
def sqrt_two_records() -> tuple[
    RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
]:
    profile = embeddings(_field("1", "0", "-2"))
    negative, positive = profile.records
    assert isinstance(negative, RealNumberFieldEmbeddingRecord)
    assert isinstance(positive, RealNumberFieldEmbeddingRecord)
    return negative, positive


def _binding(
    element: SimpleNumberFieldElement,
    record: RealNumberFieldEmbeddingRecord,
) -> SimpleNumberFieldRealEmbeddingBinding:
    return SimpleNumberFieldRealEmbeddingBinding(
        element=element,
        embedding_record=record,
    )


@pytest.mark.parametrize("deadline_bound", (False, True))
@pytest.mark.parametrize("degree, coefficient", ((2, -2), (2, 1), (4, Fraction(-3, 2))))
def test_scaled_generator_power_is_isolated_at_each_real_root(
    deadline_bound: bool, degree: int, coefficient: int | Fraction
) -> None:
    field = _field("1", *(("0",) * (degree - 1)), "-2")
    scaled = _element(field, *((0,) * (degree - 1)), coefficient)
    zero = _element(field, *((0,) * degree))
    real_records = [
        record
        for record in embeddings(field).records
        if isinstance(record, RealNumberFieldEmbeddingRecord)
    ]
    assert [record.embedding.root.real_root_index for record in real_records] == [0, 1]
    for record in real_records:
        now = monotonic()
        with (
            request_execution(now, outer_deadline=now + 60)
            if deadline_bound
            else nullcontext()
        ):
            result = compare_real_embedding_elements(
                _binding(scaled, record), _binding(zero, record)
            )
        low = result.difference_enclosure.lower.as_fraction()
        high = result.difference_enclosure.upper.as_fraction()
        assert result.difference.element == scaled
        # For alpha**degree = 2, (c * alpha**(degree-1))**degree is rational.
        power = coefficient**degree * 2 ** (degree - 1)
        if (coefficient > 0) == (record.embedding.root.real_root_index == 1):
            assert (
                result.order == "GT" and low > 0 and low**degree < power < high**degree
            )
        else:
            assert (
                result.order == "LT" and high < 0 and high**degree < power < low**degree
            )


def test_exact_quotient_equality_does_not_depend_on_the_selected_embedding(
    sqrt_two_records: tuple[
        RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
    ],
) -> None:
    negative, positive = sqrt_two_records
    value = _element(negative.embedding.presentation, Fraction(2, 3), -5)

    for record in (negative, positive):
        result = compare_real_embedding_elements(
            _binding(value, record), _binding(value, record)
        )
        assert result.order == "EQ"
        assert all(
            coordinate.as_fraction() == 0
            for coordinate in result.difference.element.coefficients_ascending
        )
        assert result.difference_enclosure.lower.as_fraction() == 0
        assert result.difference_enclosure.interval_type == "SINGLETON"


def test_rational_difference_uses_exact_singleton_evidence(
    sqrt_two_records: tuple[
        RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
    ],
) -> None:
    record = sqrt_two_records[0]
    result = compare_real_embedding_elements(
        _binding(_element(record.embedding.presentation, Fraction(3, 2), 0), record),
        _binding(_element(record.embedding.presentation, 1, 0), record),
    )

    assert result.order == "GT"
    assert result.difference_enclosure.lower.as_fraction() == Fraction(1, 2)
    assert result.difference_enclosure.interval_type == "SINGLETON"


def test_binding_is_structural_but_consumer_rejects_a_forged_record(
    sqrt_two_records: tuple[
        RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
    ],
) -> None:
    record = sqrt_two_records[1]
    forged_data = record.model_dump(mode="json")
    forged_data["isolating_interval"] = {
        "lower": {"num": "2", "den": "1"},
        "upper": {"num": "3", "den": "1"},
        "interval_type": "OPEN",
    }
    forged = RealNumberFieldEmbeddingRecord.model_validate_json(json.dumps(forged_data))
    binding = _binding(_element(record.embedding.presentation, 0, 1), forged)

    with pytest.raises(NumberFieldRealEmbeddingOrderError) as caught:
        compare_real_embedding_elements(binding, binding)

    assert caught.value.reason == "embedding_record_not_recognized"


def test_consumer_rejects_a_structurally_valid_reducible_presentation() -> None:
    field = _field("1", "0", "-1")
    record = RealNumberFieldEmbeddingRecord.model_validate_json(
        json.dumps(
            {
                "kind": "REAL",
                "embedding": {
                    "kind": "REAL",
                    "presentation": field.model_dump(mode="json"),
                    "root": {
                        "polynomial": ["1", "0", "-1"],
                        "real_root_index": 0,
                    },
                },
                "isolating_interval": {
                    "lower": {"num": "-2", "den": "1"},
                    "upper": {"num": "0", "den": "1"},
                    "interval_type": "OPEN",
                },
            }
        )
    )
    binding = _binding(_element(field, 0, 1), record)

    with pytest.raises(NumberFieldRealEmbeddingOrderError) as caught:
        compare_real_embedding_elements(binding, binding)

    assert caught.value.reason == "embedding_not_irreducible"


def test_comparison_rejects_foreign_selected_records_before_recognition(
    sqrt_two_records: tuple[
        RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
    ],
) -> None:
    negative, positive = sqrt_two_records
    alpha = _element(negative.embedding.presentation, 0, 1)

    with pytest.raises(NumberFieldRealEmbeddingOrderError) as caught:
        compare_real_embedding_elements(
            _binding(alpha, negative), _binding(alpha, positive)
        )

    assert caught.value.reason == "embedding_record_mismatch"


def test_binding_schema_rejects_a_nonreal_embedding_record() -> None:
    nonreal = embeddings(_field("1", "0", "1")).records[0]

    with pytest.raises(ValidationError):
        SimpleNumberFieldRealEmbeddingBinding.model_validate(
            {
                "element": _element(nonreal.embedding.presentation, 0, 1).model_dump(
                    mode="json"
                ),
                "embedding_record": nonreal.model_dump(mode="json"),
            }
        )


def test_result_round_trips_without_replaying_recognition(
    sqrt_two_records: tuple[
        RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
    ],
) -> None:
    record = sqrt_two_records[1]
    result = compare_real_embedding_elements(
        _binding(_element(record.embedding.presentation, 0, 1), record),
        _binding(_element(record.embedding.presentation, 1, 0), record),
    )

    assert (
        SimpleNumberFieldRealEmbeddingOrder.model_validate_json(
            result.model_dump_json(), strict=True
        )
        == result
    )
    assert "comparison_basis" not in result.model_dump()
    assert (
        "comparison_basis"
        not in SimpleNumberFieldRealEmbeddingOrder.model_json_schema()["properties"]
    )


def test_catalog_operation_runs_its_declared_example() -> None:
    operation = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "number_field.real_embedding.element_order.compare"
    )
    request = NumberFieldRealEmbeddingOrderRequest.model_validate_json(
        json.dumps(operation.examples[0].input)
    )

    result = operation.run(request)

    assert result.order == "GT"
    assert result.difference_enclosure.lower.as_fraction() == Fraction(1, 2)


def test_catalog_operation_projects_unrecognized_record_as_a_typed_error(
    sqrt_two_records: tuple[
        RealNumberFieldEmbeddingRecord, RealNumberFieldEmbeddingRecord
    ],
) -> None:
    record = sqrt_two_records[0]
    forged_data = record.model_dump(mode="json")
    forged_data["isolating_interval"] = {
        "lower": {"num": "-3", "den": "1"},
        "upper": {"num": "-2", "den": "1"},
        "interval_type": "OPEN",
    }
    forged = RealNumberFieldEmbeddingRecord.model_validate_json(json.dumps(forged_data))
    binding = _binding(_element(record.embedding.presentation, 0, 1), forged)
    request = NumberFieldRealEmbeddingOrderRequest(left=binding, right=binding)
    operation = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "number_field.real_embedding.element_order.compare"
    )

    with pytest.raises(OperationDomainValidationError) as caught:
        operation.run(request)

    error = caught.value.errors()[0]
    assert error["loc"] == ("left", "embedding_record")
    assert error["type"] == (
        "number_field.real_embedding_order.embedding_record_not_recognized"
    )
