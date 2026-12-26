from typing import Any

from jacobian.canonical import encode_strict_json
from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation


def _example(name: str) -> dict[str, Any]:
    catalog = Catalog.open()
    operation_id = f"elliptic_curve.finite_field.{name}"
    operation = catalog.operation(operation_id)
    assert operation is not None
    result = invoke_operation(operation_id, operation.examples[0].input, catalog)
    decoded = operation.result_type.model_validate_json(
        encode_strict_json(result.output)
    )
    assert decoded.model_dump(mode="json") == result.output
    return result.output


def test_model_isomorphism_public_example_composes_through_dispatch() -> None:
    output = _example("isomorphism.decide")
    assert output["isomorphic"] is True
    assert output["scaling"] is not None


def test_group_structure_operation_is_published_and_serializable() -> None:
    output = _example("group_structure.compute")
    assert output["group"]["invariant_factors"] == ["9"]
    assert len(output["generators"]) == 1


def test_point_order_operation_is_published_and_serializable() -> None:
    output = _example("point.order.compute")
    assert output["group_cardinality"] == 9
    assert output["order"] == 9
    assert output["annihilating_multiple"]["at_infinity"] is True
    assert [
        (witness["prime"], witness["reduced_scalar"])
        for witness in output["prime_divisor_witnesses"]
    ] == [(3, 3)]


def test_isogeny_class_operation_is_published_and_serializable() -> None:
    output = _example("isogeny_class.decide")
    assert output["same_isogeny_class"] is False
    assert output["first_frobenius_polynomial"] == [5, 3, 1]
    assert output["second_frobenius_polynomial"] == [5, 1, 1]


def test_finite_field_addition_is_published_and_runs_through_catalog() -> None:
    output = _example("point.add.compute")
    assert output["point"]["at_infinity"] is False
    assert output["point"]["x"]["coordinates"] == ["3"]
    assert output["point"]["y"]["coordinates"] == ["4"]


def test_extension_count_catalog_example_runs_with_typed_output() -> None:
    output = _example("extension_counts.compute")
    assert [(entry["degree"], entry["cardinality"]) for entry in output["counts"]] == [
        (1, "9"),
        (2, "27"),
    ]
