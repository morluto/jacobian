"""Executable contracts for examples advertised by the builtin catalog."""

from __future__ import annotations

import shutil
from copy import deepcopy
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from referencing import Registry
from referencing.jsonschema import DRAFT202012, Schema

from jacobian.canonical import encode_strict_json
from jacobian.catalog.builtins import BUILTIN_TOOLS
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import MathTool
from jacobian.dispatch import OperationRequestValidationError, invoke_operation
from jacobian.math.polynomials.multivariate._factor_backend import (
    factor_worker_containment_available,
)

_CATALOG = Catalog.open()
_SINGULAR_OPERATION_IDS = frozenset(
    {
        "polynomial.ideal.minimal_primes.compute",
        "polynomial.ideal.quotient.compute",
        "polynomial.ideal.radical.compute",
        "polynomial.ideal.saturation.compute",
        "polynomial.map.generic_degree.compute",
    }
)
_FACTOR_WORKER_OPERATION_IDS = frozenset({"polynomial.multivariate.factor.compute"})


def _builtin_operation_parameters() -> tuple[Any, ...]:
    return tuple(
        pytest.param(
            operation,
            id=operation.operation_id,
            marks=(
                pytest.mark.singular_catalog_example
                if operation.operation_id in _SINGULAR_OPERATION_IDS
                else ()
            ),
        )
        for operation in BUILTIN_TOOLS
    )


def _validate_advertised_schema(schema: dict[str, Any]) -> Draft202012Validator:
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    root = DRAFT202012.create_resource(schema)
    registry: Registry[Schema] = Registry()
    pending = [(root, registry.resolver_with_root(root))]
    while pending:
        resource, resolver = pending.pop()
        node = resource.contents
        if isinstance(node, bool):
            continue
        for example in node.get("examples", ()):
            for error in validator.descend(example, node, resolver=resolver):
                raise error
        pending.extend(
            (child, resolver.in_subresource(child)) for child in resource.subresources()
        )
    return validator


def test_advertised_schema_walk_rejects_bad_nested_property_example() -> None:
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "examples": [3, "three"]},
        },
    }
    with pytest.raises(ValidationError, match="three"):
        _validate_advertised_schema(schema)


def test_advertised_schema_walk_accepts_valid_nested_property_examples() -> None:
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "examples": [3]},
        },
    }
    assert isinstance(_validate_advertised_schema(schema), Draft202012Validator)


def test_advertised_schema_walk_reaches_examples_under_local_definitions() -> None:
    schema = {
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/item"}},
        "$defs": {
            "item": {
                "type": "object",
                "properties": {"name": {"type": "string", "examples": ["ok", 7]}},
                "required": ["name"],
            }
        },
    }
    with pytest.raises(ValidationError):
        _validate_advertised_schema(schema)


def test_advertised_schema_walk_resolves_a_local_reference_on_the_example() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {"$ref": "#/$defs/name", "examples": ["alice", 7]},
        },
        "$defs": {"name": {"type": "string"}},
    }
    with pytest.raises(ValidationError):
        _validate_advertised_schema(schema)
    valid = {
        "type": "object",
        "properties": {
            "name": {"$ref": "#/$defs/name", "examples": ["alice"]},
        },
        "$defs": {"name": {"type": "string"}},
    }
    assert isinstance(_validate_advertised_schema(valid), Draft202012Validator)


@pytest.mark.parametrize("operation", _builtin_operation_parameters())
def test_advertised_invocation_example_executes_when_backend_is_available(
    operation: MathTool[Any, Any],
) -> None:
    operation_id = operation.operation_id
    assert _CATALOG.operation(operation_id) is operation
    descriptor = _CATALOG.inspect(operation_id)
    assert descriptor is not None
    examples = operation.examples
    assert examples, f"{operation_id} must advertise one executable example"
    request_validator = _validate_advertised_schema(descriptor.input_schema)
    result_validator = _validate_advertised_schema(descriptor.output_schema)
    for invocation_example in examples:
        request_validator.validate(invocation_example.input)
        operation.request_type.model_validate_json(
            encode_strict_json(invocation_example.input), strict=True
        )

    if operation_id in _SINGULAR_OPERATION_IDS and shutil.which("Singular") is None:
        pytest.skip("the published example is owned by the Singular runtime lane")
    if (
        operation_id in _FACTOR_WORKER_OPERATION_IDS
        and not factor_worker_containment_available()
    ):
        pytest.skip(
            "the published example needs the hard-memory-containment worker lane"
        )
    for invocation_example in examples:
        # Keep each caller independent of the example stored in the catalog.
        payload = deepcopy(invocation_example.input)
        public_result = invoke_operation(
            operation_id,
            payload,
            _CATALOG,
        )
        assert encode_strict_json(payload) == encode_strict_json(
            invocation_example.input
        )
        assert public_result.operation_id == operation_id
        serialized = public_result.output
        assert serialized, f"{operation_id} example produced an empty result"
        result_validator.validate(serialized)
        validated = operation.result_type.model_validate_json(
            encode_strict_json(serialized)
        )
        assert validated.model_dump(mode="json", by_alias=True) == serialized, (
            operation_id,
            serialized,
            validated.model_dump(mode="json", by_alias=True),
        )


def test_fixed_point_prefix_dispatch_preserves_tuple_decoding_and_preflights_source() -> (
    None
):
    """JSON arrays remain valid canonical tuples after fixed-point preflight."""

    operation = _CATALOG.operation("substitution.fixed_point_prefix.compute")
    assert operation is not None
    example = operation.examples[0]

    result = invoke_operation(operation.operation_id, example.input, _CATALOG)
    assert result.output["prefix"]["letters"] == [
        "0",
        "1",
        "0",
        "0",
        "1",
        "0",
        "1",
        "0",
    ]

    oversized_mortal_source = {
        "source": {
            "substitution": {
                "morphism": {
                    "source_alphabet": ["0", "1", "2", "3"],
                    "target_alphabet": ["0", "1", "2", "3"],
                    "images": [["0", *(["1"] * 9_999)], [], ["2"] * 10_000, ["3"]],
                }
            },
            "seed": "0",
        },
        "prefix_length": 1,
    }
    with pytest.raises(OperationRequestValidationError) as error:
        invoke_operation(operation.operation_id, oversized_mortal_source, _CATALOG)
    assert error.value.errors()[0]["type"] == "word.fixed_point_source_occurrence_bound"
    assert (
        "source exceeds the aggregate occurrence bound"
        in error.value.errors()[0]["msg"]
    )
