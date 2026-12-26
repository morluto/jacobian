"""Catalog discovery check for the powerful-number enumeration operations."""

from __future__ import annotations


def test_operation_is_discoverable_with_one_executable_example() -> None:
    from jacobian.catalog.builtins import BUILTIN_TOOLS

    operation = next(
        tool
        for tool in BUILTIN_TOOLS
        if tool.operation_id == "integer.powerful.enumerate"
    )
    assert len(operation.examples) == 1
    example = operation.examples[0]
    request = operation.request_type.model_validate(example.input)
    result = operation.run(request)
    assert result.cutoff == 100
    assert result.family == (1, 4, 8, 9, 16, 25, 27, 32, 36, 49, 64, 72, 81, 100)
    assert result.count == len(result.family)
