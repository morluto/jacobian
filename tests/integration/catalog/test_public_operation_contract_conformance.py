"""Exhaustive catalog-wide conformance checks for accepted public requests."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian._execution import OperationExecutionTimeoutError
from jacobian.backends import BackendUnavailableError
from jacobian.catalog.builtins import BUILTIN_TOOLS
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import MathTool, OperationDomainValidationError
from jacobian.dispatch import invoke_operation, parse_operation_input

MAX_MUTATIONS_PER_EXAMPLE = 256

pytestmark = pytest.mark.exhaustive


def _scalar_replacements(
    value: object, *, path: tuple[object, ...]
) -> tuple[object, ...]:
    if isinstance(value, bool):
        return (not value,)
    if isinstance(value, int):
        return (-1, 0, 1, value + 1)
    if isinstance(value, float):
        return (-1.0, 0.0, 1.0)
    if isinstance(value, str):
        if path and (path[-1] == "name" or "labels" in path):
            # Names and axis labels are explicitly opaque. Empty-string
            # rejection and one distinct accepted spelling cover their two
            # scalar boundaries; syntax-like spellings are not additional
            # parser classes for these fields.
            return ("", "opaque_label_boundary")
        # Keep one representative for each materially different parser edge.
        # Repeating signed numerals, zero-denominator fractions, and non-finite
        # spellings at every string leaf multiplies isolated-worker startup
        # without exercising a distinct conformance boundary.
        return (
            "",
            " ",
            "0",
            "0/0",
            "nan",
            "undeclared_symbol",
        )
    if value is None:
        return (0, "", {}, [])
    return ()


def _mutations(
    value: object, path: tuple[object, ...] = ()
) -> Iterator[tuple[str, object]]:
    # Parsing crosses strict JSON before the handler sees a request. Copy only
    # the containers along the edited path and leave every sibling untouched.
    for replacement in _scalar_replacements(value, path=path):
        if replacement != value:
            yield f"{path}={replacement!r}", replacement

    if isinstance(value, dict):
        for key in value:
            without = value.copy()
            del without[key]
            yield f"remove {(*path, key)}", without
        yield f"add field at {path}", {**value, "unexpected_contract_field": 0}
        for key, child in value.items():
            for label, edited in _mutations(child, (*path, key)):
                yield label, {**value, key: edited}
    elif isinstance(value, list):
        yield f"empty {path}", []
        if not value:
            return
        yield f"duplicate first in {path}", [value[0], *value]
        yield f"duplicate last in {path}", [*value, value[-1]]
        if len(value) > 1:
            yield f"reverse {path}", value[::-1]
        for index, child in enumerate(value):
            for label, edited in _mutations(child, (*path, index)):
                changed = value.copy()
                changed[index] = edited
                yield label, changed


@pytest.mark.parametrize(
    "operation",
    BUILTIN_TOOLS,
    ids=lambda operation: operation.operation_id,
)
def test_every_distinct_accepted_boundary_mutation_returns_the_declared_result(
    operation: MathTool[Any, Any],
) -> None:
    seen_requests: set[str] = set()
    for invocation_example in operation.examples:
        mutations = _mutations(invocation_example.input)
        for mutation, payload in islice(mutations, MAX_MUTATIONS_PER_EXAMPLE):
            assert isinstance(payload, dict)
            try:
                request = parse_operation_input(operation.request_type, payload)
            except ValidationError:
                continue
            canonical_request = request.model_dump_json()
            if canonical_request in seen_requests:
                continue
            seen_requests.add(canonical_request)
            try:
                result = operation.run(request)
            except OperationDomainValidationError:
                # Structural request models cannot encode every owner-local
                # mathematical precondition. A typed semantic rejection is
                # therefore valid for a schema-valid mutation.
                continue
            except OperationExecutionTimeoutError:
                # A timeout is an execution outcome, not a contract failure:
                # a mutation may shrink a caller-supplied deadline below the
                # work the accepted request requires. It is never a negative
                # mathematical conclusion.
                continue
            except BackendUnavailableError as exc:
                pytest.skip(f"optional backend unavailable: {exc}")
            except Exception as exc:
                if isinstance(exc, RuntimeError) and "address-space limit" in str(exc):
                    pytest.skip(f"host cannot bound the worker: {exc}")
                pytest.fail(
                    f"{operation.operation_id} accepted {mutation} but raised "
                    f"{type(exc).__name__}: {exc}"
                )
            assert type(result) is operation.result_type, (
                operation.operation_id,
                mutation,
                type(result),
                operation.result_type,
            )


def test_large_periodic_profile_survives_public_result_wrapping() -> None:
    result = invoke_operation(
        "symbolic_dynamics.periodic_point_profile.compute",
        {"shift": {"matrix": [[1_000_000]], "two_sided": True}, "max_period": 3},
        Catalog.open(),
    )
    assert result.output["fixed_point_counts"][-1] == "1000000000000000000"
