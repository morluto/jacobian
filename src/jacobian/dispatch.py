"""Strict parsing and stateless execution for one ``math.run`` call."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from pydantic import BaseModel, ValidationError

from jacobian._execution import (
    OperationExecutionStage,
    OperationExecutionTimeoutError,
    ProgressSink,
    RequestCancellationSignal,
    TimeoutOwner,
    current_request_execution,
    request_cancellation,
    request_checkpoint,
    request_execution,
    request_stage,
)
from jacobian._models import StrictModel
from jacobian.canonical import (
    CanonicalizationError,
    encode_strict_json,
)
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationId,
    OperationResult,
)


class OperationRequestValidationError(ValueError):
    """A selected operation rejected its caller-supplied request payload."""

    def __init__(
        self,
        cause: ValidationError | CanonicalizationError,
    ) -> None:
        self.cause = cause
        super().__init__("operation payload failed validation")

    def errors(self) -> Sequence[Mapping[str, Any]]:
        if isinstance(self.cause, ValidationError):
            return self.cause.errors(
                include_url=False,
                include_context=False,
                include_input=True,
            )
        return [
            {
                "loc": (),
                "type": "canonicalization_error",
                "msg": str(self.cause),
                "input": None,
            }
        ]


class _OperationResolutionError(ValueError):
    """The immutable catalog has no binding for the requested operation."""


def parse_operation_input[ModelT: BaseModel](
    model: type[ModelT], payload: dict[str, Any]
) -> ModelT:
    """Parse one bounded request once into its owning strict model."""

    # Round-trip through strict JSON so Python-only values cannot bypass the
    # public JSON contract. Dispatch is shared by native, stdio, and HTTP
    # callers, so concrete transport byte ceilings belong in their adapters.
    encoded = encode_strict_json(payload)
    return model.model_validate_json(encoded, strict=True)


def invoke_operation(
    operation_id: OperationId,
    payload: dict[str, Any],
    catalog: Catalog,
) -> OperationResult:
    """Select, parse, call, and project one typed mathematical operation."""

    return execute_operation(
        operation_id,
        payload,
        catalog,
        projector=project_operation_result,
    )


def execute_operation[ProjectedT](
    operation_id: OperationId,
    payload: dict[str, Any],
    catalog: Catalog,
    *,
    projector: Callable[[OperationId, StrictModel, float], ProjectedT],
    cancellation_signal: RequestCancellationSignal | None = None,
    progress_sink: ProgressSink | None = None,
) -> ProjectedT:
    """Own one complete parse, invocation, and projection execution envelope."""

    started = time.monotonic()
    parent = current_request_execution()
    # Snapshot before the child scope resets the bound operation deadline.
    # Keep the original clock for owner allowances and the fresh clock above
    # for this invocation's reported runtime.
    inherited_deadline = parent.deadline if parent is not None else None
    inherited_owner = TimeoutOwner.CALLER_DEADLINE
    if parent is not None:
        inherited_owner = (
            parent.timeout_owner
            if inherited_deadline == parent.outer_deadline
            else TimeoutOwner.OPERATION_WALL
        )
    cancellation_context = (
        request_cancellation(cancellation_signal)
        if cancellation_signal is not None
        else nullcontext()
    )
    with (
        request_execution(
            parent.started_at if parent is not None else started,
            outer_deadline=inherited_deadline,
            timeout_owner=inherited_owner,
            cancellation_signal=cancellation_signal,
            progress_sink=progress_sink,
        ),
        cancellation_context,
    ):
        request_checkpoint("before parsing")
        binding = catalog._binding(operation_id)
        if binding is None:
            raise _OperationResolutionError(f"unknown operation: {operation_id}")
        try:
            with request_stage(OperationExecutionStage.REQUEST_PARSING):
                request = parse_operation_input(binding.request_type, payload)
        except (CanonicalizationError, ValidationError) as exc:
            raise OperationRequestValidationError(exc) from exc
        request_checkpoint(
            "after parsing", public_stage=OperationExecutionStage.REQUEST_PARSING
        )
        result = binding.run(request)
        request_checkpoint("after operation execution")
        with request_stage(OperationExecutionStage.RESULT_PROJECTION):
            projected = projector(operation_id, result, started)
        request_checkpoint(
            "after result projection",
            public_stage=OperationExecutionStage.RESULT_PROJECTION,
        )
        return projected


def project_operation_result(
    operation_id: OperationId,
    result: StrictModel,
    started: float,
) -> OperationResult:
    """Encode the shared native and math.run result envelope."""
    output = result.model_dump(mode="json", by_alias=True)
    return OperationResult(
        operation_id=operation_id,
        runtime_ms=max(0, round((time.monotonic() - started) * 1000)),
        output=output,
    )


__all__ = [
    "OperationDomainValidationError",
    "OperationExecutionTimeoutError",
    "OperationRequestValidationError",
    "execute_operation",
    "invoke_operation",
    "parse_operation_input",
    "project_operation_result",
]
