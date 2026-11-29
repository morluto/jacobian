"""Execute an authorized MCP operation and project its failure at the transport boundary."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from jacobian._execution import (
    OperationBackendError,
    OperationExecutionCancelledError,
    OperationResourceExhaustedError,
)
from jacobian._models import StrictModel
from jacobian.backends import BackendUnavailableError
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationId, OperationResourceAdmissionError
from jacobian.dispatch import (
    OperationDomainValidationError,
    OperationExecutionTimeoutError,
    OperationRequestValidationError,
    _OperationResolutionError,
    execute_operation,
)
from jacobian.mcp.models import (
    OperationDiscoveryErrorDetail,
    OperationInvalidRequestData,
    OperationResourceAdmissionData,
    OperationValidationIssue,
)
from jacobian.mcp.progress import run_with_mcp_progress
from jacobian.mcp.runtime import AppState, _state

_MAX_VALIDATION_ERRORS = 64
_MAX_VALIDATION_LOCATION_COMPONENTS = 32
_MAX_VALIDATION_LOCATION_LENGTH = 128
# Keep the pre-refactor logger name so operational records stay comparable
# across the move from jacobian.mcp.tools; boundary tests assert on it.
logger = logging.getLogger("jacobian.mcp.tools")


def unknown_operation_error_detail(operation_id: str) -> OperationDiscoveryErrorDetail:
    return OperationDiscoveryErrorDetail(
        code="UNKNOWN_OPERATION",
        stage="operation_resolution",
        message=f"Unknown operation: {operation_id}",
        hint=(
            "Call math.find with a local mathematical need to match installed "
            "operations."
        ),
    )


async def run_mcp_operation[T](
    operation_id: OperationId,
    payload: dict[str, Any],
    ctx: Context[AppState, Any],
    *,
    projector: Callable[[OperationId, StrictModel, float], T],
    catalog: Catalog | None = None,
) -> T:
    """Authorize, dispatch and translate errors for either MCP entry point."""
    state = _state(ctx)
    if state.authorize is not None:
        state.authorize()
    active_catalog = state.operation_catalog if catalog is None else catalog
    # MCP 2.1 exposes its request cancellation signal through this SDK seam.
    cancellation = ctx.request_context.session._request_outbound.cancel_requested
    try:
        return await run_with_mcp_progress(
            lambda progress_sink: execute_operation(
                operation_id,
                payload,
                active_catalog,
                projector=projector,
                cancellation_signal=cancellation,
                progress_sink=progress_sink,
            ),
            ctx.report_progress,
        )
    except _OperationResolutionError as exc:
        raise ToolError(
            unknown_operation_error_detail(operation_id).model_dump_json()
        ) from exc
    except (OperationRequestValidationError, OperationDomainValidationError) as exc:
        raise _invalid_request_error(operation_id, exc) from exc
    except OperationExecutionTimeoutError as exc:
        raise _execution_tool_error(
            code="OPERATION_TIMEOUT",
            operation_id=operation_id,
            stage=exc.stage,
            timeout=exc,
        ) from exc
    except OperationExecutionCancelledError as exc:
        raise _execution_tool_error(
            code="OPERATION_CANCELLED", operation_id=operation_id, stage=exc.stage
        ) from exc
    except OperationResourceExhaustedError as exc:
        raise _execution_tool_error(
            code="RESOURCE_EXHAUSTED",
            operation_id=operation_id,
            stage=exc.stage,
            resource=exc.resource,
            hint=_work_limit_hint(operation_id) if exc.resource == "work" else None,
        ) from exc
    except OperationBackendError as exc:
        logger.exception(
            "operation backend failure operation_id=%s reason=%s",
            operation_id,
            exc.reason,
        )
        raise _execution_tool_error(
            code="OPERATION_FAILED", operation_id=operation_id, stage=exc.stage
        ) from exc
    except BackendUnavailableError as exc:
        raise _backend_unavailable_error(operation_id, exc) from exc
    except (MCPError, ToolError):
        raise
    except Exception as exc:
        logger.exception("unexpected operation failure operation_id=%s", operation_id)
        raise ToolError("operation execution failed") from exc


def _work_limit_hint(operation_id: str) -> str | None:
    if operation_id == "smt.unsat_core":
        return "Adjust rlimit within its admitted range; timeout_ms does not increase the work allowance."
    if operation_id in {"sat.solve", "smt.solve"}:
        return "timeout_ms does not increase the fixed work allowance."
    if operation_id in {
        "optimization.linear.rational_optimum.compute",
        "optimization.linear.rational_general_optimum.compute",
    }:
        return (
            "The exact basis search reached its fixed scalar-update allowance. "
            "If exact primal-dual candidates are available, submit them to "
            "optimization.linear.rational_optimality.check."
        )
    if operation_id in {
        "graph.k_regular_subgraph.find",
        "graph.cycle.fixed_length.decide",
        "graph.subgraph_pattern.find",
        "graph.edge_colored_subgraph_pattern.find",
        "hypergraph.nonmonochromatic_vertex_coloring.q_decide",
    }:
        return (
            "The bounded search prefix found no witness; this does not "
            "establish a negative result. Reduce the search space enough "
            "for the operation to complete within its fixed work allowance."
        )
    return None


def _invalid_request_error(
    operation_id: OperationId,
    error: OperationRequestValidationError | OperationDomainValidationError,
) -> ToolError:
    """Project one owner-bound rejection without reflecting caller values."""

    records = error.errors()
    issues = _bounded_validation_issues(records)
    omitted_error_count = len(records) - len(issues)
    if isinstance(error, OperationResourceAdmissionError):
        data: OperationInvalidRequestData | OperationResourceAdmissionData = (
            OperationResourceAdmissionData(
                operation_id=operation_id,
                errors=issues,
                omitted_error_count=omitted_error_count,
            )
        )
        message = "operation request exceeds its admitted resource envelope"
    else:
        data = OperationInvalidRequestData(
            operation_id=operation_id,
            errors=issues,
            omitted_error_count=omitted_error_count,
        )
        message = "operation payload failed validation"
    diagnostic = data.model_dump(mode="json")
    diagnostic["message"] = message
    return ToolError(json.dumps(diagnostic, separators=(",", ":"), sort_keys=True))


def _backend_unavailable_error(
    operation_id: str, error: BackendUnavailableError
) -> ToolError:
    """Expose backend recovery without changing a mathematical result schema."""

    return ToolError(
        json.dumps(
            {
                "code": "BACKEND_UNAVAILABLE",
                "stage": "backend_execution",
                "operation_id": operation_id,
                "backend": error.backend,
                "required_version": error.required_version,
                "hint": error.installation,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def _execution_tool_error(
    *,
    code: str,
    operation_id: str,
    stage: str,
    resource: str | None = None,
    hint: str | None = None,
    timeout: OperationExecutionTimeoutError | None = None,
) -> ToolError:
    """Project bounded operation context through the SDK's text-only tool error."""

    messages = {
        "OPERATION_TIMEOUT": "operation deadline expired",
        "OPERATION_CANCELLED": "operation was cancelled",
        "RESOURCE_EXHAUSTED": "operation exhausted its resource allowance",
        "OPERATION_FAILED": "operation backend failed",
    }
    diagnostic: dict[str, Any] = {
        "code": code,
        "operation_id": operation_id,
        "stage": stage,
        "message": messages[code],
    }
    if resource is not None:
        diagnostic["resource"] = resource
    if timeout is not None:
        diagnostic["timeout_owner"] = timeout.timeout_owner
        if timeout.configured_seconds is not None:
            diagnostic["configured_seconds"] = timeout.configured_seconds
        if timeout.elapsed_seconds is not None:
            diagnostic["elapsed_seconds"] = timeout.elapsed_seconds
        if timeout.adjustable_field_path is not None:
            diagnostic["adjustable_field_path"] = list(timeout.adjustable_field_path)
        if timeout.maximum_seconds is not None:
            diagnostic["maximum_seconds"] = timeout.maximum_seconds
        diagnostic["deterministic_work_remains_fixed"] = (
            timeout.deterministic_work_remains_fixed
        )
    if hint is not None:
        diagnostic["hint"] = hint
    return ToolError(
        json.dumps(
            diagnostic,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def _bounded_validation_issues(
    errors: Sequence[Mapping[str, Any]],
) -> tuple[OperationValidationIssue, ...]:
    """Build bounded field diagnostics without reflecting raw caller input."""

    issues: list[OperationValidationIssue] = []
    for error in errors[:_MAX_VALIDATION_ERRORS]:
        issues.append(
            OperationValidationIssue(
                location=_bounded_validation_location(error["loc"]),
                code=str(error["type"]),
                message=_bounded_text(str(error["msg"]), 1_024),
            )
        )
    return tuple(issues)


def _bounded_validation_location(value: Any) -> tuple[str | int, ...]:
    """Sanitize caller-controlled Pydantic locations for recovery output."""

    location: list[str | int] = []
    for component in value:
        if isinstance(component, str):
            location.append(_bounded_text(component, _MAX_VALIDATION_LOCATION_LENGTH))
        elif type(component) is int:
            location.append(component)
        if len(location) == _MAX_VALIDATION_LOCATION_COMPONENTS:
            break
    return tuple(location)


def _bounded_text(value: str, maximum_length: int) -> str:
    return (
        value if len(value) <= maximum_length else f"{value[: maximum_length - 3]}..."
    )
