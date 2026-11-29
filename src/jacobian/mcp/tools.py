"""MCP tool handlers for the operation surface."""

from __future__ import annotations

import json
from typing import Any

import anyio
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from jacobian.backends import check_backend
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationId, OperationResult
from jacobian.dispatch import project_operation_result
from jacobian.mcp.invocation import run_mcp_operation, unknown_operation_error_detail
from jacobian.mcp.models import (
    OperationCursor,
    OperationDiscoveryError,
    OperationFindOperationId,
    OperationFindResponse,
    OperationInspectionResult,
    OperationMatchLimit,
    OperationNamespace,
    OperationNeed,
    OperationSearchMode,
)
from jacobian.mcp.projections import _operation_match_response
from jacobian.mcp.runtime import AppState, _state


def _find_invalid_request_error(
    message: str, *, hint: str, locations: tuple[str, ...]
) -> ToolError:
    diagnostic: dict[str, Any] = {
        "code": "INVALID_REQUEST",
        "stage": "operation_discovery",
        "errors": [
            {
                "location": list(locations),
                "code": "invalid_request",
                "message": message,
            }
        ],
        "hint": hint,
        "message": message,
    }
    return ToolError(json.dumps(diagnostic, separators=(",", ":")))


async def math_find(
    query: OperationNeed | None = None,
    operation_id: OperationFindOperationId | None = None,
    namespace: OperationNamespace = None,
    limit: OperationMatchLimit | None = None,
    cursor: OperationCursor = None,
    search_mode: OperationSearchMode = "precise",
    *,
    ctx: Context[AppState, Any],
) -> OperationFindResponse:
    """Discover operations without blocking the MCP event loop."""

    active_catalog = _state(ctx).operation_catalog
    return await anyio.to_thread.run_sync(
        _math_find_sync,
        query,
        operation_id,
        namespace,
        limit,
        cursor,
        search_mode,
        active_catalog,
        abandon_on_cancel=True,
    )


def _math_find_sync(
    query: OperationNeed | None,
    operation_id: OperationFindOperationId | None,
    namespace: OperationNamespace,
    limit: OperationMatchLimit | None,
    cursor: OperationCursor,
    search_mode: OperationSearchMode,
    active_catalog: Catalog,
) -> OperationFindResponse:
    if query is not None and operation_id is not None:
        raise _find_invalid_request_error(
            "Provide exactly one of query or operation_id, not both.",
            hint="Remove operation_id for a search, or remove query for inspection.",
            locations=("query", "operation_id"),
        )
    if operation_id is not None and (
        namespace is not None
        or limit is not None
        or cursor is not None
        or search_mode != "precise"
    ):
        raise _find_invalid_request_error(
            "namespace, limit, cursor, and search_mode are only valid with query.",
            hint="Remove search options when inspecting an operation_id.",
            locations=("namespace", "limit", "cursor", "search_mode"),
        )

    if query is not None:
        match_response = _operation_match_response(
            active_catalog,
            need=query,
            namespace=namespace,
            limit=limit if limit is not None else 10,
            cursor=cursor,
            search_mode=search_mode,
        )
        return OperationFindResponse(root=match_response)

    if operation_id is None:
        raise _find_invalid_request_error(
            "Provide exactly one of query or operation_id.",
            hint="Use query to search, or operation_id to inspect one operation.",
            locations=("query", "operation_id"),
        )
    descriptor = active_catalog.inspect(operation_id)
    if descriptor is None:
        return OperationFindResponse(
            root=OperationDiscoveryError(
                kind="error",
                error=unknown_operation_error_detail(operation_id),
            )
        )
    return OperationFindResponse(
        OperationInspectionResult(
            kind="operation",
            operation=descriptor,
            backend_availability=tuple(
                check_backend(name) for name in descriptor.runtime_requirements
            ),
        )
    )


async def math_run(
    operation_id: OperationId,
    payload: dict[str, Any],
    *,
    ctx: Context[AppState, Any],
) -> OperationResult:
    """Run one math tool. Role comes from the tool ID."""
    return await run_mcp_operation(
        operation_id, payload, ctx, projector=project_operation_result
    )
