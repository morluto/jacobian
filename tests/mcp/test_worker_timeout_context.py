"""Both SDK entry points retain source-authored context from a real worker."""

import asyncio
import json
import logging
from typing import Any

import pytest
from mcp.types import TextContent
from tests.support.chromatic_timeout import (
    chromatic_timeout_request,
    chromatic_timeout_worker_output,
    patch_chromatic_clock,
)

from jacobian._execution import TimeoutOwner, request_execution
from jacobian.catalog.catalog import Catalog
from jacobian.math.graphs.optimization import (
    _chromatic_bipartition_process as process_owner,
)
from jacobian.math.graphs.optimization._chromatic_bipartition import (
    CHROMATIC_BIPARTITION_OPERATION,
)
from jacobian.mcp.direct_tools import direct_operation_tools
from jacobian.mcp.runtime import AppState
from jacobian.mcp.server import _build_server
from jacobian.process import BoundedProcessResult
from mcp import Client


@pytest.mark.parametrize(
    (
        "direct",
        "outer",
        "outer_owner",
        "supervisor_timeout",
        "expected_owner",
        "retains_context",
    ),
    [
        (
            False,
            None,
            TimeoutOwner.CALLER_DEADLINE,
            False,
            TimeoutOwner.OPERATION_WALL,
            True,
        ),
        (
            True,
            101.0,
            TimeoutOwner.CALLER_DEADLINE,
            True,
            TimeoutOwner.CALLER_DEADLINE,
            False,
        ),
        (
            False,
            105.0,
            TimeoutOwner.BACKEND_TIMEOUT,
            False,
            TimeoutOwner.BACKEND_TIMEOUT,
            False,
        ),
        (
            True,
            110.0,
            TimeoutOwner.BACKEND_TIMEOUT,
            True,
            TimeoutOwner.OPERATION_WALL,
            True,
        ),
    ],
    ids=["authored-wall", "earlier-caller", "tied-backend", "supervisor-authored-wall"],
)
def test_worker_timeout_context_through_sdk(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    direct: bool,
    outer: float | None,
    retains_context: bool,
    expected_owner: TimeoutOwner,
    supervisor_timeout: bool,
    outer_owner: TimeoutOwner,
) -> None:
    wall_seconds = 5
    request = chromatic_timeout_request(wall_seconds)
    clock = [100.0]
    completed_calls = 0

    def complete(*args: object, **kwargs: object) -> BoundedProcessResult:
        nonlocal completed_calls
        completed_calls += 1
        input_bytes = kwargs["input_bytes"]
        assert isinstance(input_bytes, bytes)
        clock[0] = 100.5
        output, solver_timeouts = chromatic_timeout_worker_output(
            monkeypatch, input_bytes
        )
        assert len(solver_timeouts) == 1
        assert json.loads(output)["configured_seconds"] == wall_seconds
        assert len(output) <= 160
        return BoundedProcessResult(0, output, b"", False, False, supervisor_timeout)

    patch_chromatic_clock(monkeypatch, clock)
    monkeypatch.setattr(process_owner, "run_bounded_process", complete)
    operation = CHROMATIC_BIPARTITION_OPERATION
    catalog = Catalog((operation,))
    server = _build_server(
        state=AppState(operation_catalog=catalog),
        evaluation_tools=direct_operation_tools(catalog) if direct else (),
    )
    payload = request.model_dump(mode="json")

    async def scenario() -> Any:
        async with Client(server, raise_exceptions=False) as client:
            return await client.call_tool(
                operation.operation_id if direct else "math.run",
                payload
                if direct
                else {"operation_id": operation.operation_id, "payload": payload},
            )

    with (
        request_execution(100.0, outer_deadline=outer, timeout_owner=outer_owner),
        caplog.at_level(logging.ERROR, logger="jacobian.mcp.tools"),
    ):
        result = asyncio.run(scenario())
    assert result.is_error
    assert result.structured_content is None
    assert isinstance(result.content[0], TextContent)
    text = result.content[0].text
    expected: dict[str, object] = {
        "code": "OPERATION_TIMEOUT",
        "message": "operation deadline expired",
        "operation_id": operation.operation_id,
        "stage": "operation_execution",
        "timeout_owner": expected_owner.value,
        "deterministic_work_remains_fixed": False,
    }
    if retains_context:
        expected["configured_seconds"] = wall_seconds
        expected["adjustable_field_path"] = ["resource_budget", "wall_seconds"]
    assert json.loads(text[text.index("{") :]) == expected
    assert completed_calls == 1
    assert not [
        record
        for record in caplog.records
        if record.name == "jacobian.mcp.tools" and record.exc_info
    ]
