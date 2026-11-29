"""Live SDK projections retain VF2's limiting owner through dispatch."""

from __future__ import annotations

import asyncio
import json

import pytest
from mcp.types import TextContent
from tests.support.vf2_timeout import VF2_PAYLOAD, TimeoutPath, patch_vf2_timeout

from jacobian._execution import (
    request_execution,
)
from jacobian.catalog.catalog import Catalog
from jacobian.math.graphs.isomorphism._tools import TOOLS
from jacobian.mcp.direct_tools import direct_operation_tools
from jacobian.mcp.runtime import AppState
from jacobian.mcp.server import _build_server
from mcp import Client


@pytest.mark.parametrize(
    ("direct", "path", "outer", "expected_owner", "configured_seconds"),
    [
        (False, "prelaunch", 190.0, "operation_wall", 60),
        (True, "worker", 130.0, "caller_deadline", None),
    ],
    ids=["source-wall-with-configuration", "caller-deadline-without-configuration"],
)
def test_vf2_timeout_owner_through_sdk(
    monkeypatch: pytest.MonkeyPatch,
    direct: bool,
    path: TimeoutPath,
    outer: float,
    expected_owner: str,
    configured_seconds: int | None,
) -> None:
    operation = TOOLS[0]
    catalog = Catalog((operation,))
    patch_vf2_timeout(monkeypatch, [100.0], path)
    server = _build_server(
        state=AppState(operation_catalog=catalog),
        evaluation_tools=direct_operation_tools(catalog) if direct else (),
    )

    async def scenario() -> None:
        async with Client(server, raise_exceptions=False) as client:
            response = await client.call_tool(
                operation.operation_id if direct else "math.run",
                VF2_PAYLOAD
                if direct
                else {"operation_id": operation.operation_id, "payload": VF2_PAYLOAD},
            )
        assert response.is_error
        content = response.content[0]
        assert isinstance(content, TextContent)
        diagnostic = json.loads(content.text[content.text.index("{") :])
        assert diagnostic["code"] == "OPERATION_TIMEOUT"
        assert diagnostic["timeout_owner"] == expected_owner
        assert diagnostic["stage"] == "operation_execution"
        if configured_seconds is None:
            assert "configured_seconds" not in diagnostic
        else:
            assert diagnostic["configured_seconds"] == configured_seconds
        assert "adjustable_field_path" not in diagnostic

    with request_execution(100.0, outer_deadline=outer):
        asyncio.run(scenario())
