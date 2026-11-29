"""Both real SDK entry points retain the serving context's enclosing deadline."""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from mcp.types import TextContent

from jacobian._execution import (
    request_execution,
)
from jacobian.catalog.catalog import Catalog
from jacobian.math.graphs.optimization._chromatic_bipartition import (
    CHROMATIC_BIPARTITION_OPERATION,
)
from jacobian.mcp.direct_tools import direct_operation_tools
from jacobian.mcp.runtime import AppState
from jacobian.mcp.server import _build_server
from mcp import Client


@pytest.mark.parametrize("direct", [False, True], ids=["math-run", "direct"])
def test_serving_deadline_reaches_dispatch_through_sdk(direct: bool) -> None:
    catalog = Catalog((CHROMATIC_BIPARTITION_OPERATION,))
    server = _build_server(
        state=AppState(operation_catalog=catalog),
        evaluation_tools=direct_operation_tools(catalog) if direct else (),
    )
    payload = {
        "graph": {"vertices": [], "edges": []},
        "s": 1,
        "t": 1,
        "resource_budget": {"wall_seconds": 120},
    }
    operation_id = CHROMATIC_BIPARTITION_OPERATION.operation_id

    async def scenario() -> None:
        async with Client(server, raise_exceptions=False) as client:
            response = await client.call_tool(
                operation_id if direct else "math.run",
                payload
                if direct
                else {"operation_id": operation_id, "payload": payload},
            )
        assert response.is_error
        content = response.content[0]
        assert isinstance(content, TextContent)
        diagnostic = json.loads(content.text[content.text.index("{") :])
        assert diagnostic["code"] == "OPERATION_TIMEOUT"
        assert diagnostic["operation_id"] == operation_id
        assert diagnostic["timeout_owner"] == "caller_deadline"
        assert diagnostic["stage"] == "request_parsing"

    now = time.monotonic()
    with request_execution(now - 10, outer_deadline=now - 1):
        asyncio.run(scenario())
