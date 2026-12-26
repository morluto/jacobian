"""Availability and missing-runtime recovery through the real MCP adapter."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.mcp.direct_tools import direct_operation_tools
from jacobian.mcp.runtime import AppState
from jacobian.mcp.server import _build_server
from mcp import Client


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize(
    "operation_id",
    [
        "polynomial.ideal.radical.compute",
        "algebraic_geometry.projective_plane_curve.singularity_profile.compute",
    ],
)
def test_missing_singular_is_inspectable_and_actionable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    direct: bool,
    operation_id: str,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    operation = Catalog.open().operation(operation_id)
    assert operation is not None
    payload = copy.deepcopy(operation.examples[0].input)
    if operation_id.startswith("algebraic_geometry."):
        for term in payload["polynomial"]["polynomial"]["terms"]:
            term["exponents"] = [2 * exponent for exponent in term["exponents"]]
    catalog = Catalog((operation,))
    server = _build_server(
        state=AppState(operation_catalog=catalog),
        evaluation_tools=direct_operation_tools(catalog) if direct else (),
    )

    async def scenario() -> None:
        async with Client(server, raise_exceptions=False) as client:
            inspection = await client.call_tool(
                "math.find", {"operation_id": operation_id}
            )
            assert inspection.structured_content is not None
            assert inspection.structured_content["operation"][
                "runtime_requirements"
            ] == ["singular"]
            [availability] = inspection.structured_content["backend_availability"]
            assert availability["status"] == "MISSING"
            assert availability["backend"] == "singular"
            tool_name = operation_id if direct else "math.run"
            result = await client.call_tool(
                tool_name,
                payload
                if direct
                else {
                    "operation_id": operation_id,
                    "payload": payload,
                },
            )
            assert result.is_error
            messages = [item.text for item in result.content if item.type == "text"]
            diagnostic = json.loads(
                messages[0].removeprefix(f"Error executing tool {tool_name}: ")
            )
            assert diagnostic["code"] == "BACKEND_UNAVAILABLE"
            assert diagnostic["stage"] == "backend_execution"
            assert diagnostic["operation_id"] == operation_id
            assert diagnostic["backend"] == availability["backend"]
            assert (
                diagnostic["required_version"]
                == availability["required_version"]
                == "4.4.x"
            )
            assert "server operator" in diagnostic["hint"]

    asyncio.run(scenario())
