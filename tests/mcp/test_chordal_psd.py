"""Chordal operations recover from distinct rejection classes on a live client."""

import asyncio
import json

import pytest
from mcp.types import TextContent

from jacobian.math.matrices.chordal_psd._tools import TOOLS as DECOMPOSITION
from jacobian.math.matrices.completion._tools import TOOLS as COMPLETION
from jacobian.mcp.server import create_server
from mcp import Client


@pytest.mark.parametrize(
    "completion", [True, False], ids=["completion", "decomposition"]
)
def test_chordal_rejection_and_recovery(completion: bool) -> None:
    tool = COMPLETION[0] if completion else DECOMPOSITION[0]
    payload = tool.examples[0].input
    request = tool.request_type.model_validate_json(json.dumps(payload))
    if completion:
        bad: dict[str, object] = {
            "matrix": {
                "graph": {"vertex_count": 257, "edges": []},
                "specified_entries": [
                    {"row": i, "column": i, "value": {"num": "1", "den": "1"}}
                    for i in range(257)
                ],
            }
        }
        expected = (
            "RESOURCE_ADMISSION_REJECTED",
            "resource_admission",
            "matrix.chordal_completion.budget",
        )
    else:
        bad = {
            "matrix": {"entries": [[{"num": "-1", "den": "1"}]]},
            "graph": {"vertex_count": 1, "edges": []},
        }
        expected = (
            "INVALID_REQUEST",
            "operation_validation",
            "matrix.chordal_psd.not_psd",
        )

    async def scenario() -> None:
        async with Client(create_server(), raise_exceptions=False) as client:
            rejected = await client.call_tool(
                "math.run", {"operation_id": tool.operation_id, "payload": bad}
            )
            assert rejected.is_error
            content = rejected.content[0]
            assert isinstance(content, TextContent)
            failure = json.loads(
                content.text.removeprefix("Error executing tool math.run: ")
            )
            assert (
                failure["code"],
                failure["stage"],
                failure["errors"][0]["code"],
            ) == expected
            result = await client.call_tool(
                "math.run", {"operation_id": tool.operation_id, "payload": payload}
            )
            assert not result.is_error
            assert result.structured_content is not None
            output = result.structured_content["output"]
            assert output == tool.run(request).model_dump(mode="json")
            if completion:
                return
            local = output["terms"][0]["matrix"]
            inertia = await client.call_tool(
                "math.run",
                {
                    "operation_id": "matrix.inertia.compute",
                    "payload": {"matrix": local},
                },
            )
            assert not inertia.is_error
            assert inertia.structured_content is not None
            assert inertia.structured_content["output"]["n_positive"] == 1
            assert inertia.structured_content["output"]["n_negative"] == 0

    asyncio.run(scenario())
