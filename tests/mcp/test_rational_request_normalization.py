"""Live MCP inspection, normalized exact results, refusal, and recovery."""

import asyncio
import json

from jsonschema import Draft202012Validator
from mcp.types import TextContent

from jacobian.mcp.server import create_server
from mcp import Client


def test_mcp_rational_ingress_schema_composition_and_recovery() -> None:
    async def scenario() -> None:
        async with Client(create_server(), raise_exceptions=False) as client:
            operation_id = "matrix.determinant.compute"
            inspected = await client.call_tool(
                "math.find", {"operation_id": operation_id}
            )
            assert not inspected.is_error
            assert inspected.structured_content is not None
            schema = inspected.structured_content["operation"]["input_schema"]
            matrix = schema["properties"]["matrix"]
            assert matrix["properties"]["column_count"]["maximum"] == 128
            validator = Draft202012Validator(schema)
            for numerator, denominator, expected in [
                ("2", "-4", {"num": "-1", "den": "2"}),
                ("0", "-5", {"num": "0", "den": "1"}),
                ("1", "0", None),
                ("1", 2, None),
                ("2" + "0" * 256, "4" + "0" * 256, None),
            ]:
                value = {"num": numerator, "den": denominator}
                payload = {"matrix": {"entries": [[value]]}}
                assert validator.is_valid(payload) == (expected is not None), value
                result = await client.call_tool(
                    "math.run", {"operation_id": operation_id, "payload": payload}
                )
                if expected is not None:
                    assert not result.is_error
                    assert result.structured_content is not None
                    assert (
                        result.structured_content["output"]["determinant"] == expected
                    )
                    continue
                assert result.is_error
                assert isinstance(result.content[0], TextContent)
                text = result.content[0].text
                diagnostic = json.loads(text[text.index("{") :])
                assert diagnostic["code"] == "INVALID_REQUEST"
                assert diagnostic["operation_id"] == operation_id
            recovered = await client.call_tool(
                "math.run",
                {
                    "operation_id": "matrix.rational_linear_system.solve",
                    "payload": {
                        "matrix": {"entries": [[{"num": "2", "den": "4"}]]},
                        "rhs": [{"num": "-6", "den": "-8"}],
                    },
                },
            )
            assert not recovered.is_error
            assert recovered.structured_content is not None
            assert recovered.structured_content["output"]["solution"] == [
                {"num": "3", "den": "2"}
            ]

    asyncio.run(scenario())
