from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parents[2]


JOB = (
    ROOT
    / "benchmarks"
    / "datasets"
    / "mathematical-benchmarks-v1"
    / "jobs"
    / "jacobian-observation.json"
)
CONTROL_JOB = ROOT / "benchmarks" / "config" / "mathematical-benchmarks-v1-control.json"
MCP_CONFIG = ROOT / "benchmarks" / "config" / "jacobian.mcp.json"
LOOPBACK_MCP_CONFIG = ROOT / "benchmarks" / "config" / "jacobian-loopback.mcp.json"


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_observation_mcp_config_is_external_to_the_task_job() -> None:
    for path in (JOB, CONTROL_JOB):
        agents = _read_json(path)["agents"]
        assert isinstance(agents, list) and agents
        for agent in agents:
            assert isinstance(agent, dict) and "mcp_servers" not in agent

    for config, host in ((MCP_CONFIG, "jacobian"), (LOOPBACK_MCP_CONFIG, "127.0.0.1")):
        assert _read_json(config)["mcp_servers"] == [
            {
                "name": "jacobian",
                "transport": "streamable-http",
                "url": f"http://{host}:8000/mcp",
            }
        ]
