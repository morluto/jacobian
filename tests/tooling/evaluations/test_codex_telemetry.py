from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import pytest
from benchmarks.tooling.codex_telemetry import (
    parse_agent_transcript,
    parse_agent_transcript_bytes,
)

from jacobian.canonical import canonicalize_json


class _ToolResult(TypedDict, total=False):
    isError: bool
    content: list[dict[str, object]]
    contents: list[dict[str, object]]


class _ToolCall(TypedDict):
    type: str
    tool: str
    arguments: Mapping[str, object]
    status: str
    result: _ToolResult


class _ToolEvent(TypedDict):
    type: str
    item: _ToolCall


def _tool_event(
    tool: str,
    arguments: Mapping[str, object],
    response: Mapping[str, object],
) -> _ToolEvent:
    return {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": tool,
            "arguments": arguments,
            "status": "completed",
            "result": {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(response)}],
            },
        },
    }


def test_agent_telemetry_records_itemless_turn_usage(tmp_path: Path) -> None:
    usage = {
        "input_tokens": 13550,
        "cached_input_tokens": 13056,
        "cache_write_input_tokens": 0,
        "output_tokens": 2522,
        "reasoning_output_tokens": 1552,
    }
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps({"type": "turn.completed", "usage": usage}) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["usage"] == usage


def test_agent_telemetry_parses_preverified_bytes_without_a_path() -> None:
    payload = (
        json.dumps(
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 7, "output_tokens": 3},
            }
        ).encode()
        + b"\n"
    )

    telemetry = parse_agent_transcript_bytes(payload)

    assert telemetry["usage"] == {"input_tokens": 7, "output_tokens": 3}


@pytest.mark.parametrize(
    "malformed", ([], ["ERROR"], {}, {"kind": "operation"}, 1, True)
)
@pytest.mark.parametrize("field", ("execution_status", "inspection_kind"))
def test_malformed_nested_telemetry_preserves_valid_followup(
    malformed: object, field: str
) -> None:
    operation_id = "integer.compute.gcd"
    call = {"operation_id": operation_id, "payload": {"left": "84", "right": "30"}}
    inspect = {"request": {"op": "inspect", "operation_id": operation_id}}
    output = {"operation_id": operation_id, "output": {"value": "6"}}
    if field == "execution_status":
        malformed_event = _tool_event(
            "math.run", call, {**output, "execution": {"status": malformed}}
        )
    else:
        malformed_event = _tool_event(
            "math.find",
            inspect,
            {"kind": malformed, "operation": {"operation_id": operation_id}},
        )
    events = (
        malformed_event,
        _tool_event(
            "math.find",
            inspect,
            {"kind": "operation", "operation": {"operation_id": operation_id}},
        ),
        _tool_event(
            "math.run",
            call,
            {"operation_id": operation_id, "execution": {"status": "TIMEOUT"}},
        ),
        _tool_event("math.run", call, {**output, "execution": {"status": "COMPLETED"}}),
    )
    telemetry = parse_agent_transcript_bytes(
        "\n".join(map(json.dumps, events)).encode()
    )

    assert telemetry["operation_describe_exact_calls"] == 1
    assert telemetry["tool_error_count"] == 1
    assert telemetry["failed_operation_attempt_count"] == 1
    assert telemetry["operation_invocations"] == [{**output, "input": call["payload"]}]


def test_agent_telemetry_preserves_discovery_to_invocation_dataflow(
    tmp_path: Path,
) -> None:
    events = [
        _tool_event(
            "math.find",
            {
                "request": {
                    "op": "match",
                    "need": "find a graph counterexample",
                    "namespace": "graph",
                },
            },
            {
                "kind": "matches",
                "matches": [
                    {"operation_id": "graph.search.atlas"},
                    {"operation_id": "graph.compute.properties"},
                ],
            },
        ),
        _tool_event(
            "math.find",
            {
                "request": {
                    "op": "inspect",
                    "operation_id": "graph.search.atlas",
                }
            },
            {
                "kind": "operation",
                "operation": {"operation_id": "graph.search.atlas"},
            },
        ),
        _tool_event(
            "math.run",
            {
                "operation_id": "graph.search.atlas",
                "payload": {"order": 7},
            },
            {
                "operation_id": "graph.search.atlas",
                "execution": {"status": "COMPLETED"},
                "output": {"status": "FOUND"},
                "artifact_uris": [],
                "verification_record_uri": None,
            },
        ),
    ]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["operation_descriptions"] == [
        {
            "kind": "matches",
            "need": "find a graph counterexample",
            "namespace": "graph",
            "operation_id": None,
            "match_ids": [
                "graph.search.atlas",
                "graph.compute.properties",
            ],
        },
        {
            "kind": "operation",
            "need": None,
            "namespace": None,
            "operation_id": "graph.search.atlas",
            "match_ids": [],
        },
    ]
    assert telemetry["operation_attempt_ids"] == ["graph.search.atlas"]
    assert telemetry["operation_attempts"] == [
        {
            "operation_id": "graph.search.atlas",
            "input": {"order": 7},
            "successful": True,
        }
    ]
    assert telemetry["operation_ids"] == ["graph.search.atlas"]


def test_agent_telemetry_does_not_count_unknown_exact_inspection(
    tmp_path: Path,
) -> None:
    events = [
        _tool_event(
            "math.find",
            {
                "request": {
                    "op": "inspect",
                    "operation_id": "missing.operation",
                }
            },
            {
                "kind": "error",
                "error": {"code": "UNKNOWN_OPERATION"},
            },
        )
    ]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(events[0]) + "\n", encoding="utf-8")

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["operation_describe_exact_calls"] == 0
    assert telemetry["operation_descriptions"] == []


def test_agent_telemetry_recognizes_flat_discovery_and_inspection(
    tmp_path: Path,
) -> None:
    events = [
        _tool_event(
            "math.find",
            {"query": "polynomial symbolic expand", "limit": 2},
            {
                "kind": "matches",
                "matches": [{"operation_id": "polynomial.expand.compute"}],
            },
        ),
        _tool_event(
            "math.find",
            {"operation_id": "polynomial.expand.compute"},
            {
                "kind": "operation",
                "operation": {"operation_id": "polynomial.expand.compute"},
            },
        ),
    ]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["operation_describe_index_calls"] == 1
    assert telemetry["operation_describe_exact_calls"] == 1
    assert telemetry["operation_descriptions"] == [
        {
            "kind": "matches",
            "need": "polynomial symbolic expand",
            "namespace": None,
            "operation_id": None,
            "match_ids": ["polynomial.expand.compute"],
        },
        {
            "kind": "operation",
            "need": None,
            "namespace": None,
            "operation_id": "polynomial.expand.compute",
            "match_ids": [],
        },
    ]


def test_agent_telemetry_records_current_inline_math_run_result(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps(
            _tool_event(
                "math.run",
                {
                    "operation_id": "matrix.determinant.compute",
                    "payload": {"matrix": {"entries": []}},
                },
                {
                    "operation_id": "matrix.determinant.compute",
                    "runtime_ms": 0,
                    "output": {"determinant": {"num": "-6", "den": "1"}},
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["operation_ids"] == ["matrix.determinant.compute"]
    assert telemetry["operation_invocations"] == [
        {
            "operation_id": "matrix.determinant.compute",
            "input": {"matrix": {"entries": []}},
            "output": {"determinant": {"num": "-6", "den": "1"}},
        }
    ]


@pytest.mark.parametrize(
    ("operation_id", "arguments", "result", "direct_operation_ids"),
    [
        (
            "matrix.determinant.compute",
            {
                "matrix": {
                    "entries": [
                        [
                            {"num": "0", "den": "1"},
                            {"num": "2", "den": "1"},
                        ],
                        [
                            {"num": "3", "den": "1"},
                            {"num": "4", "den": "1"},
                        ],
                    ]
                }
            },
            {"determinant": {"num": "-6", "den": "1"}},
            frozenset({"matrix.determinant.compute"}),
        ),
        (
            "integer.compute.extended_gcd",
            {"left": "84", "right": "30"},
            {"gcd": "6"},
            {"integer.compute.extended_gcd"},
        ),
    ],
)
def test_agent_telemetry_records_direct_catalog_operation_calls(
    tmp_path: Path,
    operation_id: str,
    arguments: dict[str, object],
    result: dict[str, object],
    direct_operation_ids: set[str] | frozenset[str],
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps(_tool_event(operation_id, arguments, result)) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(
        transcript,
        direct_operation_ids=direct_operation_ids,
    )

    assert telemetry["direct_operation_call_count"] == 1
    assert telemetry["operation_attempt_ids"] == [operation_id]
    assert telemetry["operation_ids"] == [operation_id]
    assert telemetry["operation_invocations"] == [
        {"operation_id": operation_id, "input": arguments, "output": result}
    ]


def test_agent_telemetry_retains_failed_math_run_attempts(tmp_path: Path) -> None:
    failed = {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": "math.run",
            "arguments": {"payload": {"malformed": True}},
            "status": "failed",
            "result": None,
            "error": "invalid request",
        },
    }
    succeeded = _tool_event(
        "math.run",
        {
            "operation_id": "smt.solve",
            "payload": {"logic": "QF_LIA", "smtlib": "(set-logic QF_LIA)\n(check-sat)"},
        },
        {
            "operation_id": "smt.solve",
            "execution": {"status": "COMPLETED"},
            "output": {"conclusion": "UNKNOWN"},
        },
    )
    domain_failure = _tool_event(
        "math.run",
        {
            "operation_id": "sat.solve",
            "payload": {"cnf": {"variables": 0, "clauses": []}},
        },
        {
            "operation_id": "sat.solve",
            "execution": {"status": "ERROR"},
            "output": {
                "error": {
                    "code": "INVALID_SAT_REQUEST",
                    "stage": "request_validation",
                    "message": "CNF must contain at least one clause",
                }
            },
            "diagnostics": [
                {
                    "code": "INVALID_SAT_REQUEST",
                    "stage": "request_validation",
                    "message": "CNF must contain at least one clause",
                }
            ],
        },
    )
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in (failed, domain_failure, succeeded))
        + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["direct_operation_call_count"] == 0
    assert telemetry["operation_attempts"] == [
        {
            "operation_id": None,
            "input": {"malformed": True},
            "successful": False,
            "terminal_status": "failed",
            "error_digest": "sha256:"
            + hashlib.sha256(
                canonicalize_json(
                    {
                        "item_error": "invalid request",
                        "response_error": None,
                        "output_error": None,
                        "diagnostics": None,
                    }
                )
            ).hexdigest(),
            "request_validation_failure": False,
        },
        {
            "operation_id": "sat.solve",
            "input": {"cnf": {"variables": 0, "clauses": []}},
            "successful": False,
            "terminal_status": "ERROR",
            "error_digest": "sha256:"
            + hashlib.sha256(
                canonicalize_json(
                    {
                        "item_error": None,
                        "response_error": None,
                        "output_error": {
                            "code": "INVALID_SAT_REQUEST",
                            "stage": "request_validation",
                            "message": "CNF must contain at least one clause",
                        },
                        "diagnostics": [
                            {
                                "code": "INVALID_SAT_REQUEST",
                                "stage": "request_validation",
                                "message": "CNF must contain at least one clause",
                            }
                        ],
                    }
                )
            ).hexdigest(),
            "request_validation_failure": True,
            "diagnostic_codes": ["INVALID_SAT_REQUEST"],
            "diagnostics": [
                {
                    "code": "INVALID_SAT_REQUEST",
                    "stage": "request_validation",
                }
            ],
        },
        {
            "operation_id": "smt.solve",
            "input": {"logic": "QF_LIA", "smtlib": "(set-logic QF_LIA)\n(check-sat)"},
            "successful": True,
        },
    ]
    assert telemetry["operation_attempt_ids"] == [
        "sat.solve",
        "smt.solve",
    ]
    assert telemetry["operation_ids"] == ["smt.solve"]


def test_agent_telemetry_records_empty_payload_and_exact_repeated_errors(
    tmp_path: Path,
) -> None:
    invalid = {
        "operation_id": "smt.solve",
        "execution": {"status": "ERROR"},
        "output": {
            "error": {
                "code": "INVALID_REQUEST",
                "stage": "request_validation",
                "path": "$",
            }
        },
    }
    events = [
        _tool_event("math.run", {"operation_id": "smt.solve", "payload": {}}, invalid),
        _tool_event("math.run", {"operation_id": "smt.solve", "payload": {}}, invalid),
        _tool_event(
            "math.run",
            {
                "operation_id": "sat.solve",
                "payload": {"cnf": {"variables": 0, "clauses": []}},
            },
            {
                "operation_id": "sat.solve",
                "execution": {"status": "ERROR"},
                "output": {
                    "error": {
                        "code": "INVALID_SAT_REQUEST",
                        "stage": "request_validation",
                    }
                },
            },
        ),
    ]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["empty_payload_probe_count"] == 2
    assert telemetry["failed_operation_attempt_count"] == 3
    assert telemetry["repeated_error_count"] == 1


def test_agent_telemetry_does_not_count_successful_empty_payload_as_probe(
    tmp_path: Path,
) -> None:
    event = _tool_event(
        "math.run",
        {"operation_id": "example.all_defaults", "payload": {}},
        {
            "operation_id": "example.all_defaults",
            "execution": {"status": "COMPLETED"},
            "output": {"value": 1},
        },
    )
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(event) + "\n", encoding="utf-8")

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["empty_payload_probe_count"] == 0


def test_agent_telemetry_distinguishes_terminal_failure_identity(
    tmp_path: Path,
) -> None:
    events = []
    for status, message in (
        ("TIMEOUT", "deadline exceeded"),
        ("CANCELLED", "request cancelled"),
        ("TIMEOUT", "deadline exceeded"),
    ):
        events.append(
            _tool_event(
                "math.run",
                {
                    "operation_id": "smt.solve",
                    "payload": {
                        "logic": "QF_LIA",
                        "smtlib": "(set-logic QF_LIA)\n(check-sat)",
                    },
                },
                {
                    "operation_id": "smt.solve",
                    "execution": {"status": status},
                    "output": {"error": {"code": status, "message": message}},
                },
            )
        )
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["failed_operation_attempt_count"] == 3
    assert telemetry["repeated_error_count"] == 1


def test_agent_telemetry_counts_response_bytes_and_repeated_calls(
    tmp_path: Path,
) -> None:
    events = [
        _tool_event(
            "math.find",
            {"request": {"op": "match", "need": "SAT materialization"}},
            {"matches": [{"operation_id": "sat.cnf.materialize"}]},
        ),
        _tool_event(
            "math.find",
            {"request": {"op": "match", "need": "SAT materialization"}},
            {"matches": [{"operation_id": "sat.cnf.materialize"}]},
        ),
        _tool_event(
            "math.find",
            {
                "request": {
                    "op": "inspect",
                    "operation_id": "sat.cnf.materialize",
                }
            },
            {"operation": {"operation_id": "sat.cnf.materialize"}},
        ),
    ]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["mcp_wire_bytes"] > 0
    assert (
        sum(telemetry["mcp_wire_bytes_by_tool"].values()) == telemetry["mcp_wire_bytes"]
    )
    assert telemetry["repeated_mcp_call_count"] == 1
    assert telemetry["repeated_mcp_calls"][0]["tool"] == "math.find"
    assert telemetry["repeated_mcp_calls"][0]["count"] == 2
    assert telemetry["operation_describe_index_calls"] == 2
    assert telemetry["operation_describe_exact_calls"] == 1
    assert telemetry["mcp_model_visible_bytes"] > 0
    assert telemetry["mcp_logical_payload_observed_calls"] == 3


def test_agent_telemetry_ignores_non_string_mcp_status(tmp_path: Path) -> None:
    uri = "operation://catalog"
    event = {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": "resources/read",
            "arguments": {"uri": uri},
            "status": [],
            "result": {},
        },
    }
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(event) + "\n", encoding="utf-8")

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["tool_error_count"] == 0
    assert telemetry["successful_tool_calls"] == ["resources/read"]
    assert telemetry["mcp_resource_read_attempts"] == 1
    assert telemetry["mcp_resource_read_successes"] == 1


def test_agent_telemetry_does_not_treat_operation_timeout_status_as_call_failure(
    tmp_path: Path,
) -> None:
    operation_id = "analysis.real_function.point_enclosure.compute"
    response = {
        "status": "TIMEOUT",
        "interval": {"lower": "0", "upper": "1"},
    }
    event = {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": operation_id,
            "arguments": {"function": "x", "point": "0"},
            "status": "completed",
            "result": {
                "isError": False,
                "structured_content": response,
                "content": [{"type": "text", "text": json.dumps(response)}],
            },
        },
    }
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(event) + "\n", encoding="utf-8")

    telemetry = parse_agent_transcript(
        transcript,
        direct_operation_ids={operation_id},
    )

    assert telemetry["tool_error_count"] == 0
    assert telemetry["successful_tool_calls"] == [operation_id]
    assert telemetry["operation_ids"] == [operation_id]


def test_agent_telemetry_ignores_non_string_mcp_tool(tmp_path: Path) -> None:
    event = {
        "type": "item.completed",
        "item": {
            "type": "not_resource_read",
            "tool": [],
            "arguments": {"uri": "operation://catalog"},
        },
    }
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(event) + "\n", encoding="utf-8")

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["mcp_calls"] == []
    assert telemetry["mcp_resource_read_attempts"] == 0


def test_agent_telemetry_separates_wire_model_and_logical_invocation_bytes(
    tmp_path: Path,
) -> None:
    canonical = {
        "operation_id": "graph.search.atlas",
        "execution": {"status": "COMPLETED"},
        "output": {"status": "FOUND", "graphs": [{"edges": [[0, 1]]}]},
    }
    event = {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": "math.run",
            "arguments": {
                "operation_id": "graph.search.atlas",
                "payload": {"order": 2},
            },
            "status": "completed",
            "result": {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(canonical)}],
                "structured_content": canonical,
            },
        },
    }
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(event) + "\n", encoding="utf-8")

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["mcp_logical_payload_bytes"] == len(
        json.dumps(
            canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )
    assert telemetry["mcp_logical_payload_observed_calls"] == 1
    assert telemetry["mcp_wire_bytes"] > telemetry["mcp_model_visible_bytes"]
    assert telemetry["operation_invocations"][0]["output"] == canonical["output"]


def test_agent_telemetry_tracks_resource_link_follow_through(
    tmp_path: Path,
) -> None:
    def read_event(name: str) -> tuple[str, _ToolEvent]:
        uri = f"operation://{name}"
        return uri, _tool_event(
            "resources/read",
            {"uri": uri},
            {"name": name},
        )

    uri, first_read = read_event("a")
    first_result = first_read["item"]["result"]
    first_result["contents"] = first_result["content"]
    del first_result["content"]
    unnecessary_uri, second_read = read_event("b")
    malformed_uri = "operation://missing"

    def link_event(link_uri: str) -> _ToolEvent:
        content: list[dict[str, object]] = [{"type": "resource_link", "uri": link_uri}]
        return {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "tool": "math.run",
                "arguments": {"operation_id": "graph.search.atlas"},
                "status": "completed",
                "result": {
                    "isError": False,
                    "content": content,
                },
            },
        }

    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                link_event(uri),
                link_event(unnecessary_uri),
                link_event(malformed_uri),
                first_read,
                second_read,
                _tool_event(
                    "resources/read",
                    {"uri": malformed_uri},
                    {"not_found": True},
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["mcp_resource_links_returned"] == 3
    assert telemetry["mcp_resource_link_uris"] == [uri, unnecessary_uri, malformed_uri]
    assert telemetry["mcp_resource_read_attempts"] == 3
    assert telemetry["mcp_resource_read_uris"] == [uri, unnecessary_uri, malformed_uri]
    assert telemetry["mcp_resource_read_successes"] == 3


def test_agent_telemetry_handles_non_hashable_resource_tool_field(
    tmp_path: Path,
) -> None:
    uri = "operation://catalog"
    malformed_tool_event = {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": ["resources", "read"],
            "status": "completed",
            "arguments": {"uri": uri},
            "result": {"isError": False, "content": []},
        },
    }
    valid_read = _tool_event(
        "resources/read",
        {"uri": uri},
        {"name": "catalog"},
    )
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(event) for event in (malformed_tool_event, valid_read))
        + "\n",
        encoding="utf-8",
    )

    telemetry = parse_agent_transcript(transcript)

    assert telemetry["mcp_resource_read_attempts"] == 1
    assert telemetry["mcp_resource_read_uris"] == [uri]
    assert telemetry["mcp_resource_read_successes"] == 1
