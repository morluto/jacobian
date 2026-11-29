"""Behavioral coverage for the deployment smoke helper.

The smoke helper lives in ``deploy.smoke`` and is shared by the
read-only ``deploy/smoke_remote.py`` probe. These tests cover its
transient-failure classification, HTTP status surfacing, and stable exit codes;
they do not exercise installation, state migration, or rollout machinery.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from types import SimpleNamespace

import httpx2
import pytest
from deploy.smoke import (
    TRANSIENT_SMOKE_EXIT,
    TransientSmokeError,
    exit_for_smoke_failure,
    is_transient_transport_failure,
    raise_for_http_error,
)
from deploy.smoke_remote import _validate_discovery_response, _validate_tool_surface


def _current_discovery_payload() -> dict[str, object]:
    return {
        "kind": "matches",
        "need": "exact determinant",
        "namespace": None,
        "matches": [
            {
                "operation_id": "matrix.determinant.compute",
                "title": "Exact determinant",
                "description": "Compute one exact determinant.",
                "tags": ["matrix", "determinant"],
            }
        ],
        "total_matches": 1,
        "next_cursor": None,
        "catalog_resource": "operation://catalog",
    }


def test_remote_smoke_accepts_the_current_typed_discovery_response() -> None:
    discovery = _current_discovery_payload()
    failures: list[str] = []

    matches = _validate_discovery_response(
        discovery,
        json.dumps(discovery),
        failures,
    )

    assert matches == ("matrix.determinant.compute",)
    assert failures == []


def test_remote_smoke_rejects_eager_catalog_tool_exposure() -> None:
    listed = SimpleNamespace(
        tools=[
            SimpleNamespace(name="math.find"),
            SimpleNamespace(name="math.run"),
            SimpleNamespace(name="matrix.determinant.compute"),
        ]
    )
    failures: list[str] = []

    tool_names = _validate_tool_surface(listed, failures)

    assert tool_names == {
        "math.find",
        "math.run",
        "matrix.determinant.compute",
    }
    assert failures == [
        "deployed MCP tool surface has unexpected tools: ['matrix.determinant.compute']"
    ]


def test_remote_smoke_rejects_divergent_model_visible_discovery() -> None:
    discovery = _current_discovery_payload()
    failures: list[str] = []

    _validate_discovery_response(
        discovery,
        json.dumps({**discovery, "matches": []}),
        failures,
    )

    assert failures == [
        "deployed operation discovery text and structured content disagree"
    ]


def test_remote_smoke_reports_unknown_discovery_fields_as_schema_drift() -> None:
    discovery = {
        **_current_discovery_payload(),
        "unexpected_field": True,
    }
    failures: list[str] = []

    matches = _validate_discovery_response(
        discovery,
        json.dumps(discovery),
        failures,
    )

    assert matches == ()
    assert len(failures) == 1
    assert failures[0].startswith("deployed operation discovery violates its schema:")


@pytest.mark.parametrize(
    ("status_code", "expected"),
    ((401, False), (403, False), (500, False), (502, True), (503, True), (504, True)),
)
def test_smoke_retry_classification_preserves_http_status(
    status_code: int, expected: bool
) -> None:
    request = httpx2.Request("POST", "https://math.example.org/mcp")
    response = httpx2.Response(status_code, request=request)
    with pytest.raises(httpx2.HTTPStatusError) as exc_info:
        response.raise_for_status()

    assert is_transient_transport_failure(exc_info.value) is expected


@pytest.mark.anyio
async def test_smoke_response_hook_surfaces_http_status() -> None:
    request = httpx2.Request("POST", "https://math.example.org/mcp")
    response = httpx2.Response(503, request=request)

    with pytest.raises(httpx2.HTTPStatusError):
        await raise_for_http_error(response)


def test_smoke_exit_preserves_leaf_order_and_retryability_under_grouping(
    capsys: pytest.CaptureFixture[str],
) -> None:
    failures = (
        (httpx2.ConnectError("refused"), True),
        (httpx2.ReadTimeout("cold start"), True),
        (TransientSmokeError("cold worker"), True),
        (RuntimeError("revision mismatch"), False),
    )
    for size in (1, 2, 3):
        for inputs in product(failures, repeat=size):
            leaves = [failure for failure, _ in inputs]
            retryable = all(expected for _, expected in inputs)
            diagnostics = "; ".join(dict.fromkeys(map(str, leaves)))
            flat = ExceptionGroup("transport", leaves)
            nested: Exception = leaves[-1]
            for leaf in reversed(leaves[:-1]):
                nested = ExceptionGroup("adapter", [leaf, nested])
            for error in (flat, nested):
                assert is_transient_transport_failure(error) is retryable
                with pytest.raises(SystemExit) as caught:
                    exit_for_smoke_failure("smoke", error)
                assert caught.value.code == (TRANSIENT_SMOKE_EXIT if retryable else 1)
                assert capsys.readouterr().err == f"smoke failed: {diagnostics}\n"


def test_smoke_preserves_retry_exit_across_deeply_nested_groups(
    capsys: pytest.CaptureFixture[str],
) -> None:
    error: Exception = TimeoutError("cold start")
    for _ in range(sys.getrecursionlimit() + 1):
        error = ExceptionGroup("adapter", [error])
    with pytest.raises(SystemExit) as caught:
        exit_for_smoke_failure("smoke", error)
    assert caught.value.code == TRANSIENT_SMOKE_EXIT
    assert capsys.readouterr().err == "smoke failed: cold start\n"
