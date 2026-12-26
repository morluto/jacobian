from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.tooling.codex_tool_context import analyze_trajectory, build_report
from benchmarks.tooling.errors import HarborSuiteError


def _write_trajectory(
    path: Path, *, source: str, content: object = None, prompt_tokens: int = 100
) -> None:
    call = {
        "tool_call_id": "call-1",
        "function_name": "exec",
        "arguments": {"input": source},
    }
    results: list[dict[str, object]] = [
        {"source_call_id": "other-call", "content": "ignored"}
    ]
    if content is not None:
        results.append({"source_call_id": "call-1", "content": content})
    step = {
        "source": "agent",
        "tool_calls": [call],
        "observation": {"results": results},
    }
    metrics = {
        "total_prompt_tokens": prompt_tokens,
        "total_cached_tokens": 60,
        "total_completion_tokens": 7,
        "total_cost_usd": 0.125,
    }
    path.write_text(
        json.dumps({"steps": [step], "final_metrics": metrics}), encoding="utf-8"
    )


def test_report_distinguishes_scan_find_execution_and_unused(tmp_path: Path) -> None:
    scan, find, run, unused = (
        tmp_path / f"{name}.json" for name in ("scan", "find", "run", "unused")
    )
    _write_trajectory(
        scan, source="text(ALL_TOOLS);", content="catalog output", prompt_tokens=80
    )
    _write_trajectory(
        find,
        source="await tools.mcp__jacobian__math_find({});",
        content="one",
        prompt_tokens=120,
    )
    _write_trajectory(
        run,
        source=(
            "const a = await tools.mcp__jacobian__math_find({query:'gcd'});"
            "const b = await tools.mcp__jacobian__math_run({operation_id:'x'});"
        ),
        content={"kind": "é"},
    )
    _write_trajectory(
        unused, source="text('bounded');", content="two", prompt_tokens=1000
    )

    report = build_report([scan, find, run, unused], label="paired-control")
    catalog, _, nested, _ = report["trials"]
    assert catalog["tool_model_visible_bytes"] == len(b"catalog output")
    assert catalog["direct_jacobian_find_run_model_visible_bytes"] == 0
    assert catalog["direct_jacobian_find_references"] == 0
    assert (
        nested["all_tools_scan_count"] == nested["all_tools_model_visible_bytes"] == 0
    )
    assert (
        nested["direct_jacobian_find_references"]
        == nested["direct_jacobian_run_references"]
        == 1
    )
    assert nested["uncached_prompt_tokens"] == 40
    assert nested["direct_jacobian_find_run_model_visible_bytes"] == len(
        '{"kind":"é"}'.encode()
    )

    assert report["label"] == "paired-control"
    assert report["trial_count"] == 4
    assert report["summary"] == {
        "jacobian_invocation_trials": 2,
        "jacobian_execution_trials": 1,
        "jacobian_unused_trials": 2,
        "direct_jacobian_find_references": 2,
        "direct_jacobian_run_references": 1,
        "direct_jacobian_find_run_model_visible_bytes": len('one{"kind":"é"}'.encode()),
        "all_tools_scan_trials": 1,
        "all_tools_scan_count": 1,
        "all_tools_model_visible_bytes": len(b"catalog output"),
        "all_tools_unbound_observation_count": 0,
        "median_prompt_tokens": 110,
        "median_cached_prompt_tokens": 60,
        "median_uncached_prompt_tokens": 50,
        "median_completion_tokens": 7,
        "median_cost_usd": 0.125,
    }


def test_build_report_rejects_empty_input() -> None:
    with pytest.raises(HarborSuiteError, match="at least one"):
        build_report([], label="empty")


def test_analyze_trajectory_reports_unbound_scan_observation(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.json"
    _write_trajectory(path, source="text(ALL_TOOLS);")

    result = analyze_trajectory(path)

    assert result["all_tools_scan_count"] == 1
    assert result["all_tools_model_visible_bytes"] == 0
    assert result["all_tools_unbound_observation_count"] == 1
