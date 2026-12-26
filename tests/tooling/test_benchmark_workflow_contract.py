"""Owner-local CI policy tests split from test_ci_execution_policy.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def workflow() -> str:
    return (ROOT / ".github/workflows/benchmarks.yml").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def spec(workflow: str) -> dict[str, Any]:
    # Preserve the "on" key as a string.
    parsed = yaml.load(workflow, Loader=yaml.BaseLoader)
    assert isinstance(parsed, dict)
    return parsed


def test_benchmark_labels_replan_without_generic_pr_edit_restarts(
    spec: dict[str, Any],
) -> None:
    triggers = spec["on"]
    assert {"schedule", "workflow_dispatch", "merge_group"} <= triggers.keys()
    actions = triggers["pull_request"]["types"]
    assert "edited" not in actions
    assert {"labeled", "unlabeled"} <= set(actions)


def test_benchmark_workflow_has_distinct_pr_merge_and_full_portfolio_tiers(
    workflow: str,
) -> None:

    assert "EVENT_NAME: ${{ github.event_name }}" in workflow
    assert '--event "$EVENT_NAME"' in workflow
    assert '--output "$plan_dir/plan.json"' in workflow
    assert '--github-output "$GITHUB_OUTPUT"' in workflow
    assert "validate-benchmark-plan" not in workflow
    assert "ci:benchmark-full" in workflow


def test_oracle_task_and_digest_artifact(spec: dict[str, Any]) -> None:
    steps = spec["jobs"]["oracle"]["steps"]
    commands = [step.get("run", "") for step in steps]
    assert any("make harbor-oracle-task" in run for run in commands)
    assert all("make harbor-oracle DATASET" not in run for run in commands)
    paths = [
        step["with"]["path"]
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert any("jacobian-augmented-task-digests.*.json" in path for path in paths)
    assert all(".jacobian-augmented-task-digests.*.json" not in path for path in paths)


def test_benchmark_contracts_run_once_for_record_and_digest_evidence(
    workflow: str,
) -> None:

    assert "run: make harbor-validate" not in workflow
    assert workflow.count("run: make harbor-contracts harbor-adapter-checks") == 1
    assert "  contracts:" in workflow
    assert "  host_validation:" in workflow
    assert "benchmarks.tooling.host_validation run-entry" in workflow
    assert '--entry-json "$HOST_ENTRY"' in workflow
    assert "--total-workers 8 --max-parallel 4" in workflow
    assert '--execution-sha "${{ github.sha }}"' in workflow
    assert "  prospective-digest:" not in workflow
    assert "python .github/scripts/emit-plan-receipt" not in workflow
    assert "benchmark-plan-receipt" not in workflow
    assert "name: benchmark-plan" in workflow


def test_benchmark_stable_gate_validates_provenance_receipts_in_python(
    workflow: str,
) -> None:
    validation = workflow.split("  validation:", 1)[1].split("  timings:", 1)[0]

    assert "benchmarks.tooling.benchmark_validation" in validation
    assert "--plan" in validation
    assert "plan.json" in validation
    assert "benchmark-plan-receipt" not in validation
    assert "benchmark-host-timing-*" in validation
    assert "benchmark-test-durations-input" in validation
    assert '--execution-sha "${{ github.sha }}"' in validation
    assert "check_lane()" not in validation


def test_benchmark_plan_is_shown_as_json_in_the_job_summary(workflow: str) -> None:

    assert "echo '```json'" in workflow
    assert 'cat "$plan_dir/plan.json"' in workflow
    assert "Plan receipt:" not in workflow


def test_benchmark_job_outputs_are_only_if_projections(
    workflow: str, spec: dict[str, Any]
) -> None:
    names = {
        "run-benchmark-check",
        "run-benchmark-record-schema",
        "run-benchmark-inventory",
        "run-benchmark-host-validation",
        "benchmark-host-validation-matrix",
        "run-benchmark-oracle",
        "benchmark-oracle-matrix",
    }
    assert spec["jobs"]["plan"]["outputs"] == {
        name: "${{ steps.plan.outputs." + name + " }}" for name in names
    }
    assert "PROSPECTIVE_DIGEST_FLAG" not in workflow


def test_local_oracle_targets_require_explicit_scope() -> None:
    harbor = (ROOT / "make" / "harbor.mk").read_text(encoding="utf-8")
    oracle = harbor.split("harbor-oracle:", 1)[1].split("harbor-oracle-task:", 1)[0]
    runner = harbor.split("harbor-oracle-run:", 1)[1].split("harbor-oracle-all:", 1)[0]

    assert '"$(TASKS)" -o "$(FULL)" = "1"' in oracle
    assert '"$(TASKS)" -o "$(FULL)" = "1"' in runner
    assert "DATASET=$$dataset FULL=1" in harbor
    assert "$(MAKE) harbor-check\n" in oracle
    assert "harbor-check-all" not in oracle


def test_local_oracle_attempts_are_serialized_on_a_shared_docker_host() -> None:
    harbor = (ROOT / "make" / "harbor.mk").read_text(encoding="utf-8")

    assert "HARBOR_ORACLE_LOCK ?= benchmarks/results/.harbor-oracle.lock" in harbor
    assert harbor.count('exec 9>"$(HARBOR_ORACLE_LOCK)"; flock 9;') == 2
    assert "HARBOR_ORACLE_DOCKER_BUILD_MODE ?= auto" in harbor
    assert "export DOCKER_BUILDKIT=0 COMPOSE_BAKE=false" in harbor


def test_oracle_guard_is_cancellable_without_weakening_required_validation(
    spec: dict[str, Any],
) -> None:
    oracle = spec["jobs"]["oracle"]
    assert set(oracle["needs"]) == {"plan", "static", "contracts"}
    # Inspect the actual declarative guard, not a local scheduler simulation.
    terms = {
        term.strip()
        for term in oracle["if"]
        .strip()
        .removeprefix("${{")
        .removesuffix("}}")
        .split("&&")
    }
    assert terms == {
        "!cancelled()",
        "needs.plan.result == 'success'",
        "needs.static.result == 'success'",
        "needs.contracts.result == 'success'",
        "needs.plan.outputs.run-benchmark-oracle == 'true'",
    }
    validation = spec["jobs"]["validation"]
    assert validation["if"].strip() == "${{ always() }}"
    assert "oracle" in validation["needs"]
