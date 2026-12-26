"""Strict field diagnostics and loader integration for Harbor configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import tomli_w
from benchmarks.tooling.benchmark_job_models import (
    HarborJobDatasetEntry,
    HarborJobSelection,
)
from benchmarks.tooling.harbor_suite import (
    HarborSuiteError,
    load_environment_profiles,
    validate_task_topology,
)
from benchmarks.tooling.harbor_task_contract import (
    TaskEnvironmentSection,
    TaskManifestSections,
)
from benchmarks.tooling.heldout_plan_models import HeldoutRunPlan
from benchmarks.tooling.heldout_runner import _validated_plan
from benchmarks.tooling.strict_boundaries import (
    raise_strict_model,
    strict_model_failures,
)
from pydantic import BaseModel

from tests.tooling.harbor_suite_support import (
    _make_suite_with_task,
)

# ---------------------------------------------------------------------------
# Strict boundary models
# ---------------------------------------------------------------------------


def _json_digest(value: object) -> str:
    """Compute the canonical plan digest used by the held-out run plan loader."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize(
    "model,payload,field,code",
    [
        (
            TaskEnvironmentSection,
            {"network_mode": "no-network", "gpu": True},
            "gpu",
            "extra_forbidden",
        ),
        (TaskEnvironmentSection, {"network_mode": 1}, "network_mode", "string_type"),
        (TaskManifestSections, {"schema_version": "1.4"}, "task", "missing"),
        (
            TaskManifestSections,
            {
                "schema_version": "1.4",
                "task": {"name": "x", "version": "1.0.0"},
                "agent": {"timeout_sec": "60"},
            },
            "agent.timeout_sec",
            "float_type",
        ),
        (
            HarborJobSelection,
            {"datasets": [{"path": "p", "evil": True}]},
            "datasets.0.evil",
            "extra_forbidden",
        ),
        (HarborJobSelection, {"tasks": [{"path": 1}]}, "tasks.0.path", "string_type"),
    ],
)
def test_strict_failure_names_the_invalid_field(
    model: type[BaseModel], payload: object, field: str, code: str
) -> None:
    [failure] = strict_model_failures(model, payload, label="input")
    assert failure.startswith(f"input.{field}:")
    assert failure.endswith(f"({code})")


def test_harbor_job_dataset_entry_accepts_valid_selection() -> None:
    entry = HarborJobDatasetEntry.model_validate(
        {"path": "p", "task_names": ["a", "b"]}
    )
    assert entry.path == "p"
    assert entry.task_names == ["a", "b"]


def test_raise_strict_model_raises_harbor_suite_error() -> None:
    with pytest.raises(
        HarborSuiteError, match="strict configuration validation failed"
    ):
        raise_strict_model(
            TaskEnvironmentSection,
            {"network_mode": 1},
            label="lbl",
        )


# ---------------------------------------------------------------------------
# harbor_suite integration: strict task/environment sections
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("synthetic_harbor_root")
def test_topology_reports_all_strict_section_errors(tmp_path: Path) -> None:
    suite, task = _make_suite_with_task(tmp_path)
    path = task / "task.toml"
    text = path.read_text().replace(
        "[environment]\n", "[environment]\nrogue_field = true\n"
    )
    path.write_text(text.replace("timeout_sec = 60.0", 'timeout_sec = "slow"', 1))
    failures = validate_task_topology(suite, task)
    assert any("task.toml.environment.rogue_field" in f for f in failures)
    assert any("task.toml.agent.timeout_sec" in f for f in failures)


def _write_profiles(tmp_path: Path, **options: object) -> Path:
    path = tmp_path / "environment-profiles.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "schema_version": "1",
                "profiles": {
                    "p": {
                        "agent_image": "python:3.12-slim@sha256:" + "0" * 64,
                        "verifier_image": "python:3.12-slim@sha256:" + "0" * 64,
                        **options,
                    }
                },
            }
        )
    )
    return path


def test_load_environment_profiles_accepts_real_bool(tmp_path: Path) -> None:
    path = _write_profiles(tmp_path, allow_apt=True)
    profiles = load_environment_profiles(path)
    assert profiles["p"].allow_apt is True


@pytest.mark.parametrize("options", [{}, {"allow_apt": "true"}])
def test_profile_requires_explicit_boolean(
    tmp_path: Path, options: dict[str, object]
) -> None:
    path = _write_profiles(tmp_path, **options)
    with pytest.raises(HarborSuiteError, match="allow_apt must be a bool"):
        load_environment_profiles(path)


def _plan(runs: list[dict[str, object]]) -> dict[str, object]:
    plan: dict[str, object] = {
        "schema_version": "3",
        "manifest_digest": "sha256:" + "a" * 64,
        "pair_count": 1,
        "budget": {
            "max_tokens": 100,
            "max_cost_usd": 2,
            "enforcement": "PAIR_BOUNDARY_POST_RUN",
            "missing_accounting": "INCOMPLETE",
            "overage": "INCOMPLETE",
        },
        "runs": runs,
    }
    plan["plan_digest"] = _json_digest(plan)
    return plan


def _write_plan(tmp_path: Path, runs: list[dict[str, object]]) -> Path:
    plan = _plan(runs)
    path = tmp_path / "run-plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def test_plan_accepts_integer_budget_and_reports_only_invalid_fields() -> None:
    first: dict[str, object] = {
        "pair_id": "p",
        "condition": "C1",
        "job": "j",
        "jobs_dir": "d",
    }
    plan = _plan([first, {**first, "condition": "C2"}])
    assert HeldoutRunPlan.model_validate(plan).budget.max_cost_usd == 2.0
    first["condition"] = "C3"
    plan["rogue"] = True
    failures = strict_model_failures(HeldoutRunPlan, plan, label="plan")
    assert {(f.split(":", 1)[0], f.split()[-1]) for f in failures} == {
        ("plan.runs.0.condition", "(literal_error)"),
        ("plan.rogue", "(extra_forbidden)"),
    }


def test_validated_plan_rejects_run_missing_pair_id(tmp_path: Path) -> None:
    path = _write_plan(
        tmp_path,
        [{"condition": "C1", "job": "j", "jobs_dir": "d"}],
    )
    with pytest.raises(HarborSuiteError, match=r"runs\.0\.pair_id:.*missing"):
        _validated_plan(path)


def test_validated_plan_rejects_extra_run_field(tmp_path: Path) -> None:
    path = _write_plan(
        tmp_path,
        [
            {
                "pair_id": "p",
                "condition": "C1",
                "job": "j",
                "jobs_dir": "d",
                "rogue": True,
            }
        ],
    )
    with pytest.raises(HarborSuiteError, match="rogue"):
        _validated_plan(path)


def test_validated_plan_accepts_full_rendered_entry(tmp_path: Path) -> None:
    common = {
        "pair_id": "p",
        "pair_index": 0,
        "task": "t",
        "repetition": 1,
        "job": "j",
        "runtime_snapshot": "s",
    }
    path = _write_plan(
        tmp_path,
        [
            {
                **common,
                "condition": "C1",
                "jacobian_enabled": False,
                "jobs_dir": "d-c1",
            },
            {
                **common,
                "condition": "C2",
                "jacobian_enabled": True,
                "jobs_dir": "d-c2",
            },
        ],
    )
    plan, _digest, pair_ids = _validated_plan(path)
    assert pair_ids == ["p"]
    assert plan["runs"][0]["condition"] == "C1"
