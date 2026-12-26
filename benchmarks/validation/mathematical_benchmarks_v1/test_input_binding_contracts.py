"""Generic input-binding contract tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.validation.mathematical_benchmarks_v1 import (
    _fixtures,
    _verifier,
)


@pytest.mark.parametrize("task_name", _fixtures.VERIFIER_TASKS)
def test_verifiers_reject_replaced_workspace_inputs(
    tmp_path: Path,
    task_name: str,
) -> None:
    task, app, logs = _fixtures._prepare_case(tmp_path, task_name, "computed")
    input_path = app / "input.json"
    input_data = json.loads(input_path.read_text())
    input_data["task_id"] = "tampered"
    _fixtures._write_json(input_path, input_data)

    assert _verifier._run_verifier(task, app, logs).reward == 0.0


@pytest.mark.parametrize("task_name", _fixtures.VERIFIER_TASKS)
@pytest.mark.parametrize(
    "replacement", ("{", "[]"), ids=("invalid-json", "wrong-shape")
)
def test_verifiers_fail_closed_on_malformed_workspace_inputs(
    tmp_path: Path,
    task_name: str,
    replacement: str,
) -> None:
    task, app, logs = _fixtures._prepare_case(tmp_path, task_name, "computed")
    (app / "input.json").write_text(replacement)

    assert _verifier._run_verifier(task, app, logs).reward == 0.0
