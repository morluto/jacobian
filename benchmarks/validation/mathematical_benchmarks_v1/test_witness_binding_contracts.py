"""Result-only fixture and isolated task integrity."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from benchmarks.validation.mathematical_benchmarks_v1 import _fixtures, _verifier


def test_verifier_execution_does_not_mutate_task_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Other host workers may import unrelated verifiers concurrently. Observe
    # the exact task under test in its own tree, including any new bytecode.
    isolated_tasks = tmp_path / "task-bundles"
    shutil.copytree(
        _fixtures._task(_fixtures.RATIONAL_TASK),
        isolated_tasks / _fixtures.RATIONAL_TASK,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    monkeypatch.setattr(_fixtures, "TASKS", isolated_tasks)
    before = _fixtures._task_tree_snapshot()

    task, app, logs = _fixtures._prepare_case(
        tmp_path, _fixtures.RATIONAL_TASK, "computed"
    )
    result = _verifier._run_verifier(task, app, logs)

    assert result.details["correctness"] == 1.0
    assert result.reward == 1.0
    assert _fixtures._task_tree_snapshot() == before
