"""Fixture preparation and task catalog constants.

Owns the task catalog and canonical result-only fixture builder used by
validation tests.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from benchmarks.validation.mathematical_benchmarks_v1._paths import AGENT_TASKS, TASKS

RATIONAL_TASK = "rational-linear-solution"
VERIFIER_TASKS = tuple(
    sorted(
        ref.path.name
        for ref in AGENT_TASKS
        if (ref.path / "tests" / "verifier.py").is_file()
    )
)


def _task_tree_snapshot() -> dict[str, str]:
    return {
        path.relative_to(TASKS).as_posix(): _digest(path)
        for path in sorted(TASKS.rglob("*"))
        if path.is_file()
    }


def _task(task_name: str) -> Path:
    task = TASKS / task_name
    assert task.is_dir()
    return task


def _digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _prepare_case(
    tmp_path: Path,
    task_name: str,
    scenario: str,
) -> tuple[Path, Path, Path]:
    task = _task(task_name)
    root = tmp_path / task_name / scenario
    app = root / "app"
    logs = root / "logs"
    app.mkdir(parents=True)
    logs.mkdir(parents=True)
    shutil.copy2(task / "environment" / "input.json", app / "input.json")
    submission = json.loads((task / "solution" / "submission.json").read_text())
    assert set(submission) == {"result"}, task_name
    _write_json(app / "submission.json", submission)
    return task, app, logs


def assert_result_witness_protocol(tmp_path: Path, task_name: str) -> None:
    """Exercise a task's public result-only boundary."""

    from benchmarks.validation.mathematical_benchmarks_v1 import _verifier

    task, app, logs = _prepare_case(tmp_path, task_name, "computed")
    assert _verifier._run_verifier(task, app, logs).reward == 1.0

    canonical = json.loads((app / "submission.json").read_text())
    malformed_result = dict(canonical)
    malformed_result["result"] = True
    _write_json(app / "submission.json", malformed_result)
    assert _verifier._run_verifier(task, app, logs).reward == 0.0

    malformed_submission = dict(canonical)
    malformed_submission["legacy_metadata"] = "rejected"
    _write_json(app / "submission.json", malformed_submission)
    assert _verifier._run_verifier(task, app, logs).reward == 0.0

    task, app, logs = _prepare_case(tmp_path, task_name, "input-tamper")
    _write_json(app / "input.json", {})
    assert _verifier._run_verifier(task, app, logs).reward == 0.0
