"""Fresh result-only workspaces for public reproductions."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

TASKS = Path(__file__).parents[2] / "datasets" / "public-reproductions-v1"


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
    task = TASKS / task_name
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
