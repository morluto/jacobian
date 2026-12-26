"""Fresh conjecture-probe workspaces and child verifier results."""

import json
import shutil
from pathlib import Path
from typing import Any

from benchmarks.validation._solution import run_solution
from benchmarks.validation._verifier_child import VerifierOutput, run_verifier_in_child


def prepare_case(task: Path, root: Path) -> tuple[Path, Path, dict[str, Any]]:
    app, logs = root / "app", root / "logs"
    app.mkdir(parents=True)
    logs.mkdir(parents=True)
    shutil.copy2(task / "environment/input.json", app / "input.json")
    run_solution(task, app)
    submission = json.loads((app / "submission.json").read_text())
    assert isinstance(submission, dict) and set(submission) == {"result"}, task.name
    return app, logs, submission


def write_submission(app: Path, submission: object) -> None:
    (app / "submission.json").write_text(json.dumps(submission) + "\n")


def verify(task: Path, app: Path, logs: Path) -> VerifierOutput:
    output = run_verifier_in_child(task=task, app=app, logs=logs)
    if "aggregate_reward" in output.details:
        assert output.reward == output.details["aggregate_reward"], task.name
    return output
