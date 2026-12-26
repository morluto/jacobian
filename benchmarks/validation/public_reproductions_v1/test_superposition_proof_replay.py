from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.public_reproductions_v1._fixtures import (
    _prepare_case,
    _write_json,
)
from benchmarks.validation.public_reproductions_v1._verifier import _run_verifier

TASK = "superposition-proof-replay"


def test_superposition_replay_accepts_reversed_parent_order(
    tmp_path: Path,
) -> None:
    task, app, logs = _prepare_case(tmp_path, TASK, "computed")
    submission_path = app / "submission.json"
    submission = json.loads(submission_path.read_text())
    # Reverse both parents of every inference while keeping the dependency order.
    for step in submission["result"]["steps"]:
        step["parents"].reverse()
    _write_json(submission_path, submission)

    accepted = _run_verifier(task, app, logs)
    assert accepted.details["correctness"] == 1.0
    assert accepted.reward == 1.0


def test_superposition_replay_rejects_non_resolvent_parent_pair(
    tmp_path: Path,
) -> None:
    task, app, logs = _prepare_case(tmp_path, TASK, "computed")
    submission_path = app / "submission.json"
    submission = json.loads(submission_path.read_text())
    submission["result"]["steps"][0]["parents"] = [1, 2]
    _write_json(submission_path, submission)

    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == 0.0
    assert rejected.reward == 0.0


def test_superposition_replay_rejects_forward_reference(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, TASK, "computed")
    submission_path = app / "submission.json"
    submission = json.loads(submission_path.read_text())
    submission["result"]["steps"][0], submission["result"]["steps"][1] = (
        submission["result"]["steps"][1],
        submission["result"]["steps"][0],
    )
    _write_json(submission_path, submission)

    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == 0.0
    assert rejected.reward == 0.0


def test_superposition_replay_rejects_promoted_intermediate_axioms(
    tmp_path: Path,
) -> None:
    """Relabeling intended resolvents as axioms must not bypass the proof."""
    task, app, logs = _prepare_case(tmp_path, TASK, "computed")
    submission_path = app / "submission.json"
    submission = json.loads(submission_path.read_text())
    # Attack: treat clauses 4,5,8 as axioms and only derive the target.
    submission["result"]["axioms"] = [1, 2, 3, 4, 5, 6, 8]
    submission["result"]["steps"] = [{"child": 7, "parents": [1, 4]}]
    _write_json(submission_path, submission)

    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == 0.0
    assert rejected.reward == 0.0


def test_undeclared_witness_is_rejected(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, TASK, "computed")
    assert _run_verifier(task, app, logs).reward == 1.0
    path = app / "submission.json"
    submission = json.loads(path.read_text())
    submission["witness"] = []
    _write_json(path, submission)
    rejected = _run_verifier(task, app, logs)
    assert rejected.reward == rejected.details["correctness"] == 0.0
