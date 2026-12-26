from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.public_reproductions_v1._fixtures import (
    _prepare_case,
    _write_json,
)
from benchmarks.validation.public_reproductions_v1._verifier import _run_verifier

TASK = "sat-erdos-schur-f4"


def test_rejects_prose_in_place_of_schur_certificates(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, TASK, "prose")
    _write_json(
        app / "submission.json",
        {
            "result": {
                "f_value": 45,
                "lower_bound_evidence": "A 4-coloring of 1 through 44 exists.",
                "upper_bound_evidence": "An exhaustive proof for 45 exists.",
            }
        },
    )
    result = _run_verifier(task, app, logs)
    assert result.details["correctness"] == result.reward == 0.0


def test_accepts_explicit_sum_free_partition_and_independent_upper_check(
    tmp_path: Path,
) -> None:
    accepted = _run_verifier(*_prepare_case(tmp_path, TASK, "partition"))
    assert accepted.details["correctness"] == accepted.reward == 1.0


def test_partition_must_exclude_equal_addends(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, TASK, "doubles")
    path = app / "submission.json"
    submission = json.loads(path.read_text())
    first, _, third, _ = submission["result"]["lower_bound_partition"]
    # Preserve coverage and order. Only 15 + 15 = 30 and 1 + 1 = 2 break sum-freeness.
    first.remove(1)
    third.remove(30)
    first.append(30)
    first.sort()
    third.insert(0, 1)
    _write_json(path, submission)
    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == rejected.reward == 0.0
