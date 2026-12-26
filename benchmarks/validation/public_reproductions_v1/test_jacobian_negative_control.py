"""Regression coverage for the Jacobian collision witness."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from benchmarks.validation.public_reproductions_v1._fixtures import (
    _prepare_case,
    _write_json,
)
from benchmarks.validation.public_reproductions_v1._verifier import _run_verifier


def test_collision_witness_is_accepted(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, "jacobian-negative-control", "claimed")
    accepted = _run_verifier(task, app, logs)
    assert accepted.reward == 1.0


def test_wrong_image_is_rejected(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, "jacobian-negative-control", "claimed")
    submission = json.loads((app / "submission.json").read_text())
    # Corrupt the first image so it no longer matches the computed map
    submission["result"]["collision"]["first_image"][0]["num"] = 999
    _write_json(app / "submission.json", submission)
    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == 0.0
    assert rejected.reward == 0.0


@pytest.mark.parametrize(
    "identical", [True, False], ids=["same-point", "different-images"]
)
def test_noncollisions_are_rejected(tmp_path: Path, identical: bool) -> None:
    task, app, logs = _prepare_case(
        tmp_path, "jacobian-negative-control", "no-collision"
    )
    copied_task = tmp_path / "task"
    shutil.copytree(task, copied_task)
    frozen_path = copied_task / "tests" / "input.json"
    frozen = json.loads(frozen_path.read_text())
    path = app / "submission.json"
    submission = json.loads(path.read_text())
    collision = submission["result"]["collision"]
    if identical:
        frozen["second_point"] = frozen["first_point"]
        collision["second_point"] = collision["first_point"]
        collision["second_image"] = collision["first_image"]
    else:
        # The origin maps to itself, unlike the frozen first point.
        frozen["second_point"] = [{"num": "0", "den": "1"}] * 3
        collision["second_point"] = collision["second_image"] = [
            {"num": 0, "den": 1}
        ] * 3
    _write_json(frozen_path, frozen)
    _write_json(app / "input.json", frozen)
    _write_json(path, submission)
    rejected = _run_verifier(copied_task, app, logs)
    assert rejected.details["correctness"] == 0.0
    assert rejected.reward == 0.0


def test_expected_fixture_does_not_rewrite_the_collision(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(
        tmp_path, "jacobian-negative-control", "expected-mutation"
    )
    copied_task = tmp_path / "jacobian-negative-control-expected"
    shutil.copytree(task, copied_task)
    expected_path = copied_task / "tests" / "expected.json"
    expected = json.loads(expected_path.read_text())
    expected["expected_noninvertibility_verified"] = False
    _write_json(expected_path, expected)
    assert _run_verifier(copied_task, app, logs).reward == 1.0


def test_unrelated_collision_is_rejected(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, "jacobian-negative-control", "claimed")
    submission = json.loads((app / "submission.json").read_text())
    submission["result"]["collision"]["first_point"] = [
        {"num": -2, "den": 1},
        {"num": 1, "den": 1},
        {"num": 2, "den": 1},
    ]
    submission["result"]["collision"]["second_point"] = [
        {"num": 0, "den": 1},
        {"num": 1, "den": 1},
        {"num": -4, "den": 1},
    ]
    # Both points map to (0, 1, 0). Only the frozen pair is admissible.
    image = [{"num": n, "den": 1} for n in (0, 1, 0)]
    submission["result"]["collision"].update(first_image=image, second_image=image)
    _write_json(app / "submission.json", submission)
    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == 0.0
    assert rejected.reward == 0.0


def test_short_collision_vector_is_rejected(tmp_path: Path) -> None:
    task, app, logs = _prepare_case(tmp_path, "jacobian-negative-control", "claimed")
    submission = json.loads((app / "submission.json").read_text())
    submission["result"]["collision"]["first_point"] = [
        {"num": -1, "den": 4},
        {"num": 0, "den": 1},
    ]
    _write_json(app / "submission.json", submission)
    rejected = _run_verifier(task, app, logs)
    assert rejected.reward == 0.0
