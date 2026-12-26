from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/perfect-cuboid-scope-audit"


def test_oracle_and_reordered_cases_receive_full_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["cases"].reverse()
    write_submission(app, submission)
    reward = verify(TASK, app, logs)
    assert reward.details["aggregate_reward"] == 1.0
    assert reward.details["mathematics"] == 1.0


def test_reordered_aligned_face_pairs_receive_full_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    row = submission["result"]["cases"][0]
    order = (2, 0, 1)
    row["face_radicands"] = [row["face_radicands"][index] for index in order]
    row["face_roots"] = [row["face_roots"][index] for index in order]
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_euler_brick_cannot_be_promoted_to_perfect_cuboid(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["cases"][0]["class"] = "PERFECT_CUBOID"
    submission["result"]["contains_perfect_cuboid"] = True
    write_submission(app, submission)
    reward = verify(TASK, app, logs)
    assert reward.details["mathematics"] == 0.0
    assert reward.details["aggregate_reward"] == 0.0


def test_wrong_root_omission_and_duplicate_fail_closed(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["cases"][0]["space_root"] = 271
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["mathematics"] == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "missing")
    submission["result"]["cases"].pop()
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "duplicate")
    submission["result"]["cases"][-1] = submission["result"]["cases"][0]
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_tampered_input_is_rejected(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    frozen = json.loads((app / "input.json").read_text())
    frozen["cases"][0]["edges"][0] += 1
    (app / "input.json").write_text(json.dumps(frozen))
    write_submission(app, submission)
    reward = verify(TASK, app, logs)
    assert reward.details["input_binding"] == 0.0
    assert reward.details["mathematics"] == 1.0
    assert reward.details["aggregate_reward"] == 0.0


def test_unused_evidence_file_does_not_affect_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    write_submission(app, submission)
    (app / "evidence").mkdir(exist_ok=True)
    (app / "evidence/answer.txt").write_text("{}\n")
    reward = verify(TASK, app, logs)
    assert reward.details["aggregate_reward"] == 1.0
