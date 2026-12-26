from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/hadamard-order12-construction"


def test_oracle_certificate_gets_full_reward(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0


def test_equivalent_normalized_row_column_permutation_passes(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    matrix = submission["result"]["matrix"]
    matrix[1], matrix[2] = matrix[2], matrix[1]
    for row in matrix:
        row[1], row[2] = row[2], row[1]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_nonorthogonal_entry_and_wrong_determinant_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["matrix"][4][7] *= -1
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["correctness"] == 0.0

    app, logs, submission = prepare_case(TASK, tmp_path / "det")
    submission["result"]["determinant"] += 1
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0


def test_unnormalized_first_row_fails(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["matrix"][0] = [
        -value for value in submission["result"]["matrix"][0]
    ]
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["correctness"] == 0.0


def test_tampered_input_fails_closed(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    frozen = json.loads((app / "input.json").read_text())
    frozen["order"] = 8
    (app / "input.json").write_text(json.dumps(frozen))
    write_submission(app, submission)
    output = verify(TASK, app, logs)
    assert output.details["input_binding"] == output.reward == 0.0
