from __future__ import annotations

from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/hadamard-order664-construction"


def test_oracle_and_equivalent_sign_permutation_get_full_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    rows = list(reversed(submission["result"]["rows"]))
    rows[0] = "".join("1" if bit == "0" else "0" for bit in rows[0])
    rows = [row[1:] + row[:1] for row in rows]
    submission["result"]["rows"] = rows
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_nonorthogonal_and_wrong_shape_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    row = submission["result"]["rows"][1]
    submission["result"]["rows"][1] = ("1" if row[0] == "0" else "0") + row[1:]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
    write_submission(app, {"result": {"rows": [True] * 664}})
    assert verify(TASK, app, logs).reward == 0.0


def test_input_and_oversized_submission_fail_closed(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["correctness"] == 1.0
    assert result.reward == 0.0
    (app / "submission.json").write_text(" " * (16 * 1024 * 1024 + 1))
    assert verify(TASK, app, logs).reward == 0.0
