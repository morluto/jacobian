from __future__ import annotations

from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT / "benchmarks/datasets/conjecture-probes-v1/constant-weight-code-a23-6-10-2992"
)


def test_oracle_and_coordinate_permutation_get_full_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    words = submission["result"]["codewords"]
    submission["result"]["codewords"] = [
        f"{int(f'{int(word, 16):023b}'[::-1], 2):06x}" for word in reversed(words)
    ]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_wrong_distance_and_wrong_types_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["codewords"][1] = submission["result"]["codewords"][0]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
    write_submission(app, {"result": {"codewords": [True] * 2992}})
    assert verify(TASK, app, logs).reward == 0.0


def test_input_and_protocol_tampering_fail_closed(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["correctness"] == 1.0
    assert result.reward == 0.0
    (app / "submission.json").write_text('{"result":NaN}\n')
    assert verify(TASK, app, logs).reward == 0.0
