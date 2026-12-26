from __future__ import annotations

from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT
    / "benchmarks/datasets/conjecture-probes-v1/projective-plane-order11-construction"
)


def test_oracle_and_point_relabeling_get_full_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    permutation = list(reversed(range(133)))
    submission["result"]["lines"] = [
        [permutation[point] for point in reversed(line)]
        for line in reversed(submission["result"]["lines"])
    ]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_repeated_pair_and_boolean_point_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["lines"][0][0] = submission["result"]["lines"][1][0]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
    write_submission(app, {"result": {"lines": [[False] * 12] * 133}})
    assert verify(TASK, app, logs).reward == 0.0


def test_input_and_extra_field_fail_closed(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["correctness"] == 1.0
    assert result.reward == 0.0
    submission["extra"] = None
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
