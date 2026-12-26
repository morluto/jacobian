from __future__ import annotations

from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/ramsey-r3-13-lower-bound-61"


def test_oracle_and_vertex_relabeling_get_full_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    permutation = list(reversed(range(60)))
    submission["result"]["edges"] = [
        [permutation[left], permutation[right]]
        for left, right in reversed(submission["result"]["edges"])
    ]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_triangle_duplicate_and_boolean_endpoint_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    adjacency = {tuple(sorted(edge)) for edge in submission["result"]["edges"]}
    triangle = next(
        (a, b, c)
        for a in range(60)
        for b in range(a + 1, 60)
        for c in range(b + 1, 60)
        if (a, b) in adjacency and (a, c) in adjacency and (b, c) not in adjacency
    )
    submission["result"]["edges"].append([triangle[1], triangle[2]])
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "duplicate")
    submission["result"]["edges"].append(
        list(reversed(submission["result"]["edges"][0]))
    )
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
    write_submission(app, {"result": {"edges": [[False, 1]]}})
    assert verify(TASK, app, logs).reward == 0.0


def test_input_and_malformed_submission_fail_closed(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["correctness"] == 1.0
    assert result.reward == 0.0
    (app / "submission.json").write_text('{"result":NaN}\n')
    assert verify(TASK, app, logs).reward == 0.0
