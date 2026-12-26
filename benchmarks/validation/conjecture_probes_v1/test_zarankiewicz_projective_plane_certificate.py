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
    / "benchmarks/datasets/conjecture-probes-v1/zarankiewicz-projective-plane-certificate"
)


def test_oracle_and_independent_projective_order_pass(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    permutation = list(reversed(range(13)))
    result = submission["result"]
    result["points"] = [result["points"][i] for i in permutation]
    result["lines"] = [result["lines"][i] for i in permutation]
    inverse = {old: new for new, old in enumerate(permutation)}
    result["edges"] = sorted([[inverse[i], inverse[j]] for i, j in result["edges"]])
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_missing_edge_and_bad_pair_count_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["edges"][-1] = submission["result"]["edges"][0]
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "pair")
    submission["result"]["left_pair_common_counts"][0]["common_neighbors"] = 0
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0


def test_boolean_edge_count_is_rejected(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["edge_count"] = True
    write_submission(app, submission)
    result = verify(TASK, app, logs)
    assert result.details["mathematics"] == 0.0
    assert result.reward == 0.0


def test_input_binding_fails_independently(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path / "input")
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["mathematics"] == 1.0
    assert result.reward == 0.0


def test_malformed_submission_fails_closed(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "submission.json").write_text('{"result": NaN}\n')
    assert verify(TASK, app, logs).reward == 0.0
