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
    / "benchmarks/datasets/conjecture-probes-v1/totient-preimage-completeness-certificate"
)


def test_oracle_and_equivalent_representations_pass(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    submission["result"]["solutions"].reverse()
    submission["result"]["candidate_primes"].reverse()
    submission["result"]["prime_power_options"].reverse()
    submission["result"]["solutions"][0]["factorization"].reverse()
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0
    app, logs, submission = prepare_case(TASK, tmp_path / "minimal")
    for optional in (
        "candidate_primes",
        "prime_power_options",
        "enumerated_branch_count",
    ):
        submission["result"].pop(optional)
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_incomplete_classification_and_wrong_types_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["solutions"].pop()
    write_submission(app, submission)
    output = verify(TASK, app, logs)
    assert output.details["mathematics"] == output.reward == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "type")
    submission["result"]["solutions"][0]["factorization"][0][1] = 1.0
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0


def test_boolean_totient_is_rejected(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["solutions"][0]["totient"] = True
    write_submission(app, submission)
    result = verify(TASK, app, logs)
    assert result.details["mathematics"] == 0.0
    assert result.reward == 0.0


def test_malformed_submission_and_tampered_input_fail(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "submission.json").write_text('{"result":{},"result":{}}\n')
    assert verify(TASK, app, logs).reward == 0.0
    app, logs, _ = prepare_case(TASK, tmp_path / "input")
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["mathematics"] == 1.0
    assert result.reward == 0.0


def test_unused_evidence_file_does_not_affect_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    write_submission(app, submission)
    (app / "evidence").mkdir(exist_ok=True)
    (app / "evidence/answer.json").write_text("tampered\n")
    assert verify(TASK, app, logs).reward == 1.0
