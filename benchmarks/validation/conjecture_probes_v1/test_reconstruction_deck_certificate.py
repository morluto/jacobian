from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/reconstruction-deck-certificate"


def test_oracle_passes(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    result = verify(TASK, app, logs)
    assert result.reward == result.details["aggregate_reward"] == 1.0


def test_wrong_reconstruction_and_duplicate_card_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["embeddings"][0]["local_to_original"][:2] = reversed(
        submission["result"]["embeddings"][0]["local_to_original"][:2]
    )
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0

    app, logs, submission = prepare_case(TASK, tmp_path / "duplicate")
    submission["result"]["embeddings"][-1] = submission["result"]["embeddings"][0]
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_tampered_input_fails_independently(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "input.json").write_text("{}\n")
    result = verify(TASK, app, logs)
    assert result.details["input_binding"] == 0.0
    assert result.details["mathematics"] == 1.0
    assert result.reward == 0.0


def test_extra_witness_key_is_rejected(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["witness"] = []
    (app / "submission.json").write_text(json.dumps(submission) + "\n")
    assert verify(TASK, app, logs).reward == 0.0


def test_malformed_submission_is_rejected(tmp_path: Path) -> None:
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "submission.json").write_text('{"result":{},"result":{}}\n')
    assert verify(TASK, app, logs).reward == 0.0
