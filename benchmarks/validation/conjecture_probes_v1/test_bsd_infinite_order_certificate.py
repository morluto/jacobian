from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/bsd-infinite-order-certificate"


def test_oracle_passes(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_wrong_multiple_and_divisibility_label_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["double"][0] = "0"
    write_submission(app, s)
    assert verify(TASK, app, logs).details["mathematics"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "label")
    s["result"]["y_square_divides_discriminant"] = True
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_singular_curve_and_torsion_shortcut_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"].update(
        {
            "A": 0,
            "B": 0,
            "point": [0, 0],
            "discriminant": 0,
            "y_square": 0,
            "double": ["0", "0"],
            "triple": ["0", "0"],
        }
    )
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_tampered_input_fails_closed(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path / "input")
    (app / "input.json").write_text("{}\n")
    reward = verify(TASK, app, logs)
    assert reward.details["input_binding"] == 0.0
    assert reward.details["mathematics"] == 1.0
    assert reward.details["aggregate_reward"] == 0.0


def test_unused_evidence_file_does_not_affect_reward(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    write_submission(app, s)
    (app / "evidence").mkdir(exist_ok=True)
    (app / "evidence/answer.txt").write_text("not-json")
    verdict = verify(TASK, app, logs)
    assert verdict.details["aggregate_reward"] == 1.0


def test_undeclared_witness_key_is_rejected(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["witness"] = [{"path": "evidence/answer.txt", "sha256": "sha256:" + "0" * 64}]
    (app / "submission.json").write_text(json.dumps(s) + "\n")
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
