from __future__ import annotations

from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT / "benchmarks/datasets/conjecture-probes-v1/littlewood-certified-finite-search"
)


def test_oracle_passes(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_missing_record_and_wrong_argmin_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["records"].pop()
    write_submission(app, s)
    assert verify(TASK, app, logs).details["mathematics"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "arg")
    s["result"]["argmin_n"] = 1
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_corrupt_bound_and_floor_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["records"][0]["upper"] = "1"
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "floor")
    s["result"]["records"][0]["floors"][0] += 1
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
