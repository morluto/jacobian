from __future__ import annotations

from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT / "benchmarks/datasets/conjecture-probes-v1/hodge-blowup-divisor-certificate"
)


def test_oracle_and_negative_cubic_pass(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0
    app, logs, s = prepare_case(TASK, tmp_path / "neg")
    s["result"]["coefficients"] = [-x for x in s["result"]["coefficients"]]
    for row in s["result"]["point_checks"]:
        row["gradient"] = [-x for x in row["gradient"]]
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_nonvanishing_point_and_fake_gradient_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["coefficients"][9] = 1
    write_submission(app, s)
    assert verify(TASK, app, logs).details["mathematics"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "g")
    s["result"]["point_checks"][0]["gradient"] = [0, 0, 0]
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_scaled_polynomial_and_wrong_intersection_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["coefficients"] = [2 * x for x in s["result"]["coefficients"]]
    for row in s["result"]["point_checks"]:
        row["gradient"] = [2 * x for x in row["gradient"]]
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "i")
    s["result"]["self_intersection"] = 4
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
