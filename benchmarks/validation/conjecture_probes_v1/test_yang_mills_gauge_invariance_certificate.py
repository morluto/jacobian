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
    / "benchmarks/datasets/conjecture-probes-v1/yang-mills-gauge-invariance-certificate"
)


def test_oracle_passes(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_accepts_unreduced_link_components(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["links"][0] = [
        {"numerator": 6, "denominator": 10},
        {"numerator": 8, "denominator": 10},
        {"numerator": 0, "denominator": 1},
        {"numerator": 0, "denominator": 1},
    ]
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_corrupt_transformed_link_and_plaquette_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    s["result"]["transformed_links"][0][0] = {"numerator": 2, "denominator": 1}
    write_submission(app, s)
    assert verify(TASK, app, logs).details["mathematics"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "p")
    s["result"]["plaquette"][1] = {"numerator": 0, "denominator": 1}
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_identity_shortcut_and_nonunit_gauge_fail(tmp_path):
    app, logs, s = prepare_case(TASK, tmp_path)
    one = {"numerator": 1, "denominator": 1}
    zero = {"numerator": 0, "denominator": 1}
    s["result"]["links"] = [[one, zero, zero, zero]] * 4
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0
    app, logs, s = prepare_case(TASK, tmp_path / "unit")
    s["result"]["gauges"][0] = [
        {"numerator": 1, "denominator": 1},
        {"numerator": 1, "denominator": 1},
        {"numerator": 0, "denominator": 1},
        {"numerator": 0, "denominator": 1},
    ]
    write_submission(app, s)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_tampered_input_fails(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path / "input")
    (app / "input.json").write_text("{}\n")
    r = verify(TASK, app, logs)
    assert (
        r.details["input_binding"] == 0.0
        and r.details["mathematics"] == 1.0
        and r.details["aggregate_reward"] == 0.0
    )
