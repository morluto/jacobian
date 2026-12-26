from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT
    / "benchmarks/datasets/conjecture-probes-v1/navier-stokes-polynomial-certificate"
)


def _q(value) -> dict[str, int]:
    parsed = Fraction(value)
    return {"numerator": parsed.numerator, "denominator": parsed.denominator}


def _qs(values: list[object]) -> list[dict[str, int]]:
    return [_q(item) for item in values]


def test_oracle_and_alternative_scaled_rotation_pass(tmp_path: Path) -> None:
    app, logs, _submission = prepare_case(TASK, tmp_path)
    assert verify(TASK, app, logs).reward == 1.0
    app, logs, submission = prepare_case(TASK, tmp_path / "alt")
    submission["result"] = {
        "velocity": [_qs(["0", "0", "-2"]), _qs(["0", "2", "0"])],
        "pressure": _qs(["0", "0", "0", "2", "0", "2"]),
        "divergence": _qs(["0"]),
        "momentum_x": _qs(["0", "0", "0"]),
        "momentum_y": _qs(["0", "0", "0"]),
        "vorticity": _q("4"),
    }
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_zero_field_and_wrong_residual_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["velocity"] = [_qs(["0"] * 3), _qs(["0"] * 3)]
    submission["result"]["pressure"] = _qs(["0"] * 6)
    submission["result"]["vorticity"] = _q("0")
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["correctness"] == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "residual")
    submission["result"]["momentum_x"][1] = _q("1")
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0


def test_tampered_input_is_diagnostic_only_for_math(tmp_path: Path) -> None:
    app, logs, _submission = prepare_case(TASK, tmp_path)
    (app / "input.json").write_text("{}\n")
    reward = verify(TASK, app, logs)
    assert reward.details["input_binding"] == 0.0
    assert reward.details["correctness"] == 1.0
    assert reward.reward == 0.0
