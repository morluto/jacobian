"""Independent rational spike tables replay through the benchmark reward boundary."""

import json
import shutil
from fractions import Fraction
from pathlib import Path

import pytest
from benchmarks.validation.mathematical_benchmarks_v1._verifier import _run_verifier

TASK = (
    Path(__file__).resolve().parents[3]
    / "benchmarks/datasets/mathematical-benchmarks-v1/continuous-spike-integral-separation"
)


def _wire(value: Fraction, multiple: int) -> dict[str, int]:
    return {
        "numerator": value.numerator * multiple,
        "denominator": value.denominator * multiple,
    }


def _result(alpha: Fraction, *, scaled: bool = False):
    spikes = []
    for n in range(12, 0, -1):
        center = n + Fraction(1, 2)
        left, right = center - alpha / n, center + alpha / n
        quantities = {
            "center": center,
            "half_width": (right - left) / 2,
            "left": left,
            "right": right,
            "area": (right - left) / 2,
            "integer_sample": Fraction(1, n) ** 2,
        }
        spikes.append(
            {
                "n": n,
                **{
                    key: _wire(value, 2 + n if scaled else 1)
                    for key, value in quantities.items()
                },
            }
        )
    return {"alpha": _wire(alpha, 3 if scaled else 1), "spikes": spikes}


def _reward(tmp_path: Path, result) -> float:
    app = tmp_path / "app"
    logs = tmp_path / "logs"
    app.mkdir()
    logs.mkdir()
    shutil.copy2(TASK / "environment" / "input.json", app / "input.json")
    (app / "submission.json").write_text(json.dumps({"result": result}))
    scored = _run_verifier(TASK, app, logs)
    assert scored.details["correctness"] == scored.reward
    return scored.reward


@pytest.mark.parametrize("alpha", [Fraction(1, 4), Fraction(1, 7), Fraction(3, 13)])
@pytest.mark.parametrize("scaled", [False, True])
def test_reward_accepts_equivalent_rational_spike_tables(
    tmp_path: Path, alpha: Fraction, scaled: bool
) -> None:
    assert _reward(tmp_path, _result(alpha, scaled=scaled)) == 1.0


@pytest.mark.parametrize(
    "mutation",
    [
        "too_wide",
        "wrong_area",
        "duplicate",
        "missing",
        "boolean_index",
        "boolean_area",
        "floating_sample",
        "string_alpha",
    ],
)
def test_reward_rejects_malformed_or_mathematically_wrong_spikes(
    tmp_path: Path, mutation: str
) -> None:
    result = _result(Fraction(1, 2) if mutation == "too_wide" else Fraction(1, 4))
    spikes = result["spikes"]
    first = spikes[-1]
    match mutation:
        case "wrong_area":
            first["area"] = {"numerator": 1, "denominator": 5}
        case "duplicate":
            spikes[0] = first
        case "missing":
            spikes.pop()
        case "boolean_index":
            first["n"] = True
        case "boolean_area":
            first["area"]["numerator"] = True
        case "floating_sample":
            first["integer_sample"]["numerator"] = 1.0
        case "string_alpha":
            result["alpha"] = "1/4"
    assert _reward(tmp_path, result) == 0.0
