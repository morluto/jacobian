import json
from math import gcd
from pathlib import Path
from typing import Any

import pytest
from benchmarks.validation._verifier_child import run_verifier_in_child
from benchmarks.validation.mathematical_benchmarks_v1 import _fixtures


def _case(tmp_path: Path) -> tuple[Path, Path, Path]:
    return _fixtures._prepare_case(
        tmp_path, "pythagorean-generator-recurrence", "computed"
    )


@pytest.mark.parametrize(("m", "n"), [(2, 1), (5, 2), (12, 5), (6, 3), (3, 1), (4, 1)])
def test_euclidean_seed_and_its_eight_triples(tmp_path: Path, m: int, n: int) -> None:
    task, app, logs = _case(tmp_path)
    submission = json.loads((app / "submission.json").read_text())
    stages = []
    acceptable = True
    for index in range(8):
        # Euclid's two legs and hypotenuse determine the signed leg gap q.
        a, b = 2 * m * n, (m - n) * (m + n)
        c = m**2 + n**2
        parity = (m % 2) != (n % 2)
        common = gcd(m, n)
        stages.append(
            {
                "stage": index,
                "m": m,
                "n": n,
                "a": a,
                "b": b,
                "c": c,
                "q": b - a,
                "gcd": common,
                "parity_opposite": parity,
            }
        )
        acceptable &= common == 1 and parity and abs(a - b) == 1
        m, n = m + m + n, m
    submission["result"]["stages"] = stages
    _fixtures._write_json(app / "submission.json", submission)
    assert run_verifier_in_child(task, app, logs).reward == float(acceptable)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("stages", 4, "c"), 0),
        (("transform_matrix",), [[1, 2], [0, 1]]),
        (("transform_matrix", 0, 1), True),
        (("invariant_multiplier",), True),
        (("transform_determinant",), True),
        (("stages", 0, "gcd"), True),
        (("stages", 0, "q"), True),
        (("stages", 0, "stage"), False),
        (("stages", 0, "parity_opposite"), 1),
    ],
)
def test_invalid_recurrence_claim_scores_zero(
    tmp_path: Path, path: tuple[str | int, ...], value: object
) -> None:
    task, app, logs = _case(tmp_path)
    submission = json.loads((app / "submission.json").read_text())
    target: Any = submission["result"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    _fixtures._write_json(app / "submission.json", submission)
    assert run_verifier_in_child(task, app, logs).reward == 0.0


def test_reference_passes(tmp_path: Path) -> None:
    task, app, logs = _case(tmp_path)
    result = run_verifier_in_child(task, app, logs)
    assert result.reward == 1.0


def test_input_tamper_preserves_math_correctness(tmp_path: Path) -> None:
    """When the workspace input is altered, mathematical correctness is still
    reported (the recurrence is unchanged) while aggregate reward is gated to
    zero via input binding."""
    task, app, logs = _case(tmp_path)
    (app / "input.json").write_text("{}")
    result = run_verifier_in_child(task, app, logs)
    assert result.details["correctness"] == 1.0
    assert result.reward == 0.0
