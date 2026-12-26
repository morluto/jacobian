from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest
from benchmarks.validation.mathematical_benchmarks_v1 import (
    _fixtures,
    _verifier,
)

TASK = "symbolic-block-determinant-decomposition"


def _q(value) -> dict[str, int]:
    parsed = Fraction(value)
    return {"numerator": parsed.numerator, "denominator": parsed.denominator}


def _matrix(rows: list[list[str]]) -> list[list[dict[str, int]]]:
    return [[_q(entry) for entry in row] for row in rows]


def _check(tmp_path: Path, expected: float, **updates: object) -> None:
    task, app, logs = _fixtures._prepare_case(tmp_path, TASK, "computed")
    path = app / "submission.json"
    submission = json.loads(path.read_text())
    submission["result"].update(updates)
    _fixtures._write_json(path, submission)
    outcome = _verifier._run_verifier(task, app, logs)
    assert outcome.details["correctness"] == expected
    assert outcome.reward == expected


def test_accepts_alternative_sum_zero_basis(tmp_path: Path) -> None:
    _check(
        tmp_path,
        1.0,
        basis_change=_matrix([["1", "1", "0"], ["1", "-1", "1"], ["1", "0", "-1"]]),
        basis_change_inverse=_matrix(
            [
                ["1/3", "1/3", "1/3"],
                ["2/3", "-1/3", "-1/3"],
                ["1/3", "1/3", "-2/3"],
            ]
        ),
    )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        (
            "basis_change_inverse",
            _matrix([["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]),
        ),
        ("channels", ["A-B", "A+2B", "A-B"]),
        (
            "basis_change",
            _matrix([["1", "1", "1"], ["1", "-1", "0"], ["0", "0", "-1"]]),
        ),
    ],
)
def test_rejects_corrupted_certificates(
    tmp_path: Path,
    field: str,
    replacement: object,
) -> None:
    _check(tmp_path, 0.0, **{field: replacement})


@pytest.mark.parametrize("powers,expected", [((1, 2), 1.0), ((2, 1), 0.0)])
def test_reordered_factors_retain_channel_multiplicities(
    tmp_path: Path, powers: tuple[int, int], expected: float
) -> None:
    _check(
        tmp_path,
        expected,
        determinant_identity={
            "factors": [
                {"matrix": "A+2B", "exponent": powers[0]},
                {"matrix": "A-B", "exponent": powers[1]},
            ]
        },
    )


def test_enforces_common_channel_first(tmp_path: Path) -> None:
    # Swap the first two columns and the corresponding inverse rows together.
    # This is a valid diagonalization with the common channel second.
    _check(
        tmp_path,
        0.0,
        basis_change=_matrix([["1", "1", "1"], ["-1", "1", "0"], ["0", "1", "-1"]]),
        basis_change_inverse=_matrix(
            [
                ["1/3", "-2/3", "1/3"],
                ["1/3", "1/3", "1/3"],
                ["1/3", "1/3", "-2/3"],
            ]
        ),
        channels=["A-B", "A+2B", "A-B"],
    )
