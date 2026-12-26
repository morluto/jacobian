"""Tests for typed linear-system solve outcomes (#1940)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian._exact import CanonicalRational
from jacobian.math.matrices._operation_models import (
    RationalLinearSolveRequest,
    RationalLinearSolveResult,
)
from jacobian.math.matrices._tools import (
    compute_inverse,
    compute_rational_linear_solve,
)


def _check_solution(
    request: RationalLinearSolveRequest, outcome: str, expected: tuple[int, ...] | None
) -> None:
    result = compute_rational_linear_solve(request)
    assert result.matrix == request.matrix
    assert result.rhs == request.rhs
    assert result.outcome == outcome
    assert result.convention == "LINEAR_SYSTEM_CLASSIFICATION_OVER_QQ"
    if expected is None:
        assert result.solution is None
    else:
        assert result.solution is not None
        assert tuple(value.as_fraction() for value in result.solution) == expected
        for row, bound in zip(request.matrix.entries, request.rhs, strict=True):
            assert (
                sum(a.as_fraction() * x for a, x in zip(row, expected, strict=True))
                == bound.as_fraction()
            )
    assert (
        RationalLinearSolveResult.model_validate_json(
            result.model_dump_json(), strict=True
        )
        == result
    )


@pytest.mark.parametrize(
    "rows,rhs,outcome,expected",
    [
        (((1, 0), (0, 1)), (2, 3), "UNIQUE", (2, 3)),
        (((1, 1), (1, 1)), (0, 1), "INCONSISTENT", None),
        (((1, 1), (1, 1)), (1, 1), "NON_UNIQUE", None),
        (((1, 2, 3), (4, 5, 6), (7, 8, 9)), (1, 1, 1), "NON_UNIQUE", None),
    ],
)
def test_square_system_outcomes(
    rows: tuple[tuple[int, ...], ...],
    rhs: tuple[int, ...],
    outcome: str,
    expected: tuple[int, ...] | None,
) -> None:
    def vector(values: tuple[int, ...]) -> tuple[CanonicalRational, ...]:
        return tuple(CanonicalRational.from_integer_ratio(v, 1) for v in values)

    request = RationalLinearSolveRequest.model_validate(
        {"matrix": {"entries": tuple(map(vector, rows))}, "rhs": vector(rhs)}
    )
    _check_solution(request, outcome, expected)


def test_fractional_system_from_json() -> None:
    request = RationalLinearSolveRequest.model_validate_json(
        json.dumps(
            {
                "matrix": {
                    "entries": [
                        [{"num": "1", "den": "2"}, {"num": "0", "den": "1"}],
                        [{"num": "0", "den": "1"}, {"num": "1", "den": "3"}],
                    ]
                },
                "rhs": [{"num": "1", "den": "2"}, {"num": "-5", "den": "3"}],
            }
        ),
        strict=True,
    )
    _check_solution(request, "UNIQUE", (1, -5))


def test_singular_inverse_rejected_by_the_exact_kernel() -> None:
    """Request parsing stays structural; the inverse kernel rejects singularity."""
    from jacobian.math.matrices._operation_models import (
        NonsingularIntegerMatrixRequest,
    )

    request = NonsingularIntegerMatrixRequest.model_validate(
        {"matrix": {"entries": [[1, 2], [2, 4]]}}
    )
    with pytest.raises(ValueError) as exc_info:
        compute_inverse(request)
    assert error_code(exc_info.value) == "matrix.singular_matrix"


def test_result_rejects_source_shape_mismatch() -> None:
    non_square = json.dumps(
        {
            "matrix": {"entries": [[{"num": "1", "den": "1"}]]},
            "rhs": [{"num": "1", "den": "1"}, {"num": "1", "den": "1"}],
            "outcome": "INCONSISTENT",
        }
    )
    with pytest.raises(ValidationError) as exc:
        RationalLinearSolveResult.model_validate_json(non_square)
    assert exc.value.errors()[0]["type"] == "matrix.shape_mismatch"
