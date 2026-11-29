from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics._recurrence_models import (
    LinearRecurrenceEvaluationResult,
    PolynomialCoefficientRecurrenceEvaluationRequest,
    PolynomialCoefficientRecurrenceEvaluationResult,
)
from jacobian.math.combinatorics.operations import (
    evaluate_linear_recurrence,
    evaluate_polynomial_coefficient_recurrence,
)


@contextmanager
def raises_code(code: str) -> Iterator[None]:
    with pytest.raises(ValidationError) as exc_info:
        yield
    assert exc_info.value.errors()[0]["type"] == code


def _q(value: int) -> dict[str, str]:
    return {"num": str(value), "den": "1"}


def _result() -> dict[str, object]:
    return {
        "coefficient_convention": (
            "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
        ),
        "polynomial_convention": "ASCENDING_POWERS_OF_N",
        "scope": "PREFIX",
        "recurrence_order": 2,
        "values": [
            {"index": index, "value": _q(value)}
            for index, value in enumerate((1, 1, 2, 3))
        ],
    }


@pytest.mark.parametrize(
    "values",
    [
        [
            {"index": 1, "value": _q(1)},
            {"index": 2, "value": _q(2)},
            {"index": 3, "value": _q(3)},
        ],
        [
            {"index": 0, "value": _q(1)},
            {"index": 2, "value": _q(2)},
            {"index": 2, "value": _q(2)},
            {"index": 3, "value": _q(3)},
        ],
        [
            {"index": 0, "value": _q(1)},
            {"index": 2, "value": _q(2)},
            {"index": 1, "value": _q(1)},
            {"index": 3, "value": _q(3)},
        ],
    ],
)
def test_polynomial_recurrence_result_rejects_malformed_prefix_projection(
    values: list[dict[str, object]],
) -> None:
    result = _result()
    result["values"] = values

    with raises_code("combinatorics.result_bound"):
        PolynomialCoefficientRecurrenceEvaluationResult.model_validate_json(
            json.dumps(result)
        )


def test_polynomial_recurrence_result_accepts_canonical_projection() -> None:
    result = PolynomialCoefficientRecurrenceEvaluationResult.model_validate_json(
        json.dumps(_result())
    )

    assert tuple(item.index for item in result.values) == (0, 1, 2, 3)


def test_polynomial_recurrence_aborts_when_an_intermediate_exceeds_digit_bound() -> (
    None
):
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59)
    denominators = []
    for prime in primes:
        denominator = prime
        while len(str(denominator * prime)) <= 64:
            denominator *= prime
        denominators.append(str(denominator))
    request = {
        "coefficient_polynomials": [
            [_q(50), _q(-1)],
            [{"num": "1", "den": denominator} for denominator in denominators],
        ],
        "initial_values": [_q(1)],
        "coefficient_convention": (
            "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
        ),
        "polynomial_convention": "ASCENDING_POWERS_OF_N",
        "scope": "PREFIX",
        "term_count": 100,
        "indices": [],
    }

    parsed = PolynomialCoefficientRecurrenceEvaluationRequest.model_validate_json(
        json.dumps(request)
    )
    with pytest.raises(OperationDomainValidationError) as caught:
        evaluate_polynomial_coefficient_recurrence(
            parsed.coefficient_polynomials,
            parsed.initial_values,
            parsed.coefficient_convention,
            parsed.polynomial_convention,
            parsed.scope,
            parsed.term_count,
            parsed.indices,
        )
    assert caught.value.errors()[0]["loc"] == ("values", 31)
    assert caught.value.errors()[0]["type"] == "combinatorics.rational_bound"


@pytest.mark.parametrize(
    "model",
    [LinearRecurrenceEvaluationResult, PolynomialCoefficientRecurrenceEvaluationResult],
)
def test_sparse_projection_limit_is_independent_of_prefix_length(
    model: type[LinearRecurrenceEvaluationResult]
    | type[PolynomialCoefficientRecurrenceEvaluationResult],
) -> None:
    payload = _result()
    if model is LinearRecurrenceEvaluationResult:
        payload.pop("polynomial_convention")
        payload.pop("recurrence_order")
        payload["coefficient_convention"] = (
            "A_N_EQUALS_SUM_C_J_TIMES_A_N_MINUS_J_FOR_J_FROM_1"
        )
    for scope, count in (("PREFIX", 513), ("INDICES", 256), ("INDICES", 257)):
        payload.update(
            scope=scope, values=[{"index": i, "value": _q(1)} for i in range(count)]
        )
        if scope == "INDICES" and count == 257:
            with raises_code("combinatorics.result_bound"):
                model.model_validate_json(json.dumps(payload))
        else:
            assert len(model.model_validate_json(json.dumps(payload)).values) == count


@pytest.mark.parametrize("ratio", [Fraction(10**64 - 1), Fraction(-1, 10**64 - 1)])
def test_geometric_recurrence_roundtrips_large_exact_values(ratio: Fraction) -> None:
    value = CanonicalRational.from_fraction(ratio)
    indices = (66, 67, 68)
    result = evaluate_linear_recurrence(
        (value,),
        (value,),
        "A_N_EQUALS_SUM_C_J_TIMES_A_N_MINUS_J_FOR_J_FROM_1",
        "INDICES",
        None,
        indices,
    )
    decoded = LinearRecurrenceEvaluationResult.model_validate_json(
        result.model_dump_json()
    )
    assert [(row.index, row.value.as_fraction()) for row in decoded.values] == [
        (index, ratio ** (index + 1)) for index in indices
    ]
