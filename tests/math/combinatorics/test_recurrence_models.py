from __future__ import annotations

import json
from fractions import Fraction
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics._recurrence_models import (
    LinearRecurrenceEvaluationRequest,
    LinearRecurrenceEvaluationResult,
    PolynomialCoefficientRecurrenceEvaluationRequest,
    PolynomialCoefficientRecurrenceEvaluationResult,
)
from jacobian.math.combinatorics.operations import (
    evaluate_linear_recurrence,
    evaluate_polynomial_coefficient_recurrence,
)
from jacobian.math.combinatorics.recurrence_tables import (
    PolynomialCoefficientRecurrenceTableRequest,
)


def _q(value: int) -> dict[str, str]:
    return {"num": str(value), "den": "1"}


def _projection_payload(
    model: type[LinearRecurrenceEvaluationResult]
    | type[PolynomialCoefficientRecurrenceEvaluationResult],
) -> dict[str, object]:
    payload: dict[str, object] = {
        "coefficient_convention": "A_N_EQUALS_SUM_C_J_TIMES_A_N_MINUS_J_FOR_J_FROM_1",
    }
    if model is PolynomialCoefficientRecurrenceEvaluationResult:
        payload.update(
            coefficient_convention=(
                "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
            ),
            polynomial_convention="ASCENDING_POWERS_OF_N",
            recurrence_order=2,
        )
    return payload


@pytest.mark.parametrize(
    "model",
    [LinearRecurrenceEvaluationResult, PolynomialCoefficientRecurrenceEvaluationResult],
)
def test_recurrence_projection_language(
    model: type[LinearRecurrenceEvaluationResult]
    | type[PolynomialCoefficientRecurrenceEvaluationResult],
) -> None:
    payload = _projection_payload(model)
    for scope in ("PREFIX", "INDICES"):
        for count in range(1, 5):
            for indices in product(range(4), repeat=count):
                valid = (
                    indices == tuple(range(count))
                    if scope == "PREFIX"
                    else indices == tuple(sorted(set(indices)))
                )
                payload.update(
                    scope=scope,
                    values=[{"index": i, "value": _q(i)} for i in indices],
                )
                if valid:
                    result = model.model_validate_json(json.dumps(payload))
                    assert tuple(row.index for row in result.values) == indices
                else:
                    with pytest.raises(ValidationError) as caught:
                        model.model_validate_json(json.dumps(payload))
                    assert (
                        caught.value.errors()[0]["type"] == "combinatorics.result_bound"
                    )


@pytest.mark.parametrize(
    "model",
    [
        LinearRecurrenceEvaluationRequest,
        PolynomialCoefficientRecurrenceEvaluationRequest,
    ],
)
def test_only_one_recurrence_projection_can_be_selected(
    model: type[LinearRecurrenceEvaluationRequest]
    | type[PolynomialCoefficientRecurrenceEvaluationRequest],
) -> None:
    payload: dict[str, object] = {"initial_values": [_q(1)]}
    if model is LinearRecurrenceEvaluationRequest:
        payload.update(
            coefficients=[_q(1)],
            coefficient_convention="A_N_EQUALS_SUM_C_J_TIMES_A_N_MINUS_J_FOR_J_FROM_1",
        )
    else:
        payload.update(
            coefficient_polynomials=[[_q(1)], [_q(-1)]],
            coefficient_convention="SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0",
            polynomial_convention="ASCENDING_POWERS_OF_N",
        )
    for scope, count, indices in product(("PREFIX", "INDICES"), (None, 2), ([], [1])):
        payload.update(scope=scope, term_count=count, indices=indices)
        valid = (
            count is not None and not indices
            if scope == "PREFIX"
            else count is None and bool(indices)
        )
        if valid:
            parsed = model.model_validate_json(json.dumps(payload))
            assert (parsed.scope, parsed.term_count, parsed.indices) == (
                scope,
                count,
                tuple(indices),
            )
        else:
            with pytest.raises(ValidationError) as caught:
                model.model_validate_json(json.dumps(payload))
            assert caught.value.errors()[0]["type"] == "combinatorics.recurrence_scope"


@pytest.mark.parametrize(
    "model",
    [
        PolynomialCoefficientRecurrenceEvaluationRequest,
        PolynomialCoefficientRecurrenceTableRequest,
    ],
)
def test_polynomial_rows_obey_the_degree_envelope_on_decode(
    model: type[PolynomialCoefficientRecurrenceEvaluationRequest]
    | type[PolynomialCoefficientRecurrenceTableRequest],
) -> None:
    payload: dict[str, object] = {
        "coefficient_convention": "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0",
        "polynomial_convention": "ASCENDING_POWERS_OF_N",
    }
    if model is PolynomialCoefficientRecurrenceEvaluationRequest:
        payload.update(initial_values=[_q(1)], scope="PREFIX", term_count=2)
    else:
        payload.update(
            values=[_q(1), _q(1)], table_convention="VALUES_A_0_THROUGH_A_N_IN_ORDER"
        )
    for length in range(20):
        for position in (0, 1):
            rows = [[_q(1)], [_q(1)]]
            rows[position] = [_q(1)] * length
            payload["coefficient_polynomials"] = rows
            if 1 <= length <= 17:
                parsed = model.model_validate_json(json.dumps(payload))
                assert len(parsed.coefficient_polynomials[position]) == length
            else:
                with pytest.raises(ValidationError) as caught:
                    model.model_validate_json(json.dumps(payload))
                assert caught.value.errors()[0]["loc"] == (
                    "coefficient_polynomials",
                    position,
                )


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
    payload = _projection_payload(model)
    for scope, count in product(("PREFIX", "INDICES"), (*range(254, 260), 512, 513)):
        payload.update(
            scope=scope, values=[{"index": i, "value": _q(1)} for i in range(count)]
        )
        if scope == "INDICES" and count > 256:
            with pytest.raises(ValidationError) as caught:
                model.model_validate_json(json.dumps(payload))
            assert caught.value.errors()[0]["type"] == "combinatorics.result_bound"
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
