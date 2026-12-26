import json
from fractions import Fraction

import pytest
from pydantic import ValidationError

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS
from jacobian.canonical import format_canonical_integer
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.matrices.values import rational_matrix_from_fractions
from jacobian.math.probability.markov_chains import stationary_distribution_result
from jacobian.math.probability.markov_chains._models import (
    StationaryDistributionRequest,
    TransitionMatrixRequest,
)
from jacobian.math.probability.markov_chains._tools import (
    compute_ergodic_decision,
    compute_stationary_distribution,
)


def _two_state_counterexample(exponent: int) -> dict[str, object]:
    def ratio(n: int, d: int) -> dict[str, str]:
        return {"num": format_canonical_integer(n), "den": format_canonical_integer(d)}

    two, three = 2**exponent, 3**exponent
    p = (three - 1) // 2
    entries = [
        [ratio(two - 1, two), ratio(1, two)],
        [ratio(p, three), ratio(three - p, three)],
    ]
    return {"matrix": {"domain": "QQ", "entries": entries}}


def test_stationary_height_limit_does_not_block_ergodicity() -> None:
    payload = json.dumps(_two_state_counterexample(45_000))
    request = StationaryDistributionRequest.model_validate_json(payload)
    decision = compute_ergodic_decision(
        TransitionMatrixRequest.model_validate_json(payload)
    )
    assert decision.is_ergodic
    with pytest.raises(OperationDomainValidationError) as error:
        compute_stationary_distribution(request)
    assert (
        error.value.errors()[0]["type"]
        == "markov_chain.stationary_height_exceeds_bound"
    )


def test_useful_near_boundary_stationary_request_remains_admitted() -> None:
    request = StationaryDistributionRequest.model_validate_json(
        json.dumps(_two_state_counterexample(4_000))
    )

    result = compute_stationary_distribution(request)
    (extreme,) = result.extreme_distributions
    a = request.matrix.entries[0][1].as_fraction()
    b = request.matrix.entries[1][0].as_fraction()
    assert tuple(x.as_fraction() for x in extreme.distribution) == (
        b / (a + b),
        a / (a + b),
    )


@pytest.mark.parametrize("exponent", [100, MAX_CANONICAL_RATIONAL_DIGITS - 1])
def test_transient_height_is_only_charged_for_retaining_the_source(
    exponent: int,
) -> None:
    p = Fraction(1, 10**exponent)
    matrix = (
        (Fraction(), p, 1 - p),
        (Fraction(), Fraction(1), Fraction()),
        (Fraction(), Fraction(), Fraction(1)),
    )
    result = stationary_distribution_result(rational_matrix_from_fractions(matrix))
    assert [item.closed_class for item in result.extreme_distributions] == [(1,), (2,)]
    assert (
        tuple(value.as_fraction() for value in result.transition_matrix.entries[0])
        == matrix[0]
    )
    type(result).model_validate_json(result.model_dump_json())


def test_native_stationary_rejects_unrepresentable_transient_source() -> None:
    p = Fraction(1, 10**MAX_CANONICAL_RATIONAL_DIGITS)
    matrix = (
        (Fraction(), p, 1 - p),
        (Fraction(), Fraction(1), Fraction()),
        (Fraction(), Fraction(), Fraction(1)),
    )
    # The canonical carrier rejects an unrepresentable source before the
    # operation can be admitted; this is the public boundary for native APIs.
    with pytest.raises(ValidationError) as error:
        stationary_distribution_result(rational_matrix_from_fractions(matrix))
    assert error.value.errors()[0]["type"] == "exact_integer.digit_bound"
