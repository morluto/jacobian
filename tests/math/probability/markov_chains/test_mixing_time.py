from __future__ import annotations

import json
from fractions import Fraction
from typing import Any, cast

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.matrices.values import rational_matrix_from_fractions
from jacobian.math.probability.markov_chains import mixing_time, mixing_time_result
from jacobian.math.probability.markov_chains._models import (
    MixingTimeRequest,
    MixingTimeResult,
)
from jacobian.math.probability.markov_chains._tools import compute_mixing_time


def _r(num: int, den: int = 1) -> dict[str, str]:
    return {"num": str(num), "den": str(den)}


def _wire_matrix(matrix: list[list[dict[str, str]]]) -> dict[str, object]:
    return {"domain": "QQ", "entries": matrix}


def _request(
    *, epsilon: tuple[int, int] = (1, 100), max_steps: int = 8
) -> MixingTimeRequest:
    return MixingTimeRequest.model_validate_json(
        json.dumps(
            {
                "matrix": {
                    "domain": "QQ",
                    "entries": [[_r(1, 2), _r(1, 2)], [_r(1, 4), _r(3, 4)]],
                },
                "epsilon": _r(*epsilon),
                "max_steps": max_steps,
            }
        )
    )


@pytest.mark.parametrize(
    "a,b",
    [
        (Fraction(1, 2), Fraction(1, 4)),
        (Fraction(3, 4), Fraction(2, 3)),
        (Fraction(1, 4), Fraction(3, 4)),
    ],
)
def test_two_state_mixing_obeys_the_closed_form_threshold(
    a: Fraction, b: Fraction
) -> None:
    # The stationary mass at state zero is b/(a+b). Each row's deviation
    # from that mass is multiplied by 1-a-b on every transition.
    def wire(value: Fraction) -> dict[str, str]:
        return _r(value.numerator, value.denominator)

    matrix = _wire_matrix([[wire(1 - a), wire(a)], [wire(b), wire(1 - b)]])
    rho = abs(1 - a - b)
    initial = max(a, b) / (a + b)
    distances = [initial * rho**step for step in range(6)]
    for bound in (1, 3, 5):
        for epsilon in {Fraction(1), Fraction(1, 100), *(d for d in distances if d)}:
            request = MixingTimeRequest.model_validate_json(
                json.dumps(
                    {
                        "matrix": matrix,
                        "epsilon": wire(epsilon),
                        "max_steps": bound,
                    }
                )
            )
            result = compute_mixing_time(request)
            first = next(
                (
                    i
                    for i, distance in enumerate(distances[: bound + 1])
                    if distance <= epsilon
                ),
                None,
            )
            last = bound if first is None else first
            assert result.status == ("BOUND_EXCEEDED" if first is None else "FOUND")
            assert result.mixing_time == first
            assert result.steps_examined == last + 1
            assert result.max_total_variation_distance is not None
            assert result.max_total_variation_distance.as_fraction() == distances[last]
            assert (
                MixingTimeResult.model_validate_json(result.model_dump_json()) == result
            )


def test_mixing_reuses_one_request_local_flint_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.probability.markov_chains import _flint

    original_convert = _flint.transition_matrix_to_flint
    original_solve = _flint.solve_stationary_class
    original_search = _flint.mixing_time_search
    converted: list[Any] = []
    stationary_backends: list[Any] = []
    search_backends: list[Any] = []

    def convert(matrix: Any) -> Any:
        result = original_convert(matrix)
        converted.append(result)
        return result

    def solve(*args: Any, **kwargs: Any) -> Any:
        stationary_backends.append(kwargs.get("transition"))
        return original_solve(*args, **kwargs)

    def search(*args: Any, **kwargs: Any) -> Any:
        search_backends.append(kwargs.get("transition"))
        return original_search(*args, **kwargs)

    monkeypatch.setattr(_flint, "transition_matrix_to_flint", convert)
    monkeypatch.setattr(_flint, "solve_stationary_class", solve)
    monkeypatch.setattr(_flint, "mixing_time_search", search)

    compute_mixing_time(_request())

    assert len(converted) == 1
    assert len(stationary_backends) == 1
    assert len(search_backends) == 1
    assert stationary_backends[0] is converted[0]
    assert search_backends[0] is converted[0]


def test_three_state_lazy_complete_chain_matches_closed_form_distances() -> None:
    # P = (I + J/3)/2 has stationary uniform distribution and contracts every
    # zero-sum row vector by 1/2. Starting from a point mass, TV distance is
    # therefore (2/3) * 2^-t, independently of the matrix backend.
    request = MixingTimeRequest.model_validate_json(
        json.dumps(
            {
                "matrix": _wire_matrix(
                    [
                        [_r(2, 3), _r(1, 6), _r(1, 6)],
                        [_r(1, 6), _r(2, 3), _r(1, 6)],
                        [_r(1, 6), _r(1, 6), _r(2, 3)],
                    ]
                ),
                "epsilon": _r(1, 20),
                "max_steps": 8,
            }
        )
    )
    result = compute_mixing_time(request)
    assert result.mixing_time == 4
    assert result.max_total_variation_distance is not None
    assert result.max_total_variation_distance.as_fraction() == Fraction(1, 24)


@pytest.mark.parametrize(
    "status,time,steps,distance,epsilon,code",
    [
        ("FOUND", 2, 3, (1, 4), (1, 2), "mixing_found_payload_invalid"),
        ("FOUND", 1, 2, (1, 4), (1, 1), "mixing_found_payload_invalid"),
        ("FOUND", 0, 1, (1, 4), (3, 2), "mixing_epsilon_out_of_range"),
        ("BOUND_EXCEEDED", None, 2, (3, 4), (0, 1), "mixing_epsilon_out_of_range"),
        ("NOT_ERGODIC", None, 0, None, (-1, 2), "mixing_epsilon_out_of_range"),
        ("BOUND_EXCEEDED", None, 2, (1, 1), (1, 2), "mixing_distance_out_of_range"),
    ],
)
def test_decoded_mixing_states_require_reachable_bounds(
    status: str,
    time: int | None,
    steps: int,
    distance: tuple[int, int] | None,
    epsilon: tuple[int, int],
    code: str,
) -> None:
    payload = {
        "status": status,
        "max_steps": 1,
        "steps_examined": steps,
        "mixing_time": time,
        "epsilon": _r(*epsilon),
        "max_total_variation_distance": _r(*distance) if distance else None,
    }
    with pytest.raises(ValidationError) as exc:
        MixingTimeResult.model_validate_json(json.dumps(payload))
    assert exc.value.errors()[0]["type"] == "markov_chain." + code


@pytest.mark.parametrize("p", (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)))
def test_supplied_stationary_target_is_the_common_transition_row(p: Fraction) -> None:
    row = (p, 1 - p)
    matrix = rational_matrix_from_fractions((row, row))
    found = mixing_time(matrix, row, Fraction(1, 10), 1)
    assert found.mixing_time == 1 and found.max_total_variation_distance == 0
    for other, reason in (
        ((Fraction(1),), "mixing_stationary_length_mismatch"),
        ((p, p + 1), "mixing_stationary_not_probability"),
        ((Fraction(0), Fraction(1)), "mixing_stationary_not_invariant"),
    ):
        with pytest.raises(OperationDomainValidationError) as exc:
            mixing_time(matrix, other, Fraction(1, 10), 1)
        assert exc.value.errors()[0]["type"] == "markov_chain." + reason


@pytest.mark.parametrize("bad", [True, 0.5])
def test_native_mixing_rejects_inexact_inputs_before_arithmetic(bad: object) -> None:
    matrix = _request().matrix
    with pytest.raises(OperationDomainValidationError) as exc:
        mixing_time_result(matrix, cast(Any, bad), 1)
    assert exc.value.errors()[0]["type"] == "markov_chain.mixing_epsilon_not_exact"
    with pytest.raises(OperationDomainValidationError) as exc:
        mixing_time(matrix, (cast(Any, bad), Fraction(1, 2)), Fraction(1, 2), 1)
    assert exc.value.errors()[0]["type"] == "markov_chain.mixing_stationary_not_exact"


@pytest.mark.parametrize("digits", [18, 25, 29])
def test_supplied_stationary_height_follows_the_chain(digits: int) -> None:
    scale = 10**digits
    a, b = Fraction(1, scale), Fraction(scale, scale + 1)
    matrix = rational_matrix_from_fractions(((1 - a, a), (b, 1 - b)))
    first = b / (a + b)
    assert first.denominator > 10**32
    assert mixing_time(matrix, (first, 1 - first), Fraction(1), 1).mixing_time == 0

    impossible = Fraction(1, 2**1000)
    with pytest.raises(OperationDomainValidationError) as caught:
        mixing_time(matrix, (impossible, 1 - impossible), Fraction(1), 1)
    assert (
        caught.value.errors()[0]["type"]
        == "markov_chain.mixing_stationary_height_inconsistent"
    )


def test_closed_singletons_skip_unused_power_growth_admission() -> None:
    size = 32
    request = MixingTimeRequest.model_validate_json(
        json.dumps(
            {
                "matrix": _wire_matrix(
                    [[_r(int(i == j)) for j in range(size)] for i in range(size)]
                ),
                "epsilon": _r(1, 2),
                "max_steps": 256,
            }
        )
    )
    result = compute_mixing_time(request)
    assert result.status == "NOT_ERGODIC"
    assert result.steps_examined == 0


@pytest.mark.parametrize(
    "matrix", [[[_r(0), _r(1)], [_r(1), _r(0)]], [[_r(1), _r(0)], [_r(0), _r(1)]]]
)
def test_nonergodic_chains_return_typed_outcome(
    matrix: list[list[dict[str, str]]],
) -> None:
    request = MixingTimeRequest.model_validate_json(
        json.dumps(
            {"matrix": _wire_matrix(matrix), "epsilon": _r(1, 10), "max_steps": 4}
        )
    )
    assert compute_mixing_time(request).status == "NOT_ERGODIC"


def test_search_bounds_reject_before_exact_matrix_powers() -> None:
    request = MixingTimeRequest.model_validate_json(
        json.dumps(
            {
                "matrix": {
                    "domain": "QQ",
                    "entries": [
                        [_r(1 if i == j else 0) for j in range(33)] for i in range(33)
                    ],
                },
                "epsilon": _r(1, 10),
                "max_steps": 4,
            }
        )
    )
    with pytest.raises(OperationDomainValidationError) as error:
        compute_mixing_time(request)
    assert error.value.errors()[0]["type"] == "markov_chain.transition_matrix_dimension"
    request = _request(epsilon=(0, 1))
    with pytest.raises(OperationDomainValidationError) as error:
        compute_mixing_time(request)
    assert error.value.errors()[0]["type"] == "markov_chain.mixing_epsilon_out_of_range"


def test_search_rejects_a_rational_height_that_cannot_fit_the_result() -> None:
    denominator = 10**31
    matrix = [
        [
            _r(denominator - 1, denominator)
            if row == column
            else _r(1, denominator)
            if column == (row + 1) % 8
            else _r(0)
            for column in range(8)
        ]
        for row in range(8)
    ]
    request = MixingTimeRequest.model_validate_json(
        json.dumps(
            {
                "matrix": _wire_matrix(matrix),
                "epsilon": _r(1, 10),
                "max_steps": 256,
            }
        )
    )
    with pytest.raises(OperationDomainValidationError) as error:
        compute_mixing_time(request)
    assert (
        error.value.errors()[0]["type"]
        == "markov_chain.mixing_result_height_exceeds_bound"
    )
