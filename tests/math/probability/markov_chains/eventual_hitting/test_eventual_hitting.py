from __future__ import annotations

from fractions import Fraction

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.matrices.values import rational_matrix_from_fractions
from jacobian.math.probability.markov_chains.eventual_hitting._models import (
    EventualHittingProfileRequest,
)
from jacobian.math.probability.markov_chains.eventual_hitting._tools import (
    compute_ehp_op,
)
from jacobian.math.probability.markov_chains.eventual_hitting.operations import (
    compute_eventual_hitting_profile,
)

_HALF = Fraction(1, 2)


@pytest.mark.parametrize(
    ("rows", "targets", "expected"),
    [
        (((_HALF, _HALF), (0, 1)), (1,), (1, 1)),
        (((1, 0), (0, 1)), (1,), (0, 1)),
        (((_HALF, _HALF), (_HALF, _HALF)), (0, 1), (1, 1)),
        (((0, 1, 0), (0, 0, 1), (0, 0, 1)), (2,), (1, 1, 1)),
        (((_HALF, _HALF, 0), (0, _HALF, _HALF), (0, 0, 1)), (2,), (1, 1, 1)),
        # Both absorbing classes solve the harmonic equations. Only the target has value one.
        (((1, 0, 0), (_HALF, 0, _HALF), (0, 0, 1)), (2,), (0, _HALF, 1)),
        # State 1 retries with probability 1/4. Either target counts even if it then leaves.
        (
            ((1, 0, 0, 0), (Fraction(1, 4),) * 4, (1, 0, 0, 0), (1, 0, 0, 0)),
            (2, 3),
            (0, Fraction(2, 3), 1, 1),
        ),
    ],
    ids=[
        "retry",
        "unreachable",
        "all-target",
        "chain",
        "lazy-chain",
        "minimal-solution",
        "multiple-targets",
    ],
)
def test_complete_hitting_profile(
    rows: tuple[tuple[int | Fraction, ...], ...],
    targets: tuple[int, ...],
    expected: tuple[int | Fraction, ...],
) -> None:
    matrix = rational_matrix_from_fractions(
        tuple(tuple(Fraction(x) for x in row) for row in rows)
    )
    result = compute_eventual_hitting_profile(matrix, targets)
    assert result.matrix == matrix and result.target_states == targets
    assert tuple(p.as_fraction() for p in result.hitting_probabilities) == tuple(
        map(Fraction, expected)
    )
    assert result.zero_states == tuple(i for i, p in enumerate(expected) if p == 0)
    assert result.proper_states == tuple(i for i, p in enumerate(expected) if 0 < p < 1)
    assert result.almost_sure_states == tuple(
        i for i, p in enumerate(expected) if p == 1
    )


def test_rejects_nonsquare_native_matrix() -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        compute_eventual_hitting_profile(
            rational_matrix_from_fractions(((Fraction(1),), (Fraction(1),))), (0,)
        )
    assert (
        exc.value.errors()[0]["type"]
        == "markov_chain.eventual_hitting.transition_matrix_not_square"
    )


def test_denominator_height_is_bounded_before_solving() -> None:
    q = 10**20_000 + 1
    matrix = (
        (Fraction(0), Fraction(1, q), Fraction(0), Fraction(q - 1, q)),
        (Fraction(0), Fraction(0), Fraction(1, q), Fraction(q - 1, q)),
        (Fraction(0), Fraction(0), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_eventual_hitting_profile(rational_matrix_from_fractions(matrix), (2,))
    assert (
        exc_info.value.errors()[0]["type"]
        == "markov_chain.eventual_hitting.result_height_exceeds_bound"
    )


def test_large_identity_chain_round_trips_above_generic_markov_limit() -> None:
    size = 256
    matrix = rational_matrix_from_fractions(
        [
            [Fraction(1) if row == column else Fraction(0) for column in range(size)]
            for row in range(size)
        ]
    )
    request = EventualHittingProfileRequest(matrix=matrix, target_states=(0,))
    result = compute_ehp_op(
        EventualHittingProfileRequest.model_validate_json(request.model_dump_json())
    )
    assert result.matrix == matrix
    assert result.zero_states == tuple(range(1, size))
    assert result.proper_states == () and result.almost_sure_states == (0,)
    assert [value.as_fraction() for value in result.hitting_probabilities] == [
        Fraction(int(state == 0)) for state in range(size)
    ]


def test_empty_native_matrix_is_rejected_before_backend() -> None:
    matrix = rational_matrix_from_fractions(())
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_eventual_hitting_profile(matrix, (0,))
    assert (
        exc_info.value.errors()[0]["type"]
        == "markov_chain.eventual_hitting.transition_matrix_dimension"
    )


def test_native_matrix_above_eventual_axis_limit_is_rejected_before_backend() -> None:
    from jacobian.math.probability.markov_chains.eventual_hitting.operations import (
        _admit_eventual_hitting,
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        _admit_eventual_hitting(
            tuple((Fraction(1),) for _ in range(4097)),
            (0,),
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "markov_chain.eventual_hitting.transition_matrix_dimension"
    )
