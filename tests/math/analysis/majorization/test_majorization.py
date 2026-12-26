"""Tests for majorization and matrix mixing operations."""

from fractions import Fraction
from typing import Literal

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.analysis.majorization._models import (
    BirkhoffDecompositionRequest,
    DoublyStochasticCheckRequest,
    MajorizationCheckRequest,
    RationalVector,
    SchurHornCheckRequest,
    TTransformSequenceRequest,
    WeakMajorizationCheckRequest,
)
from jacobian.math.analysis.majorization._tools import (
    _birkhoff_decomposition,
    _doubly_stochastic_check,
    _majorization_check,
    _schur_horn_check,
    _t_transform_sequence,
    _weak_majorization_check,
)
from jacobian.math.analysis.majorization.operations import weak_majorization_check
from jacobian.math.matrices.values import RationalMatrix, rational_matrix_from_fractions


def cr(n: int, d: int = 1) -> CanonicalRational:
    return CanonicalRational(num=n, den=d)


def rv(*values: int) -> RationalVector:
    return RationalVector(
        labels=tuple("abc"[: len(values)]), values=tuple(map(cr, values))
    )


@pytest.mark.parametrize(
    ("x", "y", "slacks", "equal_sum", "failure"),
    [
        ((3, 1), (2, 2), (1,), True, None),
        ((3, 1), (3, 2), (0,), False, None),
        ((2, 2), (3, 1), (-1,), True, 1),
        ((5, 3), (5, 3), (0,), True, None),
        ((0, 4, 2), (2, 2, 2), (2, 2), True, None),
        ((2, 5, 2), (4, 1, 4), (1, -1), True, 2),
    ],
)
def test_majorization_prefixes(
    x: tuple[int, ...],
    y: tuple[int, ...],
    slacks: tuple[int, ...],
    equal_sum: bool,
    failure: int | None,
) -> None:
    result = _majorization_check(MajorizationCheckRequest(x=rv(*x), y=rv(*y)))
    assert result.majorizes is (equal_sum and failure is None)
    assert result.total_sum_match is equal_sum
    assert result.first_failed_prefix == failure
    assert result.prefix_slacks == tuple(map(cr, slacks))


class TestWeakMajorization:
    def test_native_rejects_invalid_direction_with_typed_error(self) -> None:
        vector = rv(1)

        with pytest.raises(OperationDomainValidationError) as error:
            weak_majorization_check(vector, vector, "invalid")  # type: ignore[arg-type]

        assert error.value.errors()[0]["type"] == "majorization.direction"

    @pytest.mark.parametrize(
        ("x", "y", "direction", "slacks", "failure"),
        [
            ((4, 1), (2, 2), "sub", (2, 1), None),
            ((1, 1), (3, 0), "sub", (-2, -1), 1),
            ((1, 3), (2, 2), "super", (1, 0), None),
            ((5, 1), (2, 2), "super", (1, -2), 2),
        ],
    )
    def test_weak_prefixes(
        self,
        x: tuple[int, ...],
        y: tuple[int, ...],
        direction: Literal["sub", "super"],
        slacks: tuple[int, ...],
        failure: int | None,
    ) -> None:
        result = _weak_majorization_check(
            WeakMajorizationCheckRequest(x=rv(*x), y=rv(*y), direction=direction)
        )
        assert result.holds is (failure is None)
        assert result.first_failed_prefix == failure
        assert result.prefix_slack == tuple(map(cr, slacks))


@pytest.mark.parametrize(
    ("rows", "bad_row", "bad_col", "negative"),
    [
        (((1, 0), (0, 1)), None, None, None),
        (((2, 0), (0, 1)), 0, 0, None),
        (((1, 0), (1, 0)), None, 0, None),
        (((-1, 2), (2, -1)), None, None, (0, 0)),
    ],
)
def test_stochastic_diagnostics(
    rows: tuple[tuple[int, ...], ...],
    bad_row: int | None,
    bad_col: int | None,
    negative: tuple[int, int] | None,
) -> None:
    matrix = rational_matrix_from_fractions(
        tuple(tuple(map(Fraction, row)) for row in rows)
    )
    result = _doubly_stochastic_check(DoublyStochasticCheckRequest(matrix=matrix))
    assert result.is_doubly_stochastic is (
        bad_row is None and bad_col is None and negative is None
    )
    assert result.first_bad_row == bad_row
    assert result.first_bad_col == bad_col
    assert result.first_negative_entry == negative


class TestBirkhoff:
    def test_permutation_matrix(self) -> None:
        """A permutation matrix decomposes into one term."""
        result = _birkhoff_decomposition(
            BirkhoffDecompositionRequest(
                matrix=RationalMatrix(
                    entries=(
                        (cr(0, 1), cr(1, 1)),
                        (cr(1, 1), cr(0, 1)),
                    ),
                )
            )
        )
        assert len(result.terms) == 1
        assert result.terms[0].permutation == (1, 0)
        assert result.terms[0].weight.as_fraction() == 1

    def test_average_matrix(self) -> None:
        """The 2x2 averaging matrix decomposes into 2 terms of weight 1/2."""
        result = _birkhoff_decomposition(
            BirkhoffDecompositionRequest(
                matrix=RationalMatrix(
                    entries=(
                        (cr(1, 2), cr(1, 2)),
                        (cr(1, 2), cr(1, 2)),
                    ),
                )
            )
        )
        assert len(result.terms) == 2
        assert {t.permutation for t in result.terms} == {(0, 1), (1, 0)}
        assert all(t.weight == cr(1, 2) for t in result.terms)

    def test_non_doubly_stochastic_input_is_rejected_by_operation(self) -> None:
        request = BirkhoffDecompositionRequest(
            matrix=RationalMatrix(
                entries=(
                    (cr(-1), cr(2)),
                    (cr(2), cr(-1)),
                ),
            )
        )

        with pytest.raises(OperationDomainValidationError) as caught:
            _birkhoff_decomposition(request)

        assert caught.value.errors() == (
            {
                "loc": ("matrix", "entries", 0, 0),
                "type": "majorization.birkhoff_negative_entry",
                "msg": "Birkhoff decomposition requires a non-negative matrix",
            },
        )


@pytest.mark.parametrize(
    ("spectrum", "diagonal", "slack", "equal_sum"),
    [
        ((2, -1), (1, 0), 1, True),
        ((1, 1), (2, 0), -1, True),
        ((3, 1), (2, 1), 1, False),
    ],
)
def test_schur_horn(
    spectrum: tuple[int, ...], diagonal: tuple[int, ...], slack: int, equal_sum: bool
) -> None:
    result = _schur_horn_check(
        SchurHornCheckRequest(
            eigenvalues=tuple(map(cr, spectrum)), diagonal=tuple(map(cr, diagonal))
        )
    )
    assert result.feasible is (equal_sum and slack >= 0)
    assert result.total_sum_match is equal_sum
    assert result.prefix_slack == (cr(slack),)


class TestTTransform:
    def test_majorizes_t_transform(self) -> None:
        """When x majorizes y, compute the T-transform sequence."""
        result = _t_transform_sequence(
            TTransformSequenceRequest(
                x=rv(4, 0),
                y=rv(2, 2),
            )
        )
        assert result.majorizes is True
        assert [
            (step.i_label, step.j_label, step.lam.as_fraction())
            for step in result.steps
        ] == [("a", "b", Fraction(1, 2))]
        assert result.final_permutation == ()
        assert tuple(
            tuple(value.as_fraction() for value in vector)
            for vector in result.intermediate_vectors
        ) == ((Fraction(4), Fraction(0)), (Fraction(2), Fraction(2)))
        assert result.composed_matrix is not None
        assert tuple(
            tuple(value.as_fraction() for value in row)
            for row in result.composed_matrix.entries
        ) == (
            (Fraction(1, 2), Fraction(1, 2)),
            (Fraction(1, 2), Fraction(1, 2)),
        )

    def test_permutation_equivalent_vectors_return_an_exact_witness(self) -> None:
        """A label permutation needs no averaging, but must still replay to y."""

        result = _t_transform_sequence(
            TTransformSequenceRequest(
                x=rv(0, 1, 2),
                y=rv(1, 2, 0),
            )
        )

        assert result.majorizes is True
        assert result.steps == ()
        assert result.final_permutation == (1, 2, 0)
        assert tuple(
            item.as_fraction() for item in result.intermediate_vectors[-1]
        ) == (Fraction(1), Fraction(2), Fraction(0))
        assert result.composed_matrix is not None
        matrix = [
            [entry.as_fraction() for entry in row]
            for row in result.composed_matrix.entries
        ]
        image = [sum(row[index] * index for index in range(3)) for row in matrix]
        assert image == [Fraction(1), Fraction(2), Fraction(0)]

    def test_not_majorizes(self) -> None:
        """When x does not majorize y, return empty result."""
        result = _t_transform_sequence(
            TTransformSequenceRequest(
                x=rv(1, 1),
                y=rv(3, 0),
            )
        )
        assert result.majorizes is False
        assert len(result.steps) == 0
