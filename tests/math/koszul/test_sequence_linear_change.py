"""Exact chain isomorphisms induced by rational Koszul sequence changes."""

from fractions import Fraction

import pytest
from tests.math.koszul._examples import (
    apply_sparse,
    q,
    scalar_complex,
)

import jacobian.math.koszul.module_operations as operations
from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.koszul.module_models import (
    ModuleChainMapMatrix,
    ModuleDifferential,
)
from jacobian.math.koszul.module_operations import (
    module_koszul_sequence_linear_change,
)


def _dense(matrix: ModuleChainMapMatrix | ModuleDifferential) -> list[list[Fraction]]:
    rows: list[list[Fraction]] = [
        [Fraction(0) for _ in range(matrix.column_count)]
        for _ in range(matrix.row_count)
    ]
    for row, column, coefficient in matrix.entries:
        rows[row][column] = Fraction(coefficient.num, coefficient.den)
    return rows


def test_shear_constructs_exact_target_and_inverse_exterior_chain_maps() -> None:
    source = scalar_complex(((q(1),), (q(0),)))
    change = ((q(Fraction(1, 2)), q(1)), (q(0), q(1)))
    result = module_koszul_sequence_linear_change(source, change)

    assert result.change_matrix == change
    assert result.target_complex.sequence == ((q(Fraction(1, 2)),), (q(0),))
    assert _dense(result.source_to_target[1]) == [
        [Fraction(2), Fraction(0)],
        [Fraction(-2), Fraction(1)],
    ]
    assert _dense(result.source_to_target[2]) == [[Fraction(2)]]
    assert _dense(result.target_to_source[1]) == [
        [Fraction(1, 2), Fraction(0)],
        [Fraction(1), Fraction(1)],
    ]

    # Independently replay both chain-square identities on every basis vector.
    for from_complex, to_complex, maps in (
        (result.source_complex, result.target_complex, result.source_to_target),
        (result.target_complex, result.source_complex, result.target_to_source),
    ):
        for degree, differential in enumerate(from_complex.differentials, start=1):
            target_differential = to_complex.differentials[degree - 1]
            for column in range(differential.column_count):
                basis = {column: Fraction(1)}
                assert apply_sparse(
                    maps[degree - 1], apply_sparse(differential, basis)
                ) == apply_sparse(
                    target_differential, apply_sparse(maps[degree], basis)
                )

    # In each degree, the maps compose to the identity in both directions.
    for _degree, (forward, backward) in enumerate(
        zip(result.source_to_target, result.target_to_source, strict=True)
    ):
        for column in range(forward.column_count):
            basis = {column: Fraction(1)}
            assert apply_sparse(backward, apply_sparse(forward, basis)) == basis
        for column in range(backward.column_count):
            basis = {column: Fraction(1)}
            assert apply_sparse(forward, apply_sparse(backward, basis)) == basis


def test_singular_change_is_rejected() -> None:
    source = scalar_complex(((q(1),), (q(0),)))
    with pytest.raises(OperationDomainValidationError) as caught:
        module_koszul_sequence_linear_change(source, ((q(1), q(2)), (q(2), q(4))))
    assert caught.value.errors()[0]["type"] == "koszul.module.sequence_change_singular"


def test_row_pivoting_preserves_the_top_exterior_sign() -> None:
    source = scalar_complex(((q(1),), (q(0),)))
    result = module_koszul_sequence_linear_change(source, ((q(0), q(1)), (q(1), q(0))))
    assert result.target_complex.sequence == ((q(0),), (q(1),))
    assert _dense(result.source_to_target[2]) == [[Fraction(-1)]]


def test_empty_sequence_uses_the_empty_matrix_as_its_identity_change() -> None:
    source = scalar_complex(())
    result = module_koszul_sequence_linear_change(source, ())
    assert result.target_complex.sequence == ()
    assert result.source_to_target == result.target_to_source
    assert _dense(result.source_to_target[0]) == [[Fraction(1)]]


def test_maximum_sequence_length_accepts_the_identity_change() -> None:
    source = scalar_complex(tuple((q(0),) for _ in range(6)))
    identity = tuple(
        tuple(q(int(row == column)) for column in range(6)) for row in range(6)
    )
    result = module_koszul_sequence_linear_change(source, identity)
    assert tuple(len(degree_map.entries) for degree_map in result.source_to_target) == (
        1,
        6,
        15,
        20,
        15,
        6,
        1,
    )
    assert result.target_complex.sequence == source.sequence


def test_large_denominator_is_admitted_without_decimal_string_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = scalar_complex(((q(1),),))
    huge_denominator = 10**5000 + 1
    change = ((CanonicalRational(num=1, den=huge_denominator),),)

    def fail_if_inverted(_matrix: tuple[tuple[Fraction, ...], ...]) -> None:
        raise AssertionError("oversized coefficient reached matrix inversion")

    monkeypatch.setattr(operations, "_inverse_matrix", fail_if_inverted)
    with pytest.raises(OperationResourceAdmissionError):
        module_koszul_sequence_linear_change(source, change)


def test_large_integral_change_is_not_miscounted_as_denominator_growth() -> None:
    source = scalar_complex(((q(1),),))
    large_integer = 10**3000 + 7
    result = module_koszul_sequence_linear_change(
        source, ((CanonicalRational(num=large_integer, den=1),),)
    )

    assert result.target_complex.sequence == (
        (CanonicalRational(num=large_integer, den=1),),
    )
    assert result.source_to_target[1].entries[0][2] == CanonicalRational(
        num=1, den=large_integer
    )
    assert result.target_to_source[1].entries[0][2] == CanonicalRational(
        num=large_integer, den=1
    )


def test_resource_bound_is_checked_before_matrix_inversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = scalar_complex(((q(1),), (q(0),)))

    def fail_if_inverted(_matrix: tuple[tuple[Fraction, ...], ...]) -> None:
        raise AssertionError("matrix inversion ran before transform admission")

    monkeypatch.setattr(operations, "MAX_KOSZUL_SEQUENCE_LINEAR_CHANGE_WORK", 0)
    monkeypatch.setattr(operations, "_inverse_matrix", fail_if_inverted)
    with pytest.raises(OperationResourceAdmissionError):
        module_koszul_sequence_linear_change(source, ((q(1), q(1)), (q(0), q(1))))
