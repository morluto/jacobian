"""Matrix module-structure slice (#3727): invariant factors, similarity, centralizers."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import pytest

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.matrices.canonical_forms.operations import (
    centralizer_basis,
    decide_similarity,
    invariant_factor_profile,
)
from jacobian.math.matrices.values import RationalMatrix, rational_matrix_from_fractions


def _matrix(rows: tuple[tuple[int, ...], ...]) -> RationalMatrix:
    return rational_matrix_from_fractions([[Fraction(v) for v in row] for row in rows])


def _monic_to_poly(factor: Any) -> Any:
    from sympy import Poly, Symbol

    x = Symbol("x")
    poly = sum(
        Fraction(term.coefficient.num, term.coefficient.den) * x ** term.exponents[0]
        for term in factor.polynomial.terms
    )
    return Poly(poly, x)


def test_invariant_factors_divisibility_and_product() -> None:
    from sympy import QQ, Poly, Symbol

    matrix = _matrix(((2, 0), (0, 3)))
    profile = invariant_factor_profile(matrix)
    assert len(profile.invariant_factors) == 1
    assert profile.invariant_factors[-1].factor == profile.minimal_polynomial
    # Product of invariant factors equals the characteristic polynomial.
    x = Symbol("x")
    product = Poly(1, x, domain=QQ)
    for entry in profile.invariant_factors:
        product *= _monic_to_poly(entry.factor)
    char_poly = _monic_to_poly(profile.characteristic_polynomial)
    assert product.as_expr() == char_poly.as_expr()


def test_distinct_spectra_are_not_similar() -> None:
    left = _matrix(((2, 0), (0, 3)))
    jordan = _matrix(((2, 1), (0, 2)))
    assert decide_similarity(left, jordan).similar is False
    scalar = _matrix(((2, 0), (0, 2)))
    assert decide_similarity(left, scalar).similar is False


def test_centralizer_dimensions() -> None:
    # Distinct eigenvalues: polynomials in A, dimension 2.
    diagonal = _matrix(((2, 0), (0, 3)))
    result = centralizer_basis(diagonal)
    assert result.dimension == 2
    assert result.basis == (_matrix(((1, 0), (0, 1))), diagonal)
    # Scalar matrix: full M_2, dimension 4.
    assert centralizer_basis(_matrix(((2, 0), (0, 2)))).dimension == 4
    # Nontrivial Jordan block: dimension 2.
    assert centralizer_basis(_matrix(((2, 1), (0, 2)))).dimension == 2
    # Equal diagonal entries form a full matrix block, independently of the
    # distinct third eigenspace.
    assert centralizer_basis(_matrix(((2, 0, 0), (0, 2, 0), (0, 0, 3)))).dimension == 5


def test_centralizer_two_by_two_maximum_height_uses_i_a_basis() -> None:
    scalar = 10**255
    matrix = _matrix(((scalar, scalar - 1), (0, scalar)))
    result = centralizer_basis(matrix)

    assert result.dimension == 2
    assert len(result.basis) == 2
    assert result.basis[0] == _matrix(((1, 0), (0, 1)))
    assert result.basis[1] == matrix


@pytest.mark.parametrize("size", [3, 9, 16])
def test_jordan_centralizer_has_each_shift_once(size: int) -> None:
    def shift(power: int) -> RationalMatrix:
        return _matrix(
            tuple(tuple(int(j == i + power) for j in range(size)) for i in range(size))
        )

    result = centralizer_basis(shift(1))
    assert result.dimension == len(result.basis) == size
    assert set(result.basis) == {shift(power) for power in range(size)}


def test_centralizer_sixteen_by_sixteen_scalar_has_full_algebra_basis() -> None:
    size = 16
    scalar = 10**255
    matrix = _matrix(
        tuple(
            tuple(scalar if row == column else 0 for column in range(size))
            for row in range(size)
        )
    )
    result = centralizer_basis(matrix)

    assert result.dimension == size * size
    assert len(result.basis) == size * size
    # Every matrix commutes with a scalar. Check completeness directly.
    supports = set()
    for unit in result.basis:
        (entry,) = [
            (i, j, value.as_fraction())
            for i, row in enumerate(unit.entries)
            for j, value in enumerate(row)
            if value.num
        ]
        supports.add(entry)
    assert supports == {(i, j, Fraction(1)) for i in range(size) for j in range(size)}


def test_centralizer_general_maximum_height_is_admitted_before_flint() -> None:
    size = 16
    scalar = 10**255
    matrix = _matrix(
        tuple(
            tuple(
                scalar
                if row == column
                else scalar - row - 1
                if column == (row + 1) % size
                else 0
                for column in range(size)
            )
            for row in range(size)
        )
    )

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        centralizer_basis(matrix)
    assert exc_info.value.errors()[0]["type"] == "matrix.centralizer.work"


def _multiply(
    left: list[list[Fraction]], right: list[list[Fraction]]
) -> list[list[Fraction]]:
    size = len(left)
    return [
        [
            sum(
                (left[i][k] * right[k][j] for k in range(size)),
                Fraction(0),
            )
            for j in range(size)
        ]
        for i in range(size)
    ]


def test_similar_pair_exhibits_an_explicit_conjugation() -> None:
    """P^-1 A P = B for the swap permutation, matching the verdict."""
    left = [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(3)]]
    swap = [[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]]
    conjugated = _multiply(_multiply(swap, left), swap)
    assert conjugated == [[Fraction(3), Fraction(0)], [Fraction(0), Fraction(2)]]
    assert (
        decide_similarity(_matrix(((2, 0), (0, 3))), _matrix(((3, 0), (0, 2)))).similar
        is True
    )


def test_same_characteristic_polynomial_does_not_imply_similarity() -> None:
    """diag(2,2,3) and diag(J2(2),[3]) share charpoly but not minpoly."""
    diagonal = _matrix(((2, 0, 0), (0, 2, 0), (0, 0, 3)))
    defective = _matrix(((2, 1, 0), (0, 2, 0), (0, 0, 3)))
    assert decide_similarity(diagonal, defective).similar is False
    assert len(invariant_factor_profile(diagonal).invariant_factors) == 2
    assert len(invariant_factor_profile(defective).invariant_factors) == 1
