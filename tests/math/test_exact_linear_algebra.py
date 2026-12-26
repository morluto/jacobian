"""Independent checks for shared exact linear-algebra facts."""

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise, product

from sympy import Matrix

from jacobian.math._exact_linear_algebra import symmetric_inertia


def _characteristic_inertia(
    matrix: Sequence[Sequence[int | Fraction]],
) -> tuple[int, int, int]:
    """Oracle via exact characteristic roots, separate from congruence code."""

    # All roots are real by symmetry, so Descartes' rule is exact.
    # Count trailing zeros before discarding zero coefficients for sign changes.
    coefficients = Matrix(matrix).charpoly().all_coeffs()
    while coefficients[-1] == 0:
        coefficients.pop()
    zero = len(matrix) + 1 - len(coefficients)
    signs = [bool(c > 0) for c in coefficients if c]
    positive = sum(a != b for a, b in pairwise(signs))
    negative = len(matrix) - zero - positive
    return positive, negative, zero


def test_symmetric_inertia_matches_exact_root_oracle_for_small_integer_matrices() -> (
    None
):
    for dimension in range(1, 4):
        positions = tuple(
            (row, column)
            for row in range(dimension)
            for column in range(row, dimension)
        )
        for entries in product((-1, 0, 1), repeat=len(positions)):
            matrix = [[0] * dimension for _ in range(dimension)]
            for (row, column), value in zip(positions, entries, strict=True):
                matrix[row][column] = value
                matrix[column][row] = value
            assert symmetric_inertia(matrix) == _characteristic_inertia(matrix)


def test_symmetric_inertia_handles_rational_zero_diagonal_pivot() -> None:
    matrix = [
        [Fraction(0), Fraction(2, 3), Fraction(1, 5)],
        [Fraction(2, 3), Fraction(0), Fraction(-1, 7)],
        [Fraction(1, 5), Fraction(-1, 7), Fraction(0)],
    ]
    assert symmetric_inertia(matrix) == _characteristic_inertia(matrix)
