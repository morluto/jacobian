"""Independent evaluation on two-by-two rational matrices."""

from collections.abc import Mapping
from fractions import Fraction

from jacobian.math.free_algebras._models import FreeAlgebraPolynomial

type RationalMatrix = tuple[tuple[Fraction, ...], ...]


def matrix_add(left: RationalMatrix, right: RationalMatrix) -> RationalMatrix:
    return tuple(
        tuple(left[row][col] + right[row][col] for col in range(2)) for row in range(2)
    )


def matrix_multiply(left: RationalMatrix, right: RationalMatrix) -> RationalMatrix:
    return tuple(
        tuple(
            sum((left[row][k] * right[k][col] for k in range(2)), Fraction(0))
            for col in range(2)
        )
        for row in range(2)
    )


def evaluate(
    polynomial: FreeAlgebraPolynomial, matrices: Mapping[str, RationalMatrix]
) -> RationalMatrix:
    identity: RationalMatrix = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
    zero: RationalMatrix = ((Fraction(0), Fraction(0)), (Fraction(0), Fraction(0)))
    result = zero
    for term in polynomial.terms:
        value = identity
        for letter in term.word:
            value = matrix_multiply(value, matrices[letter])
        scaled = tuple(
            tuple(entry * term.coefficient.as_fraction() for entry in row)
            for row in value
        )
        result = matrix_add(result, scaled)
    return result
