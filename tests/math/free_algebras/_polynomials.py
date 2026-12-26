"""Exact sparse examples in the declared generator order."""

from collections.abc import Mapping
from fractions import Fraction
from itertools import islice, product

from jacobian._exact import CanonicalRational
from jacobian.math.free_algebras._models import (
    FreeAlgebraIdeal,
    FreeAlgebraPolynomial,
    FreeAlgebraTerm,
)


def term(coefficient: int | Fraction, word: tuple[str, ...]) -> FreeAlgebraTerm:
    return FreeAlgebraTerm(
        coefficient=CanonicalRational.from_fraction(Fraction(coefficient)),
        word=word,
    )


def polynomial(
    alphabet: tuple[str, ...], coefficients: Mapping[tuple[str, ...], int | Fraction]
) -> FreeAlgebraPolynomial:
    ranks = {letter: i for i, letter in enumerate(alphabet)}
    ordered = sorted(
        coefficients.items(),
        key=lambda item: (len(item[0]), tuple(ranks[c] for c in item[0])),
        reverse=True,
    )
    return FreeAlgebraPolynomial(
        alphabet=alphabet,
        terms=tuple(term(value, word) for word, value in ordered if value != 0),
    )


def coefficient_map(
    value: FreeAlgebraPolynomial,
) -> dict[tuple[str, ...], Fraction]:
    return {term.word: term.coefficient.as_fraction() for term in value.terms}


def distinct_words(
    alphabet: tuple[str, ...], count: int, *, min_length: int = 0
) -> tuple[tuple[str, ...], ...]:
    words = (
        word
        for length in range(min_length, min_length + count)
        for word in product(alphabet, repeat=length)
    )
    return tuple(islice(words, count))


def two_sided_ideal(
    alphabet: tuple[str, ...], generators: tuple[FreeAlgebraPolynomial, ...]
) -> FreeAlgebraIdeal:
    return FreeAlgebraIdeal(alphabet=alphabet, generators=generators, side="two-sided")
