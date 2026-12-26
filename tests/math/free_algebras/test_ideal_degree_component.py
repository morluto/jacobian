"""Exact degree components for homogeneous two-sided free-algebra ideals."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
import sympy
from tests.math.free_algebras._polynomials import polynomial as _poly
from tests.math.free_algebras._polynomials import two_sided_ideal as _ideal

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.free_algebras._models import (
    FreeAlgebraIdeal,
)
from jacobian.math.free_algebras.operations import ideal_degree_component


def test_commutator_ideal_degree_three_matches_independent_context_span() -> None:
    alphabet = ("y", "x")
    relation = _poly(alphabet, {("x", "y"): 1, ("y", "x"): -1})
    ideal = _ideal(alphabet, (relation,))
    result = ideal_degree_component(ideal, 3)

    words = tuple(product(alphabet, repeat=3))
    # Left and right multiplication of xy - yx by each generator.
    rows = [
        [int(word == tuple(positive)) - int(word == tuple(negative)) for word in words]
        for positive, negative in (
            ("xxy", "xyx"),
            ("yxy", "yyx"),
            ("xyx", "yxx"),
            ("xyy", "yxy"),
        )
    ]
    reduced = sympy.Matrix(rows).rref()[0]
    assert result.ideal == ideal
    assert result.degree == 3
    assert result.ambient_dimension == 8
    assert result.ideal_dimension == 4
    assert result.component_basis == tuple(
        _poly(
            alphabet,
            {
                word: Fraction(entry)
                for word, entry in zip(words, row, strict=True)
                if entry
            },
        )
        for row in reduced.tolist()
    )
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_degree_component_covers_degree_zero_and_empty_alphabet() -> None:
    empty = _poly((), {})
    ideal = _ideal((), (empty,))

    degree_zero = ideal_degree_component(ideal, 0)
    degree_one = ideal_degree_component(ideal, 1)

    assert degree_zero.ambient_dimension == 1
    assert degree_zero.component_basis == ()
    assert degree_one.ambient_dimension == 0
    assert degree_one.component_basis == ()


def test_generators_of_different_degrees_contribute_distinct_context_families() -> None:
    alphabet = ("x", "y")
    ideal = _ideal(
        alphabet,
        (
            _poly(alphabet, {("x",): 1}),
            _poly(alphabet, {("x", "y"): 1, ("y", "x"): -1}),
        ),
    )

    result = ideal_degree_component(ideal, 2)

    assert result.ideal_dimension == 3
    assert {
        term.word for polynomial in result.component_basis for term in polynomial.terms
    } == {("x", "x"), ("x", "y"), ("y", "x")}


def test_repeated_large_denominators_are_canonicalized_before_growth_admission() -> (
    None
):
    alphabet = ("x", "y")
    denominator = 10**63
    generator = _poly(
        alphabet,
        {("x",): Fraction(1, denominator), ("y",): Fraction(1, denominator)},
    )

    result = ideal_degree_component(_ideal(alphabet, (generator,)), 1)

    assert result.ideal_dimension == 1
    assert {
        term.word: term.coefficient.as_fraction()
        for term in result.component_basis[0].terms
    } == {("y",): Fraction(1), ("x",): Fraction(1)}


def test_degree_component_rejects_nonsided_and_nonhomogeneous_inputs() -> None:
    alphabet = ("x", "y")
    relation = _poly(alphabet, {("x", "y"): 1, ("y",): -1})
    with pytest.raises(OperationDomainValidationError) as exc_info:
        ideal_degree_component(
            FreeAlgebraIdeal(alphabet=alphabet, generators=(), side="left"), 1
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "free_algebra.component_requires_two_sided"
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        ideal_degree_component(_ideal(alphabet, (relation,)), 2)
    assert exc_info.value.errors()[0]["type"] == "free_algebra.component_homogeneity"


def test_degree_component_rejects_oversized_ambient_word_axis_before_expansion() -> (
    None
):
    alphabet = ("x", "y")
    relation = _poly(alphabet, {("x",): 1})
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        ideal_degree_component(_ideal(alphabet, (relation,)), 8)
    assert exc_info.value.errors()[0]["type"] == "free_algebra.component_word_axis"


def test_degree_component_admits_source_and_result_cells_together() -> None:
    alphabet = ("😀" * 64, "😁" * 64)
    generator = _poly(
        alphabet,
        dict.fromkeys(product(alphabet, repeat=4), 1),
    )
    ideal = _ideal(alphabet, (generator,) * 32)

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        ideal_degree_component(ideal, 4)

    assert exc_info.value.errors()[0]["type"] == "free_algebra.component_cells"
