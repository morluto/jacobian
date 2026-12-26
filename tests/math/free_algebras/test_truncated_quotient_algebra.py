"""Exact finite algebra values for degree-truncated free-algebra quotients."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest
from tests.math.free_algebras._polynomials import coefficient_map as _coordinates
from tests.math.free_algebras._polynomials import polynomial as _polynomial
from tests.math.free_algebras._polynomials import two_sided_ideal as _ideal

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.free_algebras import (
    TruncatedFreeAlgebraQuotient,
    operations,
    truncated_quotient_algebra,
)


def test_commutator_quotient_is_a_truncated_commutative_polynomial_algebra() -> None:
    alphabet = ("x", "y")
    relation = _polynomial(alphabet, {("x", "y"): 1, ("y", "x"): -1})
    algebra = truncated_quotient_algebra(_ideal(alphabet, (relation,)), 3)

    expected_basis = tuple(
        ("x",) * x_degree + ("y",) * (degree - x_degree)
        for degree in range(4)
        for x_degree in range(degree, -1, -1)
    )
    assert algebra.basis_words == expected_basis
    assert algebra.unit == _polynomial(alphabet, {(): 1})

    # The full table fixes both unit actions and every iterated product.
    zero = _polynomial(alphabet, {})
    for left, row in zip(expected_basis, algebra.multiplication, strict=True):
        for right, cell in zip(expected_basis, row, strict=True):
            word = tuple(sorted(left + right))
            assert cell == (zero if len(word) > 3 else _polynomial(alphabet, {word: 1}))

    restored = type(algebra).model_validate_json(algebra.model_dump_json())
    assert restored == algebra


def test_rational_relation_coefficients_survive_in_the_table() -> None:
    alphabet = ("x", "y")
    relation = _polynomial(
        alphabet,
        {("y", "x"): 1, ("x", "y"): Fraction(-1, 2)},
    )
    algebra = truncated_quotient_algebra(_ideal(alphabet, (relation,)), 2)
    positions = {word: index for index, word in enumerate(algebra.basis_words)}

    product = algebra.multiplication[positions[("y",)]][positions[("x",)]]
    assert _coordinates(product) == {("x", "y"): Fraction(1, 2)}


def test_free_and_zero_quotients_keep_the_correct_unit_and_cutoff() -> None:
    free = truncated_quotient_algebra(_ideal(("x",), ()), 2)
    positions = {word: index for index, word in enumerate(free.basis_words)}
    assert free.basis_words == ((), ("x",), ("x", "x"))
    assert _coordinates(free.multiplication[positions[("x",)]][positions[("x",)]]) == {
        ("x", "x"): Fraction(1)
    }
    assert not free.multiplication[positions[("x", "x")]][positions[("x",)]].terms

    zero = truncated_quotient_algebra(
        _ideal(("x",), (_polynomial(("x",), {(): 1}),)), 2
    )
    assert zero.basis_words == ()
    assert zero.multiplication == ()
    assert not zero.unit.terms


def test_decoded_carrier_shape_is_not_a_semantic_certificate() -> None:
    alphabet = ("x",)
    relation = _polynomial(alphabet, {("x",): 1})
    algebra = truncated_quotient_algebra(_ideal(alphabet, (relation,)), 1)
    assert algebra.basis_words == ((),)

    # JSON carries the source relation and completed presentation, but wire
    # validation deliberately checks shape rather than replaying completion or
    # multiplication. A consumer supplied such a value must check any table
    # relation on which its own result depends.
    forged = algebra.model_dump(mode="json")
    forged["basis_words"] = [[], ["x"]]
    zero = {"alphabet": ["x"], "terms": []}
    forged["multiplication"] = [[zero, zero], [zero, zero]]
    decoded = TruncatedFreeAlgebraQuotient.model_validate_json(json.dumps(forged))
    assert decoded.basis_words == ((), ("x",))
    assert decoded.multiplication[0][0].terms == ()
    assert decoded.unit.terms[0].word == ()


def test_nonhomogeneous_ideal_is_rejected() -> None:
    alphabet = ("x",)
    nonhomogeneous = _polynomial(alphabet, {(): 1, ("x",): 1})
    with pytest.raises(OperationDomainValidationError) as exc_info:
        truncated_quotient_algebra(_ideal(alphabet, (nonhomogeneous,)), 2)
    assert (
        exc_info.value.errors()[0]["type"]
        == "free_algebra.gs_requires_homogeneous_generators"
    )


@pytest.fixture
def block_table(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_table(*args: object, **kwargs: object) -> None:
        raise AssertionError("table construction began before admission")

    monkeypatch.setattr(operations, "_truncated_multiplication_table", no_table)


@pytest.mark.usefixtures("block_table")
def test_output_cell_bound_precedes_multiplication_table_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_encoding(*args: object, **kwargs: object) -> None:
        raise AssertionError("output encoded before admission")

    monkeypatch.setattr(operations, "_encode", no_encoding)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        truncated_quotient_algebra(_ideal(("x",), ()), 32)
    assert exc_info.value.errors()[0]["type"] == (
        "free_algebra.truncated_quotient_output_cells"
    )


@pytest.mark.usefixtures("block_table")
def test_table_term_bound_precedes_multiplication_table_construction() -> None:
    monomial = _polynomial(("x", "y"), {("x", "x", "x"): 1})
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        truncated_quotient_algebra(_ideal(("x", "y"), (monomial,)), 6)
    assert exc_info.value.errors()[0]["type"] == (
        "free_algebra.truncated_quotient_table_terms"
    )


@pytest.mark.usefixtures("block_table")
@pytest.mark.parametrize(
    ("leading", "tail"),
    [(1, -(10**16)), (Fraction(1, 10**8), -(10**8))],
    ids=["large-tail", "large-ratio"],
)
def test_chained_reduction_growth_precedes_table(
    leading: int | Fraction, tail: int
) -> None:
    alphabet = ("x", "y")
    relation = _polynomial(alphabet, {("y", "x"): leading, ("x", "y"): tail})
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        truncated_quotient_algebra(_ideal(alphabet, (relation,)), 4)
    assert (
        exc_info.value.errors()[0]["type"]
        == "free_algebra.gs_coefficient_growth_budget"
    )


def test_admitted_reducer_ratio_still_builds_the_table() -> None:
    alphabet = ("x", "y")
    # A ratio of 4 per crossing stays inside the coefficient envelope, so the
    # strengthened admission must not reject it.
    relation = _polynomial(
        alphabet,
        {("y", "x"): Fraction(1, 2), ("x", "y"): -2},
    )
    algebra = truncated_quotient_algebra(_ideal(alphabet, (relation,)), 3)
    positions = {word: index for index, word in enumerate(algebra.basis_words)}

    product = algebra.multiplication[positions[("y",)]][positions[("x",)]]
    assert _coordinates(product) == {("x", "y"): Fraction(4)}
    twice = algebra.multiplication[positions[("y",)]][positions[("x", "x")]]
    assert _coordinates(twice) == {("x", "x", "y"): Fraction(16)}
