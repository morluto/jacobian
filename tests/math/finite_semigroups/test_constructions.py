"""Semigroup constructions slice (#3719)."""

from __future__ import annotations

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.finite_semigroups._models import FiniteSemigroup
from jacobian.math.finite_semigroups.operations import (
    adjoin_identity,
    adjoin_zero,
    karoubi_projection,
    opposite_semigroup,
    product_semigroup,
    rees_quotient,
)


def _z3() -> FiniteSemigroup:
    return FiniteSemigroup(
        elements=("0", "1", "2"),
        multiplication=(("0", "1", "2"), ("1", "2", "0"), ("2", "0", "1")),
    )


def test_opposite_is_involution() -> None:
    source = _z3()
    opposite = opposite_semigroup(source).opposite
    assert (
        opposite_semigroup(
            FiniteSemigroup(
                elements=opposite.elements, multiplication=opposite.multiplication
            )
        ).opposite
        == source
    )


def test_product_projections_replay() -> None:
    source = _z3()
    result = product_semigroup(source, source)
    assert len(result.product.elements) == 9
    left = dict(result.left_projection)
    right = dict(result.right_projection)
    assert {(left[x], right[x]) for x in result.product.elements} == {
        (a, b) for a in source.elements for b in source.elements
    }
    assert all("\u00d7" in x for x in result.product.elements)
    assert (left["1\u00d72"], right["1\u00d72"]) == ("1", "2")


def test_adjunctions_extend_and_embed() -> None:
    source = _z3()
    adjoined = adjoin_identity(source)
    zeroed = adjoin_zero(source)
    for extension in (adjoined, zeroed):
        assert len(extension.result.elements) == 4
        assert extension.embedding == (("0", "0"), ("1", "1"), ("2", "2"))
    one = adjoined.result.elements[-1]
    zero = zeroed.result.elements[-1]
    for x in adjoined.result.elements:
        assert (
            _multiply(adjoined.result, one, x)
            == _multiply(adjoined.result, x, one)
            == x
        )
    for x in zeroed.result.elements:
        assert (
            _multiply(zeroed.result, zero, x)
            == _multiply(zeroed.result, x, zero)
            == zero
        )


def test_rees_collapse_and_projection() -> None:
    source = _z3()
    result = rees_quotient(source, ("0", "1", "2"))
    assert len(result.quotient.elements) == 1
    assert all(target == result.quotient.elements[0] for _, target in result.projection)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        rees_quotient(source, ("1",))
    assert exc_info.value.errors()[0]["type"] == "finite_semigroup.not_two_sided_ideal"


def test_karoubi_envelope_of_group() -> None:
    result = karoubi_projection(_z3())
    assert result.objects == ("0",)
    assert len(result.category.morphisms) == 3
    assert result.category.objects == ("0",)


# ---------------------------------------------------------------------------
# Structural laws: involution and projection functoriality (Workstream C)
# ---------------------------------------------------------------------------


def _left_zero_band() -> FiniteSemigroup:
    """Two-element left-zero band: x * y = x (associative, noncommutative)."""
    return FiniteSemigroup(
        elements=("a", "b"),
        multiplication=(("a", "a"), ("b", "b")),
    )


def _right_zero_band() -> FiniteSemigroup:
    """Two-element right-zero band: x * y = y (associative, noncommutative)."""
    return FiniteSemigroup(
        elements=("a", "b"),
        multiplication=(("a", "b"), ("a", "b")),
    )


def _multiply(semigroup: FiniteSemigroup, left: str, right: str) -> str:
    index = {label: position for position, label in enumerate(semigroup.elements)}
    return semigroup.multiplication[index[left]][index[right]]


class TestInvolutionLaws:
    def test_opposite_transposes_and_involutes_noncommutative_band(self) -> None:
        source = _left_zero_band()
        opposite = opposite_semigroup(source).opposite
        assert opposite.elements == source.elements
        for i in range(2):
            for j in range(2):
                assert opposite.multiplication[i][j] == source.multiplication[j][i]
        # The band is noncommutative, so the opposite is genuinely different.
        assert opposite.multiplication != source.multiplication
        redoubled = opposite_semigroup(
            FiniteSemigroup(
                elements=opposite.elements, multiplication=opposite.multiplication
            )
        ).opposite
        assert redoubled == source

    def test_opposite_commutes_with_direct_product(self) -> None:
        left = _left_zero_band()
        right = _right_zero_band()
        opposite_of_product = opposite_semigroup(
            product_semigroup(left, right).product
        ).opposite
        product_of_opposites = product_semigroup(
            opposite_semigroup(left).opposite, opposite_semigroup(right).opposite
        ).product
        assert opposite_of_product == product_of_opposites


class TestProjectionFunctoriality:
    def test_product_projections_preserve_multiplication(self) -> None:
        left = _left_zero_band()
        right = _right_zero_band()
        result = product_semigroup(left, right)
        left_map = dict(result.left_projection)
        right_map = dict(result.right_projection)
        assert (left_map["a\u00d7b"], right_map["a\u00d7b"]) == ("a", "b")
        labels = result.product.elements
        for first in labels:
            for second in labels:
                product_cell = _multiply(result.product, first, second)
                assert left_map[product_cell] == _multiply(
                    left, left_map[first], left_map[second]
                )
                assert right_map[product_cell] == _multiply(
                    right, right_map[first], right_map[second]
                )

    def test_adjunction_embeddings_preserve_multiplication(self) -> None:
        source = _left_zero_band()
        for adjoined in (adjoin_identity(source), adjoin_zero(source)):
            embedding = dict(adjoined.embedding)
            assert embedding == {"a": "a", "b": "b"}
            for first in source.elements:
                for second in source.elements:
                    assert (
                        _multiply(adjoined.result, embedding[first], embedding[second])
                        == embedding[_multiply(source, first, second)]
                    )

    def test_rees_projection_preserves_multiplication(self) -> None:
        source = adjoin_zero(_left_zero_band()).result
        result = rees_quotient(source, ("0",))
        projection = dict(result.projection)
        assert projection == {"a": "a", "b": "b", "0": result.quotient.elements[-1]}
        for first in source.elements:
            for second in source.elements:
                assert projection[_multiply(source, first, second)] == _multiply(
                    result.quotient, projection[first], projection[second]
                )
