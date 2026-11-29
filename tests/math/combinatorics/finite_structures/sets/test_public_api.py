"""Public API and publication contract for finite integer sets."""

from decimal import Decimal
from fractions import Fraction
from itertools import product

import pytest

from jacobian._exact import MAX_CANONICAL_INTEGER_DIGITS
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.finite_structures import sets
from jacobian.math.combinatorics.finite_structures.sets._tools import TOOLS


def test_exact_public_api_symbols() -> None:
    expected = (
        "FiniteIntegerSet",
        "FiniteSetCoverageResult",
        "are_disjoint",
        "cardinality",
        "exact_cover",
        "intersection_cardinality",
        "is_proper_subset",
        "is_subset",
        "set_difference",
        "set_intersection",
        "set_symmetric_difference",
        "set_union",
        "union_cardinality",
    )

    # The module's declared __all__ is the source of truth: every
    # advertised name must stay exported, but adding one is allowed.
    assert set(expected) <= set(sets.__all__)
    assert len(sets.__all__) == len(set(sets.__all__))
    # The subset assertion above cannot see a newly added name, so the
    # private-name rule is checked over the complete __all__.
    assert all(not name.startswith("_") for name in sets.__all__)
    assert all(hasattr(sets, name) for name in sets.__all__)


def test_all_eleven_finite_set_operations_are_published() -> None:
    assert len(TOOLS) == 11
    assert len({operation.operation_id for operation in TOOLS}) == 11


def test_finite_set_algebra_for_every_pair_of_three_element_subsets() -> None:
    universe = (-5, 0, 2)

    def ordered(mask: int) -> tuple[int, ...]:
        return tuple(item for bit, item in enumerate(universe) if mask & (1 << bit))

    subsets = [sets.FiniteIntegerSet(elements=ordered(mask)[::-1]) for mask in range(8)]

    for a, left in enumerate(subsets):
        for b, right in enumerate(subsets):
            union = sets.set_union(left, right)
            assert union.elements == ordered(a | b)
            assert sets.cardinality(union) == (a | b).bit_count()
            assert sets.set_intersection(left, right).elements == ordered(a & b)
            assert sets.set_difference(left, right).elements == ordered(a & ~b)
            assert sets.set_symmetric_difference(left, right).elements == ordered(a ^ b)
            assert sets.is_subset(left, right) == (a & b == a)
            assert sets.is_proper_subset(left, right) == (a != b and a & b == a)
            assert sets.are_disjoint(left, right) == (a & b == 0)
            assert sets.intersection_cardinality(left, right) == (a & b).bit_count()
            assert sets.union_cardinality(left, right) == (a | b).bit_count()


def test_exact_cover_diagnostics_follow_each_values_multiplicity() -> None:
    scope = sets.FiniteIntegerSet(elements=(2, -1))
    for length in range(5):
        for values in product((-1, 0, 2), repeat=length):
            result = sets.exact_cover(scope, values)
            assert result.holds == (sorted(values) == [-1, 2])
            assert result.missing == tuple(v for v in (-1, 2) if v not in values)
            assert result.duplicates == tuple(
                v for v in (-1, 0, 2) if values.count(v) > 1
            )
            assert result.outside == ((0,) if 0 in values else ())


@pytest.mark.parametrize("sign", [-1, 1])
def test_finite_set_scalar_digit_limit_is_inclusive_for_both_signs(sign: int) -> None:
    limit = 10**MAX_CANONICAL_INTEGER_DIGITS
    element = sign * (limit - 1)
    scope = sets.FiniteIntegerSet(elements=(element,))
    assert sets.exact_cover(scope, (element,)).holds
    assert sets.set_union(sets.FiniteIntegerSet(elements=()), scope).elements == (
        element,
    )

    with pytest.raises(OperationDomainValidationError) as caught:
        sets.exact_cover(scope, (sign * limit,) * 2)
    assert caught.value.errors()[0]["loc"] == ("values",)
    assert caught.value.errors()[0]["type"] == "finite_set.integer_digit_bound"


@pytest.mark.parametrize("sign", [-1, 1])
def test_aggregate_budget_counts_signless_digits_with_multiplicity(sign: int) -> None:
    element = sign * 10**99
    scope = sets.FiniteIntegerSet(elements=(element,))
    values = (element,) * 100_000
    result = sets.exact_cover(scope, values)
    assert result.duplicates == (element,)
    assert result.missing == result.outside == ()

    with pytest.raises(OperationDomainValidationError) as caught:
        sets.exact_cover(scope, (10 * element, *values[1:]))
    assert caught.value.errors()[0]["loc"] == ("values",)
    assert caught.value.errors()[0]["type"] == "finite_set.aggregate_digit_bound"


@pytest.mark.parametrize("noninteger", [True, 1.0, Decimal(1), Fraction(1, 1)])
def test_equal_nonintegers_cannot_cover_an_integer(noninteger: object) -> None:
    with pytest.raises(OperationDomainValidationError) as caught:
        sets.exact_cover(sets.FiniteIntegerSet(elements=(1,)), (noninteger,))  # type: ignore[arg-type]
    assert caught.value.errors()[0]["loc"] == ("values", 0)
    assert caught.value.errors()[0]["type"] == "finite_set.integer_type"


def test_exact_cover_uses_the_native_integer_value_before_counting() -> None:
    class TaggedInteger(int):
        def __hash__(self) -> int:
            return 17

    scope = sets.FiniteIntegerSet(elements=(1,))
    assert sets.exact_cover(scope, (TaggedInteger(1),)) == sets.exact_cover(scope, (1,))
