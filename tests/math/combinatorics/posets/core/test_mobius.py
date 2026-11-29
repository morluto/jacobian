"""Independent defining-invariant tests for the finite-poset Möbius function."""

from itertools import pairwise

import pytest

from jacobian.math.combinatorics.posets.core._models import (
    FinitePosetRequest,
    MobiusScope,
    PosetInterval,
    PresentationPair,
    RelationInterpretation,
)
from jacobian.math.combinatorics.posets.core.operations import (
    materialize_finite_poset,
    mobius_function,
)


def test_chain_mobius_values_match_the_interval_formula() -> None:
    elements = ("a", "b", "c", "d", "e")
    request = FinitePosetRequest(
        elements=elements,
        relation=tuple(
            PresentationPair(lower=lower, upper=upper)
            for lower, upper in pairwise(elements)
        ),
        interpretation=RelationInterpretation.COVER_EDGES,
    )
    poset = materialize_finite_poset(
        request.elements,
        request.relation,
        request.interpretation,
        request.reflexive_pairs,
    )

    result = mobius_function(poset, MobiusScope.COMPLETE_MATRIX, ())

    values = {(row.lower, row.upper): row.value for row in result.values}
    expected = {
        (lower, upper): 1
        if upper_index == lower_index
        else -1
        if upper_index == lower_index + 1
        else 0
        for lower_index, lower in enumerate(elements)
        for upper_index, upper in enumerate(elements[lower_index:], start=lower_index)
    }
    assert values == expected


@pytest.mark.parametrize(
    ("rank", "scope", "selected"),
    (
        (3, MobiusScope.COMPLETE_MATRIX, ()),
        (6, MobiusScope.SELECTED_INTERVALS, ((0, 63), (1, 63), (63, 63), (62, 63))),
        (6, MobiusScope.SELECTED_INTERVALS, ((0, 3), (0, 7), (1, 7))),
    ),
)
def test_boolean_lattice_mobius_is_signed_difference(
    rank: int, scope: MobiusScope, selected: tuple[tuple[int, int], ...]
) -> None:
    subsets = range(1 << rank)
    labels = tuple(f"s{len(subsets) - mask:02d}" for mask in subsets)
    request = FinitePosetRequest(
        elements=labels,
        relation=tuple(
            PresentationPair(lower=labels[mask], upper=labels[mask | bit])
            for mask in subsets
            for bit in (1 << i for i in range(rank))
            if mask & bit == 0
        ),
        interpretation=RelationInterpretation.COVER_EDGES,
    )
    poset = materialize_finite_poset(
        request.elements,
        request.relation,
        request.interpretation,
        request.reflexive_pairs,
    )
    if scope is MobiusScope.COMPLETE_MATRIX:
        pairs = [(x, y) for x in subsets for y in subsets if x & y == x]
        intervals: tuple[PosetInterval, ...] = ()
    else:
        pairs = list(selected)
        intervals = tuple(
            PosetInterval(lower=labels[x], upper=labels[y]) for x, y in pairs
        )

    result = mobius_function(poset, scope, intervals)

    # Boolean intervals are products of two-element chains.
    expected = {(labels[x], labels[y]): (-1) ** (y ^ x).bit_count() for x, y in pairs}
    assert {(row.lower, row.upper): row.value for row in result.values} == expected
    assert [(row.lower, row.upper) for row in result.values] == sorted(expected)
    assert result.intervals == tuple(
        sorted(intervals, key=lambda interval: (interval.lower, interval.upper))
    )
