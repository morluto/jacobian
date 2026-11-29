"""Complete maximal-chain enumeration from canonical cover relations."""

from itertools import combinations
from typing import Any, cast

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.combinatorics.posets.core._maximal_chains import (
    MaximalChainEnumerationResult,
    enumerate_maximal_chains,
)
from jacobian.math.combinatorics.posets.core._models import (
    OrderedPair,
    PresentationPair,
    ReflexivePairPolicy,
    RelationInterpretation,
)
from jacobian.math.combinatorics.posets.core.operations import (
    dual_poset,
    materialize_finite_poset,
    maximal_chains,
)


def test_diamond_chains_endpoints_and_histogram() -> None:
    poset = materialize_finite_poset(
        ("0", "a", "b", "1"),
        tuple(
            PresentationPair(lower=lower, upper=upper)
            for lower, upper in (("0", "a"), ("0", "b"), ("a", "1"), ("b", "1"))
        ),
        RelationInterpretation.COVER_EDGES,
        ReflexivePairPolicy.FORBIDDEN,
    )
    result = enumerate_maximal_chains(poset)
    assert tuple(row.elements for row in result.chains) == (
        ("0", "a", "1"),
        ("0", "b", "1"),
    )
    assert all(
        row.lower_endpoint == "0" and row.upper_endpoint == "1" for row in result.chains
    )
    assert tuple(row.cover_relations for row in result.chains) == (
        (OrderedPair(lower="0", upper="a"), OrderedPair(lower="a", upper="1")),
        (OrderedPair(lower="0", upper="b"), OrderedPair(lower="b", upper="1")),
    )
    assert [(cell.length, cell.count) for cell in result.length_histogram] == [(3, 2)]
    assert maximal_chains(poset) == result


def test_empty_poset_has_single_empty_maximal_chain() -> None:
    poset = materialize_finite_poset(
        (), (), RelationInterpretation.COVER_EDGES, ReflexivePairPolicy.FORBIDDEN
    )
    result = enumerate_maximal_chains(poset)
    assert result.chains[0].elements == ()
    assert result.chains[0].lower_endpoint is None
    assert [(cell.length, cell.count) for cell in result.length_histogram] == [(0, 1)]


def test_maximal_chains_and_their_duals_for_small_posets() -> None:
    # The generating order deliberately disagrees with lexicographic row order.
    for order in range(5):
        elements = tuple("dcba"[:order])
        pairs = tuple(combinations(elements, 2))
        for mask in range(1 << len(pairs)):
            strict = {pair for index, pair in enumerate(pairs) if mask & (1 << index)}
            if any(
                (a, c) not in strict
                for a, b, c in combinations(elements, 3)
                if (a, b) in strict and (b, c) in strict
            ):
                continue
            poset = materialize_finite_poset(
                elements,
                tuple(PresentationPair(lower=a, upper=b) for a, b in sorted(strict)),
                RelationInterpretation.COMPARABLE_PAIRS,
                ReflexivePairPolicy.FORBIDDEN,
            )
            chains = [
                subset
                for size in range(order + 1)
                for subset in combinations(elements, size)
                if all(pair in strict for pair in combinations(subset, 2))
            ]
            maximal = [
                row
                for row in chains
                if not any(set(row) < set(other) for other in chains)
            ]
            source = maximal_chains(poset)
            dual = maximal_chains(dual_poset(poset).poset)
            assert [row.elements for row in source.chains] == sorted(maximal)
            assert [row.elements for row in dual.chains] == sorted(
                row[::-1] for row in maximal
            )
            assert dual.length_histogram == source.length_histogram


def test_serialized_result_round_trips_and_rejects_tampered_cover_claim() -> None:
    poset = materialize_finite_poset(
        ("a", "b"),
        (PresentationPair(lower="a", upper="b"),),
        RelationInterpretation.COVER_EDGES,
        ReflexivePairPolicy.FORBIDDEN,
    )
    result = enumerate_maximal_chains(poset)
    assert type(result).model_validate_json(result.model_dump_json()) == result

    tampered = poset.model_copy(update={"cover_relations": ()})
    with pytest.raises(OperationDomainValidationError) as exc_info:
        enumerate_maximal_chains(tampered)
    assert exc_info.value.errors()[0]["type"] == "poset.maximal_chains.source_claims"


def test_serialized_result_rejects_contradictory_structural_row() -> None:
    poset = materialize_finite_poset(
        ("a", "b"),
        (PresentationPair(lower="a", upper="b"),),
        RelationInterpretation.COVER_EDGES,
        ReflexivePairPolicy.FORBIDDEN,
    )
    result = enumerate_maximal_chains(poset)
    payload = result.model_dump(mode="json")
    payload["chains"][0]["length"] = 1
    with pytest.raises(ValidationError) as exc_info:
        MaximalChainEnumerationResult.model_validate(payload)
    assert exc_info.value.errors()[0]["type"] == "poset.maximal_chains.row_length"


def test_serialized_result_rejects_noncover_chain() -> None:
    poset = materialize_finite_poset(
        ("a", "b", "c"),
        (
            PresentationPair(lower="a", upper="b"),
            PresentationPair(lower="b", upper="c"),
        ),
        RelationInterpretation.COVER_EDGES,
        ReflexivePairPolicy.FORBIDDEN,
    )
    result = enumerate_maximal_chains(poset)
    payload = result.model_dump(mode="json")
    payload["chains"][0]["elements"] = ["a", "c"]
    payload["chains"][0]["cover_relations"] = [{"lower": "a", "upper": "c"}]
    payload["chains"][0]["length"] = 2
    with pytest.raises(ValidationError) as exc_info:
        MaximalChainEnumerationResult.model_validate(payload)
    assert (
        exc_info.value.errors()[0]["type"] == "poset.maximal_chains.chain_covers_source"
    )


def test_direct_native_guard_rejects_untyped_request() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        enumerate_maximal_chains(cast(Any, None))
    assert exc_info.value.errors()[0]["type"] == "poset.maximal_chains.request_type"


def test_complete_profile_rejects_predicted_result_explosion() -> None:
    # Sixteen binary layers have 65,536 maximal chains.  Their repeated
    # element slots exceed the semantic complete-result envelope even though
    # the row count itself remains below its limit.
    elements = tuple(f"x{layer}_{branch}" for layer in range(16) for branch in (0, 1))
    relations = tuple(
        PresentationPair(
            lower=f"x{layer}_{branch}", upper=f"x{layer + 1}_{next_branch}"
        )
        for layer in range(15)
        for branch in (0, 1)
        for next_branch in (0, 1)
    )
    poset = materialize_finite_poset(
        elements,
        relations,
        RelationInterpretation.COVER_EDGES,
        ReflexivePairPolicy.FORBIDDEN,
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        enumerate_maximal_chains(poset)
    assert (
        exc_info.value.errors()[0]["type"] == "poset.maximal_chains.element_slots_bound"
    )


def test_complete_profile_accepts_fifteen_layer_binary_boundary() -> None:
    # Fifteen binary layers retain 32,768 chains and 491,520 element slots.
    # This accepted boundary exercises linear histogram validation at the
    # scale that previously caused quadratic repeated-count work.
    elements = tuple(f"x{layer}_{branch}" for layer in range(15) for branch in (0, 1))
    relations = tuple(
        PresentationPair(
            lower=f"x{layer}_{branch}", upper=f"x{layer + 1}_{next_branch}"
        )
        for layer in range(14)
        for branch in (0, 1)
        for next_branch in (0, 1)
    )
    poset = materialize_finite_poset(
        elements,
        relations,
        RelationInterpretation.COVER_EDGES,
        ReflexivePairPolicy.FORBIDDEN,
    )

    result = enumerate_maximal_chains(poset)

    assert len(result.chains) == 2**15
    assert [(cell.length, cell.count) for cell in result.length_histogram] == [
        (15, 2**15)
    ]
