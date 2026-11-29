"""Independent finite binary-relation oracles for search, count, and core."""

import json
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian.math.logic.relational_structures.operations import (
    compute_core,
    count_homomorphisms,
    search_embedding,
    search_homomorphism,
)
from jacobian.math.logic.relational_structures.values import (
    FiniteRelationalStructure,
    FiniteRelationSymbol,
)


def _structures(size: int) -> tuple[FiniteRelationalStructure, ...]:
    symbol = FiniteRelationSymbol(symbol_id="R", arity=2)
    cells = tuple(product(range(size), repeat=2))
    return tuple(
        FiniteRelationalStructure(
            carrier_size=size,
            signature=(symbol,),
            relation_tables=(
                tuple(row for bit, row in enumerate(cells) if mask & (1 << bit)),
            ),
        )
        for mask in range(1 << len(cells))
    )


def _preserves_edges(
    source: FiniteRelationalStructure,
    target: FiniteRelationalStructure,
    candidate: tuple[int, ...],
) -> bool:
    return all(
        (candidate[left], candidate[right]) in target.relation_tables[0]
        for left, right in source.relation_tables[0]
    )


def test_all_binary_relations_on_carriers_up_to_two_match_independent_oracle() -> None:
    structures = tuple(s for size in range(3) for s in _structures(size))
    for source in structures:
        for target in structures:
            maps = tuple(
                product(range(target.carrier_size), repeat=source.carrier_size)
            )
            homs = tuple(m for m in maps if _preserves_edges(source, target, m))
            embeddings = tuple(
                m
                for m in homs
                if len(set(m)) == len(m)
                and all(
                    (i, j) in source.relation_tables[0]
                    for i, j in product(range(len(m)), repeat=2)
                    if (m[i], m[j]) in target.relation_tables[0]
                )
            )
            assert count_homomorphisms(source, target).count == len(homs)
            for result, expected in (
                (search_homomorphism(source, target), homs),
                (search_embedding(source, target), embeddings),
            ):
                assert result.total_candidates == len(maps)
                if expected:
                    assert result.status.value == "FOUND"
                    assert result.check is not None
                    assert result.check.carrier_map == expected[0]
                    assert result.candidates_examined == maps.index(expected[0]) + 1
                else:
                    assert result.status.value == "EXHAUSTED"
                    assert result.check is None
                    assert result.candidates_examined == len(maps)


def test_decoded_carrier_claims_preserve_unary_and_nullary_relations() -> None:
    from jacobian.math.logic.relational_structures.operations import (
        enumerate_homomorphisms,
        induced_substructure,
    )

    symbol = FiniteRelationSymbol(symbol_id="R", arity=1)
    truth = FiniteRelationSymbol(symbol_id="T", arity=0)
    source = FiniteRelationalStructure(
        carrier_size=3, signature=(symbol, truth), relation_tables=(((0,), (2,)), ((),))
    )
    for inclusion in ((0, 1), (2, 0), ()):
        result = induced_substructure(source, inclusion)
        wire = result.model_dump(mode="json")
        assert type(result).model_validate_json(json.dumps(wire), strict=True) == result
        wire["substructure"]["relation_tables"][1] = []
        with pytest.raises(ValidationError, match="restricted"):
            type(result).model_validate_json(json.dumps(wire), strict=True)

    maps = enumerate_homomorphisms(source, source)
    wire = maps.model_dump(mode="json")
    wire["carrier_maps"] = [[1, 1, 1]]
    with pytest.raises(ValidationError, match="must preserve"):
        type(maps).model_validate_json(json.dumps(wire), strict=True)

    count = count_homomorphisms(source, source)
    wire = count.model_dump(mode="json")
    wire["target"]["signature"][0]["symbol_id"] = "Q"
    with pytest.raises(ValidationError, match="share a signature"):
        type(count).model_validate_json(json.dumps(wire), strict=True)

    domain = FiniteRelationalStructure(
        carrier_size=3,
        signature=(FiniteRelationSymbol(symbol_id="B", arity=1), symbol),
        relation_tables=(((1,),), ((0,), (2,))),
    )
    core = compute_core(domain)
    for field in ("core", "retraction"):
        wire = core.model_dump(mode="json")
        if field == "core":
            wire["core"]["relation_tables"][0] = []
        else:
            wire["retraction"][2] = 1
        with pytest.raises(ValidationError, match=r"induced|must preserve"):
            type(core).model_validate_json(json.dumps(wire), strict=True)


def test_search_receipts_reject_other_in_range_ordinals() -> None:
    source = _structures(2)[0]
    for search in (search_homomorphism, search_embedding):
        result = search(source, source)
        for ordinal in range(1, result.total_candidates + 1):
            payload = result.model_dump(mode="json") | {"candidates_examined": ordinal}
            if ordinal == result.candidates_examined:
                assert type(result).model_validate_json(json.dumps(payload)) == result
            else:
                with pytest.raises(ValidationError) as error:
                    type(result).model_validate_json(json.dumps(payload))
                assert (
                    error.value.errors()[0]["type"]
                    == "relational.homomorphism.search_receipt"
                )


def test_exhausted_search_receipts_bind_both_signatures() -> None:
    source = _structures(1)[0]
    target = _structures(0)[0]
    foreign_target = FiniteRelationalStructure(
        carrier_size=0, signature=(), relation_tables=()
    )
    for search in (search_homomorphism, search_embedding):
        result = search(source, target)
        payload = result.model_dump(mode="json") | {
            "target": foreign_target.model_dump(mode="json")
        }
        with pytest.raises(ValidationError) as error:
            type(result).model_validate_json(json.dumps(payload))
        assert (
            error.value.errors()[0]["type"]
            == "relational.homomorphism.signature_mismatch"
        )


def test_core_is_a_retract_of_minimum_image_size_for_all_graphs_up_to_three() -> None:
    for size in range(4):
        maps = tuple(product(range(size), repeat=size))
        for source in _structures(size):
            result = compute_core(source)
            endomorphisms = tuple(
                m for m in maps if _preserves_edges(source, source, m)
            )
            core_size = result.core.carrier_size
            assert core_size == min(len(set(m)) for m in endomorphisms)
            assert tuple(result.retraction[x] for x in result.inclusion) == tuple(
                range(core_size)
            )
            assert (
                tuple(result.inclusion[x] for x in result.retraction) in endomorphisms
            )
            assert result.core.relation_tables[0] == tuple(
                (i, j)
                for i, j in product(range(core_size), repeat=2)
                if (result.inclusion[i], result.inclusion[j])
                in source.relation_tables[0]
            )
