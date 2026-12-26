"""Tagged transport of a trefoil and a two-crossing diagram of the unlink."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.topology.links import (
    BraidLetter,
    BraidWord,
    OrientedLinkDiagram,
    braid_closure,
    link_components,
    link_crossing_profile,
    link_disjoint_union,
)
from jacobian.math.topology.links._extensions_models import (
    LinkDisjointUnionResult,
)
from jacobian.math.topology.links._models import MAX_LINK_CROSSINGS


def _trefoil() -> BraidWord:
    return BraidWord(
        strand_count=2,
        letters=tuple(BraidLetter(generator=1, exponent=1) for _ in range(3)),
    )


def _cancelling_pair() -> BraidWord:
    return BraidWord(
        strand_count=2,
        letters=(
            BraidLetter(generator=1, exponent=1),
            BraidLetter(generator=1, exponent=-1),
        ),
    )


@pytest.fixture(scope="module")
def tagged_union() -> LinkDisjointUnionResult:
    trefoil = braid_closure(_trefoil()).diagram
    unlink = braid_closure(_cancelling_pair()).diagram
    result = link_disjoint_union((trefoil, unlink))
    assert result.sources == (trefoil, unlink)
    return result


def test_disjoint_union_transports_every_crossing_dart_and_arc(
    tagged_union: LinkDisjointUnionResult,
) -> None:
    trefoil, unlink = tagged_union.sources
    assert len(trefoil.crossings) == 3
    assert len(unlink.crossings) == 2
    assert len(tagged_union.diagram.crossings) == 5
    assert len(tagged_union.diagram.arcs) == len(trefoil.arcs) + len(unlink.arcs)
    assert tagged_union.diagram.free_loops == 0

    assert len(tagged_union.crossing_map) == 5
    assert len(tagged_union.dart_map) == 4 * 5
    assert len(tagged_union.arc_map) == len(tagged_union.diagram.arcs)
    assert len({row.target_crossing_id for row in tagged_union.crossing_map}) == 5
    assert len({row.target_dart_id for row in tagged_union.dart_map}) == 4 * 5
    assert {row.source_index for row in tagged_union.crossing_map} == {0, 1}


def test_disjoint_union_keeps_each_source_component_distinct(
    tagged_union: LinkDisjointUnionResult,
) -> None:
    trefoil, unlink = tagged_union.sources
    union_components = link_components(tagged_union.diagram)
    assert union_components.component_count == 3
    assert link_components(trefoil).component_count == 1
    assert link_components(unlink).component_count == 2

    profile = link_crossing_profile(tagged_union.diagram)
    assert len(profile.crossings) == 5
    assert profile.components == union_components
    assert {
        row.source_crossing_id
        for row in tagged_union.crossing_map
        if row.source_index == 0
    } == {crossing.crossing_id for crossing in trefoil.crossings}

    # Every union component must stay inside one source's transported darts,
    # which is what "disjoint" establishes.
    dart_owner = {row.target_dart_id: row.source_index for row in tagged_union.dart_map}
    for component in union_components.components:
        assert len({dart_owner[dart] for dart in component.darts}) == 1
    assert {
        dart_owner[component.darts[0]] for component in union_components.components
    } == {
        0,
        1,
    }


def test_disjoint_union_rejects_forged_transport(
    tagged_union: LinkDisjointUnionResult,
) -> None:
    assert (
        LinkDisjointUnionResult.model_validate(tagged_union.model_dump())
        == tagged_union
    )
    payload = tagged_union.model_dump()
    payload["crossing_map"] = payload["crossing_map"][:-1]
    with pytest.raises(ValidationError) as missing:
        LinkDisjointUnionResult.model_validate(payload)
    assert (
        missing.value.errors()[0]["type"]
        == "link_diagram.disjoint_union_crossing_coverage"
    )

    # Keep all source and target keys valid and unique but break their pairing.
    payload = tagged_union.model_dump()
    a, b = payload["arc_map"][:2]
    for key in ("target_tail", "target_head"):
        a[key], b[key] = b[key], a[key]
    with pytest.raises(ValidationError) as swapped:
        LinkDisjointUnionResult.model_validate(payload)
    assert (
        swapped.value.errors()[0]["type"] == "link_diagram.disjoint_union_arc_binding"
    )


def test_disjoint_union_of_one_diagram_is_its_tagged_copy() -> None:
    trefoil = braid_closure(_trefoil()).diagram

    result = link_disjoint_union((trefoil,))

    assert result.sources == (trefoil,)
    assert len(result.diagram.crossings) == len(trefoil.crossings)
    assert {row.target_crossing_id for row in result.crossing_map} == {
        f"link_00_crossing_{index:03d}" for index in range(len(trefoil.crossings))
    }


def test_disjoint_union_offsets_free_loop_indices_across_sources() -> None:
    import json

    first = OrientedLinkDiagram(free_loops=2)
    second = OrientedLinkDiagram(free_loops=3)
    result = link_disjoint_union((first, second))

    assert result.diagram.free_loops == 5
    assert [
        (row.source_index, row.target_loop_index) for row in result.free_loop_map
    ] == [
        (0, 0),
        (0, 1),
        (1, 2),
        (1, 3),
        (1, 4),
    ]
    assert json.loads(result.model_dump_json())["diagram"]["free_loops"] == 5


@pytest.mark.parametrize("arity", (0, MAX_LINK_CROSSINGS + 1))
def test_disjoint_union_rejects_an_unsupported_arity(arity: int) -> None:
    family = (OrientedLinkDiagram(free_loops=1),) * arity
    with pytest.raises(OperationDomainValidationError) as error:
        link_disjoint_union(family)

    assert error.value.errors()[0]["type"] == "link_diagram.disjoint_union_arity"


def test_disjoint_union_rejects_an_aggregate_crossing_overflow() -> None:
    half = BraidWord(
        strand_count=2,
        letters=tuple(
            BraidLetter(generator=1, exponent=1)
            for _ in range(MAX_LINK_CROSSINGS // 2 + 1)
        ),
    )
    diagram = braid_closure(half).diagram
    assert len(diagram.crossings) == MAX_LINK_CROSSINGS // 2 + 1

    with pytest.raises(OperationResourceAdmissionError) as error:
        link_disjoint_union((diagram, diagram))

    assert (
        error.value.errors()[0]["type"] == "link_diagram.disjoint_union_crossing_bound"
    )


def test_disjoint_union_rejects_an_aggregate_free_loop_overflow() -> None:
    looping = OrientedLinkDiagram(free_loops=MAX_LINK_CROSSINGS // 2 + 1)
    with pytest.raises(OperationResourceAdmissionError) as error:
        link_disjoint_union((looping, looping))

    assert (
        error.value.errors()[0]["type"] == "link_diagram.disjoint_union_free_loop_bound"
    )


def test_disjoint_union_sign_preservation_is_observable(
    tagged_union: LinkDisjointUnionResult,
) -> None:
    unlink = tagged_union.sources[1]
    crossings = {
        crossing.crossing_id: crossing for crossing in tagged_union.diagram.crossings
    }
    for row in tagged_union.crossing_map:
        source = next(
            crossing
            for crossing in tagged_union.sources[row.source_index].crossings
            if crossing.crossing_id == row.source_crossing_id
        )
        target = crossings[row.target_crossing_id]
        assert (target.over_pair, target.under_pair, target.sign) == (
            source.over_pair,
            source.under_pair,
            source.sign,
        )
    assert {crossing.sign for crossing in unlink.crossings} == {1, -1}
