"""Behavioral tests for complete monochromatic uniform-subhypergraph profiles."""

import json
from collections.abc import Iterable
from itertools import combinations
from math import comb as ncr

import pytest
from tests.fixtures.accounting import assert_charged_work_parity

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs import FiniteHypergraph
from jacobian.math.combinatorics.finite_structures.hypergraphs.colorings import (
    HyperedgeColorAssignment,
    IndexedHyperedgeColoring,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs.monochromatic_complete_subhypergraph import (
    MonochromaticCompleteSubhypergraphProfile,
    construct,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs.monochromatic_complete_subhypergraph import (
    operations as monochromatic_operations,
)


def make_coloring(
    vertices: tuple[str, ...],
    members: list[tuple[str, ...]],
    colors: list[int],
) -> IndexedHyperedgeColoring:
    assert len(members) == len(colors)
    color_count = max(colors, default=-1) + 1
    return IndexedHyperedgeColoring(
        hypergraph=FiniteHypergraph(
            vertices=vertices,
            edges=tuple((f"e{i}", edge) for i, edge in enumerate(members)),
        ),
        color_count=color_count,
        assignments=tuple(
            HyperedgeColorAssignment(edge_id=f"e{i}", color_index=color)
            for i, color in enumerate(colors)
        ),
    )


def complete_edges(vertices: tuple[str, ...], size: int) -> list[tuple[str, ...]]:
    return [tuple(edge) for edge in combinations(vertices, size)]


def test_all_red_k4_3_uniform_source_has_one_profile_candidate() -> None:
    source = make_coloring(
        ("0", "1", "2", "3"),
        complete_edges(("0", "1", "2", "3"), 3),
        [0] * 4,
    )

    result = construct(source, 3, 4)

    assert result.hypergraph.edges == (("c0", ("0", "1", "2", "3")),)
    assert result.candidate_colors == (0,)
    assert result.source_edge_witnesses == (("e0", "e1", "e2", "e3"),)
    assert (
        MonochromaticCompleteSubhypergraphProfile.model_validate_json(
            result.model_dump_json()
        )
        == result
    )


def test_recolouring_one_source_edge_removes_candidate() -> None:
    source = make_coloring(
        ("0", "1", "2", "3"),
        complete_edges(("0", "1", "2", "3"), 3),
        [0, 0, 0, 1],
    )

    result = construct(source, 3, 4)

    assert result.hypergraph.edges == ()
    assert result.candidate_colors == ()
    assert result.source_edge_witnesses == ()


def test_missing_source_edge_is_not_given_an_implicit_colour() -> None:
    source = make_coloring(
        ("0", "1", "2", "3"),
        complete_edges(("0", "1", "2", "3"), 3)[:-1],
        [0] * 3,
    )

    assert construct(source, 3, 4).hypergraph.edges == ()


def test_complete_two_colouring_matches_independent_subset_oracle() -> None:
    vertices = tuple(str(i) for i in range(5))
    members = complete_edges(vertices, 3)
    colors = [0 if index == 0 else 1 for index, _ in enumerate(members)]
    source = make_coloring(vertices, members, colors)

    result = construct(source, 3, 4)
    expected: dict[tuple[str, ...], int] = {}
    lookup = {
        frozenset(edge): color for edge, color in zip(members, colors, strict=True)
    }
    source_ids = {frozenset(edge): f"e{index}" for index, edge in enumerate(members)}
    for candidate_vertices in combinations(vertices, 4):
        target_colors = {
            lookup[frozenset(edge)] for edge in combinations(candidate_vertices, 3)
        }
        if len(target_colors) == 1:
            expected[candidate_vertices] = target_colors.pop()

    assert {
        members: color
        for (_, members), color in zip(
            result.hypergraph.edges, result.candidate_colors, strict=True
        )
    } == expected
    assert expected
    assert result.source_edge_witnesses

    for (_, target_members), candidate_color, witness in zip(
        result.hypergraph.edges,
        result.candidate_colors,
        result.source_edge_witnesses,
        strict=True,
    ):
        required = tuple(combinations(tuple(sorted(target_members)), 3))
        assert witness == tuple(source_ids[frozenset(edge)] for edge in required)
        assert {lookup[frozenset(edge)] for edge in required} == {candidate_color}


def test_target_equal_source_uniformity_returns_each_source_edge() -> None:
    source = make_coloring(
        ("a", "b", "c", "d"),
        [("c", "a", "b"), ("d", "a", "b")],
        [1, 0],
    )

    result = construct(source, 3, 3)

    assert result.hypergraph.edges == (
        ("c0", ("a", "b", "c")),
        ("c1", ("a", "b", "d")),
    )
    assert result.candidate_colors == (1, 0)
    assert result.source_edge_witnesses == (("e0",), ("e1",))


def test_sparse_256_vertex_source_uses_target_equal_uniformity_fastpath() -> None:
    vertices = tuple(str(index) for index in range(256))
    members = tuple(str(index) for index in range(128))
    source = make_coloring(vertices, [members], [0])

    result = construct(source, 128, 128)

    assert result.hypergraph.edges == (("c0", tuple(sorted(members))),)
    assert result.candidate_colors == (0,)
    assert result.source_edge_witnesses == (("e0",),)


@pytest.mark.parametrize("source_edges", [[], [(tuple(str(i) for i in range(128)))]])
def test_fewer_source_edges_than_required_returns_exact_empty_profile(
    source_edges: list[tuple[str, ...]],
) -> None:
    vertices = tuple(str(index) for index in range(256))
    source = make_coloring(vertices, source_edges, [0] * len(source_edges))

    result = construct(source, 128, 129)

    assert result.hypergraph.edges == ()
    assert result.candidate_colors == ()
    assert result.source_edge_witnesses == ()


def test_source_edge_storage_permutation_preserves_target_profile() -> None:
    vertices = ("0", "1", "2", "3")
    members = complete_edges(vertices, 3)
    source = make_coloring(vertices, members, [0, 1, 0, 1])
    permutation = (2, 0, 3, 1)
    permuted = IndexedHyperedgeColoring(
        hypergraph=FiniteHypergraph(
            vertices=vertices,
            edges=tuple(
                (f"p{i}", members[index]) for i, index in enumerate(permutation)
            ),
        ),
        color_count=2,
        assignments=tuple(
            HyperedgeColorAssignment(edge_id=f"p{i}", color_index=[0, 1, 0, 1][index])
            for i, index in enumerate(permutation)
        ),
    )

    original = construct(source, 3, 4)
    reordered = construct(permuted, 3, 4)

    assert reordered.hypergraph.edges == original.hypergraph.edges
    assert reordered.candidate_colors == original.candidate_colors


def test_empty_source_edges_still_use_explicit_source_uniformity() -> None:
    source = make_coloring(("a", "b", "c", "d"), [], [])

    result = construct(source, 3, 4)

    assert result.hypergraph.edges == ()
    assert result.source_uniformity == 3


@pytest.mark.parametrize(
    "source_uniformity,target_uniformity",
    [(3, 2), (3, 5)],
)
def test_uniformity_domain_is_explicit(
    source_uniformity: int, target_uniformity: int
) -> None:
    source = make_coloring(("a", "b", "c", "d"), [], [])

    with pytest.raises(OperationDomainValidationError):
        construct(source, source_uniformity, target_uniformity)


def test_nonuniform_source_is_rejected() -> None:
    source = make_coloring(("a", "b", "c"), [("a",), ("a", "b")], [0, 0])

    with pytest.raises(OperationDomainValidationError) as exc_info:
        construct(source, 1, 2)
    assert (
        exc_info.value.errors()[0]["type"] == "monochromatic_profile.nonuniform_source"
    )


def test_duplicate_source_vertex_sets_are_rejected() -> None:
    source = make_coloring(("a", "b", "c"), [("a", "b"), ("b", "a")], [0, 0])

    with pytest.raises(OperationDomainValidationError) as exc_info:
        construct(source, 2, 2)
    assert (
        exc_info.value.errors()[0]["type"]
        == "monochromatic_profile.duplicate_source_edge"
    )


def test_source_sensitive_candidate_bound_rejects_large_possible_profile() -> None:
    vertices = tuple(str(index) for index in range(200))
    source = make_coloring(vertices, [(vertex,) for vertex in vertices], [0] * 200)

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        construct(source, 1, 2)

    assert exc_info.value.errors()[0]["type"] == "monochromatic_profile.candidate_bound"


def test_sparse_high_uniformity_omits_ineligible_colors_before_search() -> None:
    vertices = tuple(str(index) for index in range(40))
    members = [
        tuple(str(index) for index in range(start, start + 10)) for start in range(11)
    ]
    source = make_coloring(vertices, members, [0] * 11)
    assert construct(source, 10, 11).hypergraph.edges == ()


def test_large_eligible_axis_still_charges_complete_search() -> None:
    vertices = tuple(str(index) for index in range(40))
    members = [
        tuple(vertices[(start + step) % len(vertices)] for step in range(10))
        for start in range(40)
    ]
    source = make_coloring(vertices, members, [0] * 40)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        construct(source, 10, 11)
    assert exc_info.value.errors()[0]["type"] == "monochromatic_profile.work_bound"


@pytest.mark.parametrize("uniformity", (1, 2, 3))
def test_complete_color_support_exposes_every_target_on_a_sparse_axis(
    uniformity: int,
) -> None:
    import json

    vertices = tuple(f"v{index:03}" for index in range(256))
    support = (vertices[2], vertices[51], vertices[101], vertices[-1])
    source = make_coloring(
        vertices, complete_edges(support, uniformity), [0] * ncr(4, uniformity)
    )
    result = construct(source, uniformity, uniformity + 1)
    expected = set(combinations(support, uniformity + 1))
    assert {members for _, members in result.hypergraph.edges} == expected
    payload = result.model_dump(mode="json")
    assert (
        MonochromaticCompleteSubhypergraphProfile.model_validate_json(
            json.dumps(payload)
        )
        == result
    )
    for path in ("candidate_colors", "source_edge_witnesses"):
        payload[path].pop()
    payload["hypergraph"]["edges"].pop()
    with pytest.raises(ValueError, match="complete color support"):
        MonochromaticCompleteSubhypergraphProfile.model_validate_json(
            json.dumps(payload)
        )


def test_long_source_labels_remain_native_admissible() -> None:
    vertices = tuple(str(index) for index in range(12))
    members = complete_edges(vertices, 2)
    edges = tuple(
        (f"{index:05d}" + "a" * 59, edge) for index, edge in enumerate(members)
    )
    source = IndexedHyperedgeColoring(
        hypergraph=FiniteHypergraph(vertices=vertices, edges=edges),
        color_count=1,
        assignments=tuple(
            HyperedgeColorAssignment(edge_id=edge_id, color_index=0)
            for edge_id, _ in edges
        ),
    )

    result = construct(source, 2, 11)
    assert len(result.hypergraph.edges) == 12


def test_target_and_lookup_units_fit_the_admission_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertices = ("0", "1", "2", "3")
    source = make_coloring(vertices, complete_edges(vertices, 2), [0] * 6)
    executed = {"targets": 0, "lookups": 0}
    original = combinations

    def counted(seq: Iterable[str], size: int) -> list[tuple[str, ...]]:
        items = tuple(seq)
        rows = list(original(items, size))
        if size == 3:
            executed["targets"] += len(rows)
        elif size == 2 and len(items) == 3:
            executed["lookups"] += len(rows)
        return rows

    monkeypatch.setattr(monochromatic_operations, "combinations", counted)
    result = monochromatic_operations.construct(source, 2, 3)
    assert result.hypergraph.edges
    charged = {
        "targets": ncr(4, 3),
        "lookups": ncr(4, 3) * ncr(3, 2),
    }
    assert_charged_work_parity(charged=charged, executed=executed)


def test_complete_target_ids_follow_retained_vertex_order() -> None:
    vertices = ("d", "a", "c", "b")
    source = make_coloring(vertices, complete_edges(vertices, 2), [0] * 6)
    result = construct(source, 2, 3)
    assert result.hypergraph.edges[0] == ("c0", ("a", "c", "d"))


def test_triangle_color_is_invariant_under_assignment_order() -> None:
    from itertools import permutations

    source = make_coloring(
        ("a", "b", "c", "d"),
        [("a", "b"), ("a", "c"), ("b", "c"), ("a", "d")],
        [0, 0, 0, 1],
    )
    expected = construct(source, 2, 3)
    assert expected.hypergraph.edges == (("c0", ("a", "b", "c")),)
    for assignments in permutations(source.assignments):
        assert (
            construct(source.model_copy(update={"assignments": assignments}), 2, 3)
            == expected
        )
    for field, value in (
        ("candidate_colors", [1]),
        ("source_edge_witnesses", [["e1", "e0", "e2"]]),
    ):
        payload = expected.model_dump(mode="json")
        payload[field] = value
        with pytest.raises(ValueError):
            MonochromaticCompleteSubhypergraphProfile.model_validate(payload)


@pytest.mark.parametrize("uniformity", [2, 3, 4])
def test_codimension_one_support_rejects_any_target_omission(uniformity: int) -> None:
    vertices = tuple(str(i) for i in range(uniformity + 2))
    missing = vertices[:uniformity]
    edges = [edge for edge in combinations(vertices, uniformity) if edge != missing]
    source = make_coloring(vertices, edges, [0] * len(edges))
    result = construct(source, uniformity, len(vertices) - 1)
    expected = {
        target
        for target in combinations(vertices, len(vertices) - 1)
        if all(edge in edges for edge in combinations(target, uniformity))
    }
    assert len(expected) == uniformity
    assert {edge for _, edge in result.hypergraph.edges} == expected
    assert (
        MonochromaticCompleteSubhypergraphProfile.model_validate_json(
            result.model_dump_json()
        )
        == result
    )
    for position in range(len(expected)):
        payload = result.model_dump(mode="json")
        del payload["hypergraph"]["edges"][position]
        del payload["candidate_colors"][position]
        del payload["source_edge_witnesses"][position]
        with pytest.raises(ValueError, match="target count"):
            MonochromaticCompleteSubhypergraphProfile.model_validate_json(
                json.dumps(payload)
            )


def test_codimension_one_empty_supports_do_not_inflate_admission() -> None:
    vertices = tuple(f"v{i:03}" for i in range(243))
    # Every color but the last is a four-cycle, hence contains no triangle.
    cycles = [vertices[i : i + 4] for i in range(0, 240, 4)]
    edges: list[tuple[str, ...]] = [
        edge for a, b, c, d in cycles for edge in ((a, b), (b, c), (c, d), (a, d))
    ]
    colors = [color for color in range(len(cycles)) for _ in range(4)]
    edges.extend(combinations(vertices[240:], 2))
    colors.extend([len(cycles)] * 3)
    result = construct(make_coloring(vertices, edges, colors), 2, 3)
    assert result.hypergraph.edges == (("c0", vertices[240:]),)
    assert result.candidate_colors == (len(cycles),)
