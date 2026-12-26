"""Source-bound conversion from labelled to indexed simple graphs."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    FiniteHypergraph,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs.operations import (
    edge_intersection_graph,
)
from jacobian.math.graphs import index_simple_undirected_graph
from jacobian.math.graphs.coloring import k_colorability
from jacobian.math.graphs.values import (
    MAX_INDEXED_SIMPLE_GRAPH_VERTICES,
    IndexedSimpleUndirectedGraph,
    IndexedSimpleUndirectedGraphConversion,
    SimpleUndirectedGraph,
)


def test_indexing_uses_source_vertex_order_and_canonicalizes_edges() -> None:
    source = SimpleUndirectedGraph(
        vertices=("z", "a", "m"),
        edges=(("m", "z"), ("a", "m")),
    )

    result = index_simple_undirected_graph(source)

    assert result.source_graph == source
    assert result.label_to_index == (("z", 0), ("a", 1), ("m", 2))
    assert result.indexed_graph == IndexedSimpleUndirectedGraph(
        vertex_count=3,
        edges=((0, 2), (1, 2)),
    )


@pytest.mark.parametrize(
    "vertices",
    [(), ("isolated-z", "isolated-a"), ("only",)],
)
def test_indexing_preserves_empty_and_isolated_vertex_axes(
    vertices: tuple[str, ...],
) -> None:
    source = SimpleUndirectedGraph(vertices=vertices, edges=())

    result = index_simple_undirected_graph(source)

    assert result.source_graph == source
    assert result.indexed_graph.vertex_count == len(vertices)
    assert result.indexed_graph.edges == ()
    assert result.label_to_index == tuple(
        (label, index) for index, label in enumerate(vertices)
    )


@pytest.mark.parametrize("label", ("", "x" * 65))
def test_indexing_preserves_source_labels_outside_graph_vertex_label_limits(
    label: str,
) -> None:
    source = SimpleUndirectedGraph(vertices=(label,), edges=())

    result = index_simple_undirected_graph(source)

    assert result.source_graph == source
    assert result.label_to_index == ((label, 0),)
    assert result.indexed_graph == IndexedSimpleUndirectedGraph(
        vertex_count=1, edges=()
    )


def test_indexing_admits_the_maximal_indexed_vertex_axis() -> None:
    vertices = tuple(f"v{index}" for index in range(MAX_INDEXED_SIMPLE_GRAPH_VERTICES))

    result = index_simple_undirected_graph(
        SimpleUndirectedGraph(vertices=vertices, edges=())
    )

    assert result.indexed_graph.vertex_count == MAX_INDEXED_SIMPLE_GRAPH_VERTICES
    assert len(result.label_to_index) == MAX_INDEXED_SIMPLE_GRAPH_VERTICES


def test_indexing_refuses_source_above_indexed_vertex_bound() -> None:
    vertices = tuple(
        f"v{index}" for index in range(MAX_INDEXED_SIMPLE_GRAPH_VERTICES + 1)
    )

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        index_simple_undirected_graph(
            SimpleUndirectedGraph(vertices=vertices, edges=())
        )

    assert (
        error_code(exc_info.value)
        == "graph.indexing_vertex_count_exceeds_indexed_bound"
    )


def test_indexing_refuses_forged_invalid_source_above_vertex_bound_first() -> None:
    vertices = tuple(
        f"v{index}" for index in range(MAX_INDEXED_SIMPLE_GRAPH_VERTICES + 1)
    )
    forged = SimpleUndirectedGraph.model_construct(
        vertices=vertices,
        edges=(("v1", "v0"),),
    )

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        index_simple_undirected_graph(forged)

    assert (
        error_code(exc_info.value)
        == "graph.indexing_vertex_count_exceeds_indexed_bound"
    )


def test_indexing_rejects_a_non_graph_with_a_typed_owner_error() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        index_simple_undirected_graph(object())  # type: ignore[arg-type]

    assert (
        error_code(exc_info.value)
        == "graph.indexing_source_must_be_simple_undirected_graph"
    )


def test_indexing_rejects_a_forged_source_with_a_typed_owner_error() -> None:
    forged = SimpleUndirectedGraph.model_construct(
        vertices=("a",),
        edges=(("a", "missing"),),
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        index_simple_undirected_graph(forged)

    assert error_code(exc_info.value) == "graph.indexing_source_must_be_canonical"


def test_indexing_rejects_forged_non_sized_vertices_with_a_typed_owner_error() -> None:
    forged = SimpleUndirectedGraph.model_construct(vertices=object(), edges=())

    with pytest.raises(OperationDomainValidationError) as exc_info:
        index_simple_undirected_graph(forged)

    assert error_code(exc_info.value) == "graph.indexing_source_must_be_canonical"


@pytest.mark.parametrize(
    ("vertices", "edges"),
    [
        ((b"a",), ()),
        (["a"], []),
    ],
)
def test_indexing_strictly_rejects_forged_source_field_types(
    vertices: object, edges: object
) -> None:
    forged = SimpleUndirectedGraph.model_construct(vertices=vertices, edges=edges)

    with pytest.raises(OperationDomainValidationError) as exc_info:
        index_simple_undirected_graph(forged)

    assert error_code(exc_info.value) == "graph.indexing_source_must_be_canonical"


def test_inverse_map_replays_exact_source_graph() -> None:
    source = SimpleUndirectedGraph(
        vertices=("z", "a", "m", "q"),
        edges=(("m", "z"), ("a", "m"), ("q", "z")),
    )
    result = index_simple_undirected_graph(source)
    inverse = {index: label for label, index in result.label_to_index}

    replayed_edges = {
        tuple(sorted((inverse[left], inverse[right])))
        for left, right in result.indexed_graph.edges
    }

    assert tuple(inverse[index] for index in range(len(inverse))) == source.vertices
    assert len(inverse) == len(source.vertices)
    assert replayed_edges == set(source.edges)


def test_edge_intersection_graph_composes_with_k_colorability() -> None:
    intersection = edge_intersection_graph(
        FiniteHypergraph(
            vertices=("x", "y"),
            edges=(("z", ("x",)), ("a", ("x", "y")), ("m", ("y",))),
        )
    )
    conversion = index_simple_undirected_graph(intersection.graph)
    decoded_conversion = IndexedSimpleUndirectedGraphConversion.model_validate_json(
        conversion.model_dump_json()
    )

    decision = k_colorability(
        decoded_conversion.indexed_graph,
        colors=2,
        solver_conflicts=10_000,
    )

    assert decision.colorable
    assert decision.coloring is not None
    colors_by_label = {
        label: decision.coloring.coloring[index]
        for label, index in decoded_conversion.label_to_index
    }
    assert tuple(colors_by_label) == intersection.graph.vertices
    assert all(
        colors_by_label[left] != colors_by_label[right]
        for left, right in intersection.graph.edges
    )


def _source_and_indexed() -> tuple[SimpleUndirectedGraph, IndexedSimpleUndirectedGraph]:
    return (
        SimpleUndirectedGraph(
            vertices=("z", "a", "m"),
            edges=(("m", "z"), ("a", "m")),
        ),
        IndexedSimpleUndirectedGraph(vertex_count=3, edges=((0, 2), (1, 2))),
    )


def test_conversion_rejects_mismatched_vertex_count() -> None:
    source, _ = _source_and_indexed()
    with pytest.raises(ValidationError) as exc_info:
        IndexedSimpleUndirectedGraphConversion(
            source_graph=source,
            indexed_graph=IndexedSimpleUndirectedGraph(vertex_count=2, edges=()),
            label_to_index=(("z", 0), ("a", 1), ("m", 2)),
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.indexed_graph_must_match_source_vertex_count"
    )


@pytest.mark.parametrize(
    ("label_to_index", "expected_code"),
    [
        (
            (("z", 0), ("a", 1)),
            "graph.indexing_map_must_cover_source_vertices",
        ),
        (
            (("z", 0), ("z", 1), ("m", 2)),
            "graph.indexing_map_labels_must_be_unique",
        ),
        (
            (("z", 0), ("a", 0), ("m", 2)),
            "graph.indexing_map_indices_must_be_unique",
        ),
        (
            (("z", 0), ("a", 1), ("m", 3)),
            "graph.indexing_map_indices_must_be_in_range",
        ),
        (
            (("a", 0), ("z", 1), ("m", 2)),
            "graph.indexing_map_must_follow_source_vertex_order",
        ),
        (
            (("z", 1), ("a", 0), ("m", 2)),
            "graph.indexing_map_must_follow_source_vertex_order",
        ),
    ],
)
def test_conversion_rejects_invalid_maps(
    label_to_index: tuple[tuple[str, int], ...], expected_code: str
) -> None:
    source, indexed = _source_and_indexed()

    with pytest.raises(ValidationError) as exc_info:
        IndexedSimpleUndirectedGraphConversion(
            source_graph=source,
            indexed_graph=indexed,
            label_to_index=label_to_index,
        )

    assert exc_info.value.errors()[0]["type"] == expected_code


def test_conversion_rejects_indexed_edge_without_source_inverse_image() -> None:
    source, _ = _source_and_indexed()

    with pytest.raises(ValidationError) as exc_info:
        IndexedSimpleUndirectedGraphConversion(
            source_graph=source,
            indexed_graph=IndexedSimpleUndirectedGraph(
                vertex_count=3,
                edges=((0, 2), (1, 2), (0, 1)),
            ),
            label_to_index=(("z", 0), ("a", 1), ("m", 2)),
        )

    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.indexed_edges_must_be_exact_source_image"
    )


@pytest.mark.parametrize(
    "forged",
    [
        SimpleUndirectedGraph.model_construct(vertices=("a", "b"), edges=(("b", "a"),)),
        SimpleUndirectedGraph.model_construct(
            vertices=("a", "b"), edges=(("a", "missing"),)
        ),
    ],
)
def test_conversion_rejects_forged_invalid_source_graph(
    forged: SimpleUndirectedGraph,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        IndexedSimpleUndirectedGraphConversion(
            source_graph=forged,
            indexed_graph=IndexedSimpleUndirectedGraph(
                vertex_count=2,
                edges=((0, 1),),
            ),
            label_to_index=(("a", 0), ("b", 1)),
        )

    first_error = exc_info.value.errors()[0]
    assert first_error["loc"] == ("source_graph",)
    assert (
        first_error["type"] == "graph.edges_must_contain_two_declared_vertices_in_orde"
    )


@pytest.mark.parametrize(
    "forged",
    [
        SimpleUndirectedGraph.model_construct(vertices=("a", "b"), edges=[("a", "b")]),
        SimpleUndirectedGraph.model_construct(vertices=["a", "b"], edges=(("a", "b"),)),
    ],
)
def test_conversion_rejects_forged_noncanonical_source_graph(
    forged: SimpleUndirectedGraph,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        IndexedSimpleUndirectedGraphConversion(
            source_graph=forged,
            indexed_graph=IndexedSimpleUndirectedGraph(
                vertex_count=2,
                edges=((0, 1),),
            ),
            label_to_index=(("a", 0), ("b", 1)),
        )

    first_error = exc_info.value.errors()[0]
    assert first_error["type"] == "graph.indexing_map_source_must_be_canonical"


@pytest.mark.parametrize(
    "forged",
    [
        IndexedSimpleUndirectedGraph.model_construct(vertex_count=2.0, edges=((0, 1),)),
        IndexedSimpleUndirectedGraph.model_construct(vertex_count=2, edges=((0.0, 1),)),
        IndexedSimpleUndirectedGraph.model_construct(
            vertex_count=2, edges=((False, 1),)
        ),
        IndexedSimpleUndirectedGraph.model_construct(vertex_count=2, edges=[(0, 1)]),
    ],
)
def test_conversion_rejects_forged_noncanonical_indexed_graph(
    forged: IndexedSimpleUndirectedGraph,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        IndexedSimpleUndirectedGraphConversion(
            source_graph=SimpleUndirectedGraph(
                vertices=("a", "b"), edges=(("a", "b"),)
            ),
            indexed_graph=forged,
            label_to_index=(("a", 0), ("b", 1)),
        )

    first_error = exc_info.value.errors()[0]
    assert first_error["type"] == "graph.indexing_map_indexed_graph_must_be_canonical"


def test_conversion_round_trips_without_custom_serialization() -> None:
    source, _ = _source_and_indexed()
    result = index_simple_undirected_graph(source)

    assert (
        IndexedSimpleUndirectedGraphConversion.model_validate_json(
            result.model_dump_json()
        )
        == result
    )


def test_conversion_round_trips_strict_json_without_custom_serialization() -> None:
    source, _ = _source_and_indexed()
    result = index_simple_undirected_graph(source)

    assert (
        IndexedSimpleUndirectedGraphConversion.model_validate_json(
            result.model_dump_json(), strict=True
        )
        == result
    )
