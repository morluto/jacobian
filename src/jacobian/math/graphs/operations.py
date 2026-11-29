"""Deterministic operations on NetworkX undirected simple graphs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.graphs.values import (
    MAX_INDEXED_SIMPLE_GRAPH_VERTICES,
    GraphCompositionOperation,
    IndexedSimpleUndirectedGraph,
    IndexedSimpleUndirectedGraphConversion,
    SimpleUndirectedGraph,
)

if TYPE_CHECKING:
    import networkx as nx

__all__ = [
    "biconnected_components",
    "compose_graphs",
    "diameter",
    "explicit_graph",
    "index_simple_undirected_graph",
    "is_eulerian",
    "radius",
    "strongly_connected_components",
    "triangle_count",
]


def index_simple_undirected_graph(
    graph: SimpleUndirectedGraph,
) -> IndexedSimpleUndirectedGraphConversion:
    """Index a labelled graph by its declared vertex order.

    The source value is preserved.  Every edge is transported through the
    label-to-index map and oriented as an increasing integer pair; neither the
    vertex axis nor the edge axis is sorted.
    """

    if not isinstance(graph, SimpleUndirectedGraph):
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.indexing_source_must_be_simple_undirected_graph",
            message="graph must be a SimpleUndirectedGraph",
        )
    try:
        vertex_count = len(graph.vertices)
    except (AttributeError, TypeError) as exc:
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.indexing_source_must_be_canonical",
            message="graph must be a canonical SimpleUndirectedGraph",
        ) from exc
    if vertex_count > MAX_INDEXED_SIMPLE_GRAPH_VERTICES:
        raise OperationResourceAdmissionError(
            location=("graph", "vertices"),
            code="graph.indexing_vertex_count_exceeds_indexed_bound",
            message=(
                "graph indexing supports at most "
                f"{MAX_INDEXED_SIMPLE_GRAPH_VERTICES} retained map entries"
            ),
        )
    try:
        source_graph = SimpleUndirectedGraph.model_validate(
            {"vertices": graph.vertices, "edges": graph.edges},
            strict=True,
        )
    except (AttributeError, TypeError, ValidationError) as exc:
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.indexing_source_must_be_canonical",
            message="graph must be a canonical SimpleUndirectedGraph",
        ) from exc

    index_by_label = {label: index for index, label in enumerate(source_graph.vertices)}
    indexed_edges = tuple(
        (
            min(index_by_label[left], index_by_label[right]),
            max(index_by_label[left], index_by_label[right]),
        )
        for left, right in source_graph.edges
    )
    return IndexedSimpleUndirectedGraphConversion(
        source_graph=source_graph,
        indexed_graph=IndexedSimpleUndirectedGraph(
            vertex_count=vertex_count,
            edges=indexed_edges,
        ),
        label_to_index=tuple(
            (label, index) for index, label in enumerate(source_graph.vertices)
        ),
    )


def biconnected_components(graph: nx.Graph[Any]) -> tuple[frozenset[Any], ...]:
    """Return the biconnected vertex components of a simple graph."""

    from jacobian.math.graphs import _networkx

    return _networkx.biconnected_components(graph)


def strongly_connected_components(
    graph: nx.DiGraph[Any],
) -> tuple[frozenset[Any], ...]:
    """Return the strongly connected components of a simple digraph."""

    from jacobian.math.graphs import _networkx

    return _networkx.strongly_connected_components(graph)


def triangle_count(graph: nx.Graph[Any]) -> int:
    """Count the triangles in an undirected simple graph."""

    from jacobian.math.graphs import _networkx

    return _networkx.triangle_count(graph)


def diameter(graph: nx.Graph[Any]) -> int:
    """Return graph diameter, requiring a nonempty connected graph."""

    from jacobian.math.graphs import _networkx

    return _networkx.diameter(graph)


def radius(graph: nx.Graph[Any]) -> int:
    """Return graph radius, requiring a nonempty connected graph."""

    from jacobian.math.graphs import _networkx

    return _networkx.radius(graph)


def is_eulerian(graph: nx.Graph[Any]) -> bool:
    """Return whether the graph has an Eulerian circuit."""

    from jacobian.math.graphs import _networkx

    return _networkx.is_eulerian(graph)


def explicit_graph(
    vertices: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
) -> SimpleUndirectedGraph:
    """Return the immutable canonical graph for explicit graph components."""

    return SimpleUndirectedGraph(
        vertices=tuple(sorted(vertices)),
        edges=tuple(
            sorted(
                (left, right) if left < right else (right, left)
                for left, right in edges
            )
        ),
    )


def compose_graphs(
    operation: GraphCompositionOperation,
    left: SimpleUndirectedGraph,
    right: SimpleUndirectedGraph | None = None,
) -> SimpleUndirectedGraph:
    """Apply one composition to immutable graph values through NetworkX."""

    from jacobian.math.graphs import _networkx

    return _networkx.compose_graphs(operation, left, right)
