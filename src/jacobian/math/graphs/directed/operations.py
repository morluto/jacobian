"""Domain-owned directed graph operations."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import networkx as nx

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.directed._models import (
    MAX_DIRECTED_OPERATION_EDGES,
    MAX_DIRECTED_OPERATION_VERTICES,
    AcyclicOrderResult,
    CondensationEdge,
    CondensationResult,
    DagLongestPathResult,
    DirectedGraph,
    ReachabilityResult,
    StronglyConnectedComponentsResult,
)


def _build_digraph(graph: DirectedGraph) -> nx.DiGraph[int]:
    g: nx.DiGraph[Any] = nx.DiGraph()
    g.add_nodes_from(range(graph.vertex_count))
    for source, target in graph.edges:
        g.add_edge(source, target)
    return g


def _admit_directed_graph(graph: DirectedGraph) -> None:
    if type(graph.vertex_count) is not int or graph.vertex_count < 1:
        raise OperationDomainValidationError(
            location=("graph", "vertex_count"),
            code="graph.invalid_vertex_count",
            message="vertex count must be a positive integer",
        )
    if graph.vertex_count > MAX_DIRECTED_OPERATION_VERTICES:
        raise OperationDomainValidationError(
            location=("graph", "vertex_count"),
            code="graph.directed_vertex_budget_exceeded",
            message=(
                "directed graph operation supports at most "
                f"{MAX_DIRECTED_OPERATION_VERTICES} vertices"
            ),
        )
    if not isinstance(graph.edges, tuple):
        raise OperationDomainValidationError(
            location=("graph", "edges"),
            code="graph.invalid_directed_edges",
            message="native graph edges must be an immutable tuple",
        )
    if len(graph.edges) > MAX_DIRECTED_OPERATION_EDGES:
        raise OperationDomainValidationError(
            location=("graph", "edges"),
            code="graph.directed_edge_budget_exceeded",
            message=(
                "directed graph operation supports at most "
                f"{MAX_DIRECTED_OPERATION_EDGES} edges"
            ),
        )

    try:
        if any(not isinstance(edge, tuple) or len(edge) != 2 for edge in graph.edges):
            raise ValueError("native edges must be integer pairs")
        DirectedGraph.model_validate(vars(graph), strict=True)
    except ValueError as error:
        raise OperationDomainValidationError(
            location=("graph", "edges"),
            code="graph.invalid_directed_edges",
            message=str(error),
        ) from error


def reachability(graph: DirectedGraph, source: int) -> ReachabilityResult:
    """Determine which vertices are reachable from the source vertex.

    A vertex is reachable if there is a directed path from source to that
    vertex. The source itself is always considered reachable.
    """
    _admit_directed_graph(graph)
    if type(source) is not int or not 0 <= source < graph.vertex_count:
        raise OperationDomainValidationError(
            location=("source",),
            code="graph.source_must_be_in_0_graph_vertex_count_1",
            message="source must be in 0..graph.vertex_count-1",
        )
    g = _build_digraph(graph)
    descendants = nx.descendants(g, source)
    reachable = frozenset(descendants) | {source}
    unreachable = frozenset(range(graph.vertex_count)) - reachable
    return ReachabilityResult._from_kernel(
        graph=graph,
        source=source,
        reachable=tuple(sorted(reachable)),
        unreachable=tuple(sorted(unreachable)),
    )


def strongly_connected_components(
    graph: DirectedGraph,
) -> StronglyConnectedComponentsResult:
    """Partition the graph into strongly connected components.

    Components are returned in the order NetworkX yields them; each
    component's vertices are sorted for determinism.
    """
    _admit_directed_graph(graph)
    g = _build_digraph(graph)
    sccs = list(nx.strongly_connected_components(g))
    components = tuple(tuple(sorted(component)) for component in sccs)
    return StronglyConnectedComponentsResult._from_kernel(
        graph=graph,
        component_count=len(components),
        components=components,
    )


def condensation(graph: DirectedGraph) -> CondensationResult:
    """Compute the condensation of the graph.

    The condensation is the DAG whose vertices are the strongly connected
    components of the original graph. Condensation vertex ``i`` corresponds to
    the ``i``-th strongly connected component returned by NetworkX (and
    reported in the ``components`` field).
    """
    _admit_directed_graph(graph)
    g = _build_digraph(graph)
    sccs = list(nx.strongly_connected_components(g))
    condensation = nx.condensation(g, sccs)

    components = tuple(tuple(sorted(component)) for component in sccs)

    edges: list[CondensationEdge] = [
        CondensationEdge(source=u, target=v) for u, v in condensation.edges()
    ]
    edges.sort(key=lambda e: (e.source, e.target))

    return CondensationResult._from_kernel(
        graph=graph,
        vertex_count=len(sccs),
        components=components,
        edges=tuple(edges),
    )


def acyclic_order(graph: DirectedGraph) -> AcyclicOrderResult:
    """Compute a topological ordering of a directed acyclic graph.

    A cyclic graph is a typed ``acyclic=false`` outcome, not a host failure.
    """
    _admit_directed_graph(graph)
    g = _build_digraph(graph)
    if not nx.is_directed_acyclic_graph(g):
        return AcyclicOrderResult._from_kernel(graph=graph, acyclic=False, order=())
    return AcyclicOrderResult._from_kernel(
        graph=graph,
        acyclic=True,
        order=tuple(nx.topological_sort(g)),
    )


def dag_longest_path(graph: DirectedGraph) -> DagLongestPathResult:
    """Compute the exact longest directed simple path in a DAG.

    A cyclic graph yields a typed ``NOT_APPLICABLE`` outcome, not a host
    error.  For a DAG the exact maximum edge count and a canonical path
    witness are returned.  Ties between maximizers are broken by choosing
    the lexicographically least path vertex sequence.
    """
    _admit_directed_graph(graph)
    g = _build_digraph(graph)
    if not nx.is_directed_acyclic_graph(g):
        return DagLongestPathResult._from_kernel(
            status="NOT_APPLICABLE",
            maximum_edge_count=0,
            path=(),
            source=graph,
        )
    topo_order = list(nx.topological_sort(g))

    # For equally long suffixes, the first distinct successor determines
    # the lexicographic order. Reconstruct just the winning path.
    lengths: dict[int, int] = {}
    successors: dict[int, int] = {}
    for vertex in reversed(topo_order):
        next_vertex = min(
            g.successors(vertex), key=lambda w: (-lengths[w], w), default=None
        )
        if next_vertex is None:
            lengths[vertex] = 0
        else:
            successors[vertex] = next_vertex
            lengths[vertex] = 1 + lengths[next_vertex]

    first = min(topo_order, key=lambda v: (-lengths[v], v))
    path = [first]
    while path[-1] in successors:
        path.append(successors[path[-1]])
    return DagLongestPathResult._from_kernel(
        status="ACYCLIC",
        maximum_edge_count=lengths[first],
        path=tuple(path),
        source=graph,
    )


def _partition_has_order(components: tuple[tuple[int, ...], ...], order: int) -> bool:
    return len(components) <= order and sum(map(len, components)) == order


def verify_reachability(claim: ReachabilityResult) -> bool:
    """Check the source-bound reachability partition without trusting summaries."""
    try:
        _admit_directed_graph(claim.graph)
        if len(claim.reachable) + len(claim.unreachable) != claim.graph.vertex_count:
            return False
        ReachabilityResult.model_validate(vars(claim), strict=True)
        g = _build_digraph(claim.graph)
        reachable = frozenset(nx.descendants(g, claim.source)) | {claim.source}
        unreachable = frozenset(g.nodes) - reachable
        return claim.reachable == tuple(
            sorted(reachable)
        ) and claim.unreachable == tuple(sorted(unreachable))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def verify_strongly_connected_components(
    claim: StronglyConnectedComponentsResult,
) -> bool:
    """Check that the retained components are exactly the graph's SCCs."""
    try:
        _admit_directed_graph(claim.graph)
        if not _partition_has_order(claim.components, claim.graph.vertex_count):
            return False
        StronglyConnectedComponentsResult.model_validate(vars(claim), strict=True)
        expected = {
            frozenset(component)
            for component in nx.strongly_connected_components(
                _build_digraph(claim.graph)
            )
        }
        actual = {frozenset(component) for component in claim.components}
        return actual == expected and claim.component_count == len(expected)
    except (AttributeError, TypeError, ValueError):
        return False


def verify_condensation(claim: CondensationResult) -> bool:
    """Check SCC components and the exact edge relation of a condensation."""
    try:
        _admit_directed_graph(claim.graph)
        if len(claim.edges) > len(claim.graph.edges) or not _partition_has_order(
            claim.components, claim.graph.vertex_count
        ):
            return False
        if any(
            type(e.source) is not int or type(e.target) is not int for e in claim.edges
        ):
            return False
        CondensationResult.model_validate(vars(claim), strict=True)
        graph = _build_digraph(claim.graph)
        expected_components = tuple(nx.strongly_connected_components(graph))
        actual_by_vertex = {
            vertex: index
            for index, component in enumerate(claim.components)
            for vertex in component
        }
        expected_sets = {frozenset(component) for component in expected_components}
        actual_sets = {frozenset(component) for component in claim.components}
        if actual_sets != expected_sets or claim.vertex_count != len(expected_sets):
            return False
        expected_edges = {
            (actual_by_vertex[source], actual_by_vertex[target])
            for source, target in claim.graph.edges
            if actual_by_vertex[source] != actual_by_vertex[target]
        }
        actual_edges = {(edge.source, edge.target) for edge in claim.edges}
        return actual_edges == expected_edges
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def verify_acyclic_order(claim: AcyclicOrderResult) -> bool:
    """Check the DAG status and topological-order relation of a claim."""
    try:
        _admit_directed_graph(claim.graph)
        if len(claim.order) > claim.graph.vertex_count:
            return False
        AcyclicOrderResult.model_validate(vars(claim), strict=True)
        graph = _build_digraph(claim.graph)
        is_acyclic = nx.is_directed_acyclic_graph(graph)
        if claim.acyclic != is_acyclic:
            return False
        if not is_acyclic:
            return claim.order == ()
        position = {vertex: index for index, vertex in enumerate(claim.order)}
        return all(
            position[source] < position[target] for source, target in claim.graph.edges
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def verify_dag_longest_path(claim: DagLongestPathResult) -> bool:
    """Check DAG-path validity and the claimed maximum edge count."""
    try:
        _admit_directed_graph(claim.source)
        if len(claim.path) > claim.source.vertex_count:
            return False
        DagLongestPathResult.model_validate(vars(claim), strict=True)
        graph = _build_digraph(claim.source)
        is_acyclic = nx.is_directed_acyclic_graph(graph)
        if claim.status == "NOT_APPLICABLE":
            return not is_acyclic and claim.maximum_edge_count == 0 and claim.path == ()
        if not is_acyclic or not claim.path:
            return False
        if any(
            (source, target) not in graph.edges
            for source, target in pairwise(claim.path)
        ):
            return False
        return claim.maximum_edge_count == nx.dag_longest_path_length(graph)
    except (AttributeError, KeyError, TypeError, ValueError, nx.NetworkXError):
        return False


__all__ = [
    "acyclic_order",
    "condensation",
    "dag_longest_path",
    "reachability",
    "strongly_connected_components",
    "verify_acyclic_order",
    "verify_condensation",
    "verify_dag_longest_path",
    "verify_reachability",
    "verify_strongly_connected_components",
]
