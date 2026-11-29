"""Minimum edge partitions into simple paths."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import NoReturn

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.path_decomposition._models import (
    MAX_VERTICES,
    PathDecompositionResult,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph

__all__ = ["compute_minimum_path_decomposition", "verify_path_decomposition"]

MAX_SEARCH_STATES = 1_000_000
MAX_CANDIDATE_EDGE_INCIDENCES = 1_000_000


@dataclass(frozen=True, slots=True)
class _PathSearchPlan:
    cyclic_adjacency: dict[str, set[str]]
    tree_paths: tuple[tuple[str, ...], ...]


def _tree_paths(
    component: set[str], adjacency: dict[str, set[str]]
) -> list[tuple[str, ...]]:
    """Pair incident edges, leaving one path endpoint at each odd vertex."""
    successor: dict[tuple[str, str], str] = {}
    endpoints: set[tuple[str, str]] = set()
    for vertex in component:
        neighbors = sorted(adjacency[vertex])
        if len(neighbors) % 2:
            endpoints.add((vertex, neighbors.pop()))
        for index in range(0, len(neighbors), 2):
            left, right = neighbors[index : index + 2]
            successor[vertex, left] = right
            successor[vertex, right] = left

    paths = []
    for start, neighbor in sorted(endpoints):
        if (start, neighbor) not in endpoints:
            continue
        path = [start, neighbor]
        # A trail following these pairings cannot close or revisit a vertex
        # in a tree. Its other end is a different unmatched incidence.
        while (following := successor.get((path[-1], path[-2]))) is not None:
            path.append(following)
        endpoints.remove((start, neighbor))
        endpoints.remove((path[-1], path[-2]))
        paths.append(tuple(path))
    return paths


def _reject(code: str, message: str) -> NoReturn:
    raise OperationDomainValidationError(
        location=("graph",), code=f"path_decomposition.{code}", message=message
    )


def _admit_graph(graph: SimpleUndirectedGraph) -> _PathSearchPlan:
    """Admit representation and estimate search work without enumerating paths."""
    if not isinstance(graph, SimpleUndirectedGraph):
        _reject("invalid_graph", "graph must be a simple undirected graph")
    vertex_count = len(graph.vertices)
    if vertex_count > MAX_VERTICES:
        _reject("too_many_vertices", f"at most {MAX_VERTICES} vertices are supported")
    if len(graph.edges) > vertex_count * (vertex_count - 1) // 2:
        _reject("invalid_graph", "a simple graph cannot have this many edges")
    try:
        SimpleUndirectedGraph.model_validate(dict(graph), strict=True)
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=("graph",),
            code="path_decomposition.invalid_graph",
            message="the source must be a canonical simple graph",
        ) from exc
    adjacency: dict[str, set[str]] = {v: set() for v in graph.vertices}
    for left, right in graph.edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    # Components contribute independently to the minimum. Only cyclic
    # components need candidate enumeration and residual search.
    cyclic_adjacency: dict[str, set[str]] = {}
    tree_paths: list[tuple[str, ...]] = []
    unseen = set(graph.vertices)
    path_bound = 0
    while unseen:
        component = {unseen.pop()}
        frontier = list(component)
        while frontier:
            vertex = frontier.pop()
            for neighbor in adjacency[vertex] & unseen:
                unseen.remove(neighbor)
                component.add(neighbor)
                frontier.append(neighbor)
        if sum(len(adjacency[v]) for v in component) == 2 * (len(component) - 1):
            tree_paths.extend(_tree_paths(component, adjacency))
            continue
        cyclic_adjacency.update((v, adjacency[v]) for v in component)
        maximum_degree = max(len(adjacency[vertex]) for vertex in component)
        walks_at_length = len(component) * maximum_degree
        for _length in range(2, len(component) + 1):
            path_bound += walks_at_length
            if path_bound > MAX_SEARCH_STATES:
                break
            walks_at_length *= max(maximum_degree - 1, 0)
        if path_bound > MAX_SEARCH_STATES:
            break
    if path_bound > MAX_SEARCH_STATES:
        _reject(
            "search_work_bound",
            "the exact path search exceeds its bounded work envelope",
        )
    return _PathSearchPlan(
        cyclic_adjacency=cyclic_adjacency,
        tree_paths=tuple(sorted(tree_paths)),
    )


def compute_minimum_path_decomposition(
    graph: SimpleUndirectedGraph,
) -> PathDecompositionResult:
    """Return the exact minimum path number and a realizing partition.

    The path number p(G) is the minimum number of edge-disjoint simple
    paths whose union is E(G). Tree components attain the odd-degree bound;
    cyclic components use bounded exact search.
    """
    plan = _admit_graph(graph)
    if not plan.cyclic_adjacency:
        return PathDecompositionResult._from_kernel(
            graph=graph, path_count=len(plan.tree_paths), paths=plan.tree_paths
        )

    candidate_sets, candidate_incidences = _find_all_simple_paths(
        plan.cyclic_adjacency, candidate_limit=MAX_SEARCH_STATES
    )
    candidates = tuple(
        sorted(
            candidate_sets,
            key=lambda path: (-len(path), tuple(sorted(path))),
        )
    )
    edge_set = frozenset(
        edge for edge in graph.edges if edge[0] in plan.cyclic_adjacency
    )
    best = _minimum_cover(
        edge_set,
        candidates,
        candidate_incidences=candidate_incidences,
        candidate_checks_bound=MAX_SEARCH_STATES,
    )

    if best is None:
        raise RuntimeError("single-edge paths did not realize an admitted graph")

    path_vertices = (
        *plan.tree_paths,
        *(tuple(_path_to_vertices(path_edges)) for path_edges in best),
    )
    return PathDecompositionResult._from_kernel(
        graph=graph,
        path_count=len(path_vertices),
        paths=path_vertices,
    )


def verify_path_decomposition(claim: PathDecompositionResult) -> bool:
    """Check a claimed edge-path partition without any optimality search.

    Verifies each path is simple, uses source vertices, and the paths
    partition the source edge set exactly once. Minimum-count optimality
    remains the producer's outcome and is not re-established here.
    """
    from itertools import pairwise

    if claim.path_count != len(claim.paths):
        return False
    source_edges = set(claim.graph.edges)
    used: set[tuple[str, str]] = set()
    source_vertices = set(claim.graph.vertices)
    for path in claim.paths:
        if len(path) < 2 or len(path) != len(set(path)):
            return False
        if any(vertex not in source_vertices for vertex in path):
            return False
        for left, right in pairwise(path):
            edge = (left, right) if left < right else (right, left)
            if edge not in source_edges or edge in used:
                return False
            used.add(edge)
    return used == source_edges


def _find_all_simple_paths(
    adjacency: dict[str, set[str]],
    *,
    candidate_limit: int,
) -> tuple[set[frozenset[tuple[str, str]]], int]:
    """Find all simple paths as sets of edges."""
    paths: set[frozenset[tuple[str, str]]] = set()
    enumeration_steps = [0]
    candidate_incidences = [0]
    for start in adjacency:
        _dfs_paths(
            start,
            frozenset(),
            frozenset({start}),
            adjacency,
            paths,
            candidate_limit=candidate_limit,
            enumeration_steps=enumeration_steps,
            candidate_incidences=candidate_incidences,
        )
    return paths, candidate_incidences[0]


def _dfs_paths(
    current: str,
    edges_used: frozenset[tuple[str, str]],
    vertices_visited: frozenset[str],
    adjacency: dict[str, set[str]],
    paths: set[frozenset[tuple[str, str]]],
    *,
    candidate_limit: int,
    enumeration_steps: list[int],
    candidate_incidences: list[int],
) -> None:
    enumeration_steps[0] += 1
    if enumeration_steps[0] > MAX_SEARCH_STATES:
        _reject(
            "path_enumeration_bound",
            "simple-path enumeration exceeds its bounded work envelope",
        )
    if edges_used:
        if edges_used not in paths:
            candidate_incidences[0] += len(edges_used)
            if candidate_incidences[0] > MAX_CANDIDATE_EDGE_INCIDENCES:
                _reject(
                    "candidate_materialization_bound",
                    "simple-path candidate materialization exceeds its bounded incidence envelope",
                )
            paths.add(edges_used)
        if len(paths) > candidate_limit:
            _reject(
                "search_work_bound",
                "the exact memoized residual-edge search exceeds its bounded work envelope",
            )
    for neighbor in sorted(adjacency[current]):
        if neighbor in vertices_visited:
            continue
        edge = (min(current, neighbor), max(current, neighbor))
        if edge in edges_used:
            continue
        _dfs_paths(
            neighbor,
            edges_used | {edge},
            vertices_visited | {neighbor},
            adjacency,
            paths,
            candidate_limit=candidate_limit,
            enumeration_steps=enumeration_steps,
            candidate_incidences=candidate_incidences,
        )


def _minimum_cover(
    edge_set: frozenset[tuple[str, str]],
    candidates: tuple[frozenset[tuple[str, str]], ...],
    *,
    candidate_incidences: int,
    candidate_checks_bound: int,
) -> list[frozenset[tuple[str, str]]] | None:
    """Find the minimum partition while solving each residual edge set once."""

    by_edge_lists: dict[tuple[str, str], list[frozenset[tuple[str, str]]]] = {
        edge: [] for edge in edge_set
    }
    for path in candidates:
        for edge in path:
            candidate_incidences += 1
            if candidate_incidences > MAX_CANDIDATE_EDGE_INCIDENCES:
                _reject(
                    "candidate_materialization_bound",
                    "simple-path candidate indexing exceeds its bounded incidence envelope",
                )
            by_edge_lists[edge].append(path)
    by_edge = {edge: tuple(paths) for edge, paths in by_edge_lists.items()}
    candidate_checks = 0

    @cache
    def solve(
        remaining: frozenset[tuple[str, str]],
    ) -> tuple[frozenset[tuple[str, str]], ...] | None:
        nonlocal candidate_checks
        if not remaining:
            return ()
        pivot = min(remaining)
        best: tuple[frozenset[tuple[str, str]], ...] | None = None
        for path in by_edge[pivot]:
            candidate_checks += 1
            if candidate_checks > candidate_checks_bound:
                _reject(
                    "search_work_bound",
                    "the exact memoized residual-edge search exceeds its bounded work envelope",
                )
            if not path <= remaining:
                continue
            suffix = solve(remaining - path)
            if suffix is not None and (best is None or len(suffix) + 1 < len(best)):
                best = (path, *suffix)
        return best

    result = solve(edge_set)
    return list(result) if result is not None else None


def _path_to_vertices(path_edges: frozenset[tuple[str, str]]) -> list[str]:
    if not path_edges:
        return []
    adj: dict[str, list[str]] = {}
    for a, b in sorted(path_edges):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    start = min(vertex for vertex, neighbors in adj.items() if len(neighbors) == 1)
    vertices = [start]
    current = start
    used_edges: set[tuple[str, str]] = set()
    while len(vertices) < len(path_edges) + 1:
        for neighbor in sorted(adj[current]):
            edge = (min(current, neighbor), max(current, neighbor))
            if edge not in used_edges:
                used_edges.add(edge)
                vertices.append(neighbor)
                current = neighbor
                break
    return vertices
