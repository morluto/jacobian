"""Domain functions for graph morphism operations."""

from __future__ import annotations

from dataclasses import dataclass

from jacobian._execution import (
    OperationWorkLedger,
    request_checkpoint,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.graphs._labels import _graph_label_characters
from jacobian.math.graphs.morphisms._models import (
    MAX_CYCLE_SEARCH_PATHS,
    MAX_SUBGRAPH_CANDIDATE_CHECKS,
    MORPHISM_MAX_VERTICES,
    FixedLengthCycleResult,
    GraphHomomorphism,
    GraphHomomorphismObstruction,
    GraphVertexMap,
    HomomorphismCheckResult,
    SubgraphPatternFindResult,
    _first_homomorphism_obstruction,
    _validate_cycle_witness,
    _validate_embedding_witness,
)
from jacobian.math.graphs.values import (
    MAX_ENCODED_SIMPLE_GRAPH_EDGES,
    MAX_ENCODED_SIMPLE_GRAPH_VERTICES,
    SimpleUndirectedGraph,
)

__all__ = [
    "fixed_length_cycle",
    "homomorphism_check",
    "subgraph_pattern_find",
    "verify_fixed_length_cycle",
    "verify_homomorphism_check",
    "verify_subgraph_pattern_find",
]

MAX_MORPHISM_RETAINED_LABEL_CHARACTERS = 10_000_000
_WITNESS_PRESOLVE_WORK = 1_024


def _reject_retained_labels(location: tuple[str, ...]) -> None:
    raise OperationDomainValidationError(
        location=location,
        code="graph.morphism.retained_labels_exceed_bound",
        message="morphism result exceeds the retained label-character bound",
    )


def _admit_cycle_request(graph: SimpleUndirectedGraph, length: int) -> None:
    """Admit the cross-field search and retained-result envelope."""
    if type(length) is not int or length < 3:
        raise OperationDomainValidationError(
            location=("length",),
            code="graph.cycle.length_bound",
            message="cycle length must be an integer of at least 3",
        )
    n = len(graph.vertices)
    if n > MORPHISM_MAX_VERTICES:
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.cycle.vertex_bound",
            message=f"graph must have at most {MORPHISM_MAX_VERTICES} vertices",
        )
    if length > n:
        raise OperationDomainValidationError(
            location=("length",),
            code="graph.cycle.length_bound",
            message="cycle length must not exceed the vertex count",
        )
    _admit_cycle_retained(graph, length)


def _admit_complete_cycle_search(adjacency: tuple[set[int], ...], length: int) -> None:
    """Admit every charged DFS prefix needed for a negative decision."""

    # DFS starts at the smallest vertex, so each undirected edge supplies
    # only one first extension. Later steps cannot revisit the previous
    # vertex or any of the other vertices already in this path.
    forward_neighbors = max(0, max(map(len, adjacency), default=0) - 1)
    paths_at_depth = sum(map(len, adjacency)) // 2
    work = 0
    for depth in range(1, length):
        work += paths_at_depth
        if work > MAX_CYCLE_SEARCH_PATHS:
            raise OperationResourceAdmissionError(
                location=("length",),
                code="graph.cycle.search_bound",
                message=(
                    "complete fixed-length cycle search exceeds the "
                    f"{MAX_CYCLE_SEARCH_PATHS}-path work budget"
                ),
            )
        paths_at_depth *= min(forward_neighbors, len(adjacency) - depth - 1)


def _admit_cycle_retained(graph: SimpleUndirectedGraph, length: int) -> None:
    """Admit the source and witness representation without replaying search work."""
    largest_label = max((len(vertex) for vertex in graph.vertices), default=0)
    if (
        _graph_label_characters(graph) + length * largest_label
        > MAX_MORPHISM_RETAINED_LABEL_CHARACTERS
    ):
        _reject_retained_labels(("graph",))


def _admit_homomorphism_request(vertex_map: GraphVertexMap) -> None:
    """Admit one source map and its largest possible retained obstruction."""

    labels = vertex_map.source_graph.vertices + vertex_map.target_graph.vertices
    retained = (
        _graph_label_characters(vertex_map.source_graph)
        + _graph_label_characters(vertex_map.target_graph)
        + sum(
            len(row.source_vertex) + len(row.target_vertex) for row in vertex_map.rows
        )
        + 4 * max((len(label) for label in labels), default=0)
    )
    if retained > MAX_MORPHISM_RETAINED_LABEL_CHARACTERS:
        _reject_retained_labels(("vertex_map",))


def _admit_subgraph_request(
    pattern: SimpleUndirectedGraph, host: SimpleUndirectedGraph
) -> None:
    """Admit the cross-field search and retained-result envelope."""
    pattern_size = len(pattern.vertices)
    if pattern_size > MORPHISM_MAX_VERTICES:
        raise OperationDomainValidationError(
            location=("pattern",),
            code="graph.subgraph.pattern_vertex_bound",
            message=f"pattern must have at most {MORPHISM_MAX_VERTICES} vertices",
        )
    if pattern_size > len(host.vertices):
        raise OperationDomainValidationError(
            location=("pattern",),
            code="graph.subgraph.pattern_size_bound",
            message="pattern must not have more vertices than the host",
        )
    _admit_subgraph_retained(pattern, host)


def _admit_subgraph_retained(
    pattern: SimpleUndirectedGraph, host: SimpleUndirectedGraph
) -> None:
    """Admit the source and embedding representation without replaying search work."""
    pattern_size = len(pattern.vertices)
    largest_host_label = max((len(vertex) for vertex in host.vertices), default=0)
    retained = (
        _graph_label_characters(pattern)
        + _graph_label_characters(host)
        + pattern_size * largest_host_label
    )
    if retained > MAX_MORPHISM_RETAINED_LABEL_CHARACTERS:
        _reject_retained_labels(("pattern", "host"))


def homomorphism_check(vertex_map: GraphVertexMap) -> HomomorphismCheckResult:
    _admit_homomorphism_request(vertex_map)
    obstruction = _first_homomorphism_obstruction(vertex_map)
    if obstruction is None:
        return HomomorphismCheckResult._from_kernel(
            status="HOMOMORPHISM",
            homomorphism=GraphHomomorphism(vertex_map=vertex_map),
        )
    source_edge, image_vertices = obstruction
    return HomomorphismCheckResult._from_kernel(
        status="EDGE_IMAGE_NOT_EDGE",
        obstruction=GraphHomomorphismObstruction(
            vertex_map=vertex_map,
            source_edge=source_edge,
            image_vertices=image_vertices,
        ),
    )


def verify_homomorphism_check(claim: HomomorphismCheckResult) -> bool:
    """Verify a serialized homomorphism decision against its retained map."""
    try:
        if claim.status == "HOMOMORPHISM":
            if claim.homomorphism is None:
                return False
            vertex_map = claim.homomorphism.vertex_map
        else:
            if claim.obstruction is None:
                return False
            vertex_map = claim.obstruction.vertex_map
        return homomorphism_check(vertex_map) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False


def _label_adjacency(
    vertices: tuple[str, ...], edges: tuple[tuple[str, str], ...]
) -> tuple[set[int], ...]:
    """Map labels to indices and build integer adjacency for search."""
    index = {label: i for i, label in enumerate(vertices)}
    n = len(vertices)
    adj: list[set[int]] = [set() for _ in range(n)]
    for u_label, v_label in edges:
        u = index[u_label]
        v = index[v_label]
        adj[u].add(v)
        adj[v].add(u)
    return tuple(adj)


def _decide_cycle_indices(
    graph: SimpleUndirectedGraph, length: int
) -> tuple[int, ...] | None:
    """Continue the witness search in place once its exhaustive bound is admitted."""
    adj = _label_adjacency(graph.vertices, graph.edges)
    n = len(adj)
    ledger = OperationWorkLedger(MAX_CYCLE_SEARCH_PATHS)
    presolve_limit = min(_WITNESS_PRESOLVE_WORK, ledger.limit)
    request_checkpoint("before fixed-length cycle search")

    # To avoid reporting rotations, fix the smallest vertex of the cycle as the
    # start and restrict every other vertex to be strictly larger than the
    # start; within that, the path may visit any eligible larger neighbor.  The
    # closing edge from the last vertex back to the start completes the cycle.
    path: list[int] = []

    def dfs(start: int, last: int) -> bool:
        if len(path) == length:
            return start in adj[last]
        for nxt in range(start + 1, n):
            if nxt not in adj[last] or nxt in path:
                continue
            if ledger.consumed == presolve_limit:
                _admit_complete_cycle_search(adj, length)
            ledger.charge()
            if ledger.consumed % 1024 == 0:
                request_checkpoint("during fixed-length cycle search")
            path.append(nxt)
            if dfs(start, nxt):
                return True
            path.pop()
        return False

    for start in range(n):
        path = [start]
        if dfs(start, start):
            return tuple(path)
    return None


def fixed_length_cycle(
    graph: SimpleUndirectedGraph, length: int
) -> FixedLengthCycleResult:
    """Decide whether ``graph`` contains a simple cycle of length ``length``.

    Returns ``EXISTS`` with one ordered cycle witness (a sequence of vertex
    labels whose consecutive vertices and the last-to-first vertex are edges)
    or ``DOES_NOT_EXIST`` after exhaustive bounded search.  The witness cycle is
    a subgraph and may have chords; this is distinct from girth (shortest
    cycle) and from Hamiltonicity (spanning).
    """
    _admit_cycle_request(graph, length)
    k = length
    found = _decide_cycle_indices(graph, k)
    request_checkpoint("before fixed-length cycle result construction")
    if found is not None:
        return FixedLengthCycleResult._from_kernel(
            graph=graph,
            decision="EXISTS",
            length=k,
            cycle=tuple(graph.vertices[i] for i in found),
        )
    return FixedLengthCycleResult._from_kernel(
        graph=graph,
        decision="DOES_NOT_EXIST",
        length=k,
        cycle=(),
    )


def _claim_graph_characters(graph: SimpleUndirectedGraph) -> int | None:
    """Count retained labels for a valid bounded native graph."""
    if (
        type(graph) is not SimpleUndirectedGraph
        or type(getattr(graph, "vertices", None)) is not tuple
        or len(graph.vertices) > MAX_ENCODED_SIMPLE_GRAPH_VERTICES
        or type(getattr(graph, "edges", None)) is not tuple
        or len(graph.edges) > MAX_ENCODED_SIMPLE_GRAPH_EDGES
    ):
        return None
    if any(type(v) is not str for v in graph.vertices) or any(
        type(edge) is not tuple
        or len(edge) != 2
        or type(edge[0]) is not str
        or type(edge[1]) is not str
        for edge in graph.edges
    ):
        return None
    # The graph alone already appears in the retained value. Check its
    # character cost before validating Unicode or hashing its labels.
    characters = _graph_label_characters(graph)
    if characters > MAX_MORPHISM_RETAINED_LABEL_CHARACTERS:
        return None
    SimpleUndirectedGraph.model_validate(vars(graph), strict=True)
    return characters


def _claim_witness_fits(
    witness: tuple[str, ...], size: int, graph_characters: int
) -> bool:
    """Admit the supplied labels before checking membership or uniqueness."""
    return (
        len(witness) == size
        and all(type(label) is str for label in witness)
        and graph_characters + sum(map(len, witness))
        <= MAX_MORPHISM_RETAINED_LABEL_CHARACTERS
    )


def verify_fixed_length_cycle(claim: FixedLengthCycleResult) -> bool:
    """Verify a serialized cycle decision and its optional witness."""
    try:
        if (
            type(claim) is not FixedLengthCycleResult
            or not {"graph", "decision", "length", "cycle"} <= vars(claim).keys()
            or type(claim.decision) is not str
            or type(claim.length) is not int
            or claim.length < 3
            or type(claim.cycle) is not tuple
        ):
            return False
        graph_characters = _claim_graph_characters(claim.graph)
        if graph_characters is None or claim.length > len(claim.graph.vertices):
            return False
        if claim.decision == "EXISTS":
            if not _claim_witness_fits(claim.cycle, claim.length, graph_characters):
                return False
            _validate_cycle_witness(
                claim.cycle,
                claim.length,
                set(claim.graph.vertices),
                set(claim.graph.edges),
            )
            return True
        if claim.decision != "DOES_NOT_EXIST" or claim.cycle:
            return False
        _admit_cycle_request(claim.graph, claim.length)
        return _decide_cycle_indices(claim.graph, claim.length) is None
    except OperationResourceAdmissionError:
        raise
    except (TypeError, ValueError):
        return False


def _candidate_preserves_pattern_edges(
    candidate_idx: int,
    pattern_idx: int,
    pattern_adj: tuple[tuple[int, ...], ...],
    vertex_map_idx: list[int],
    host_adj: tuple[set[int], ...],
) -> bool:
    for neighbor_idx in pattern_adj[pattern_idx]:
        mapped_idx = vertex_map_idx[neighbor_idx]
        if mapped_idx != -1 and mapped_idx not in host_adj[candidate_idx]:
            return False
    return True


@dataclass(frozen=True)
class _SubgraphSearchPlan:
    pattern_order: tuple[int, ...]
    pattern_adjacency: tuple[tuple[int, ...], ...]
    candidate_domains: tuple[tuple[int, ...], ...]
    host_adjacency: tuple[set[int], ...]


def _build_subgraph_search_plan(
    pattern_vertices: tuple[str, ...],
    pattern_edges: tuple[tuple[str, str], ...],
    host_vertices: tuple[str, ...],
    host_edges: tuple[tuple[str, str], ...],
) -> _SubgraphSearchPlan:
    """Build the degree-filtered plan shared by presolve and full search."""

    # Normalize host labels to indices once, as the cycle kernel does: the
    # assignment-count admission bounds search paths, so every per-check
    # cost must be index work rather than label-length-dependent string
    # comparisons, which long shared-prefix labels would multiply into an
    # unbounded admitted run.
    host_adj = _label_adjacency(host_vertices, host_edges)
    pattern_adj = _label_adjacency(pattern_vertices, pattern_edges)
    pattern_order = tuple(
        sorted(range(len(pattern_adj)), key=lambda i: -len(pattern_adj[i]))
    )
    candidate_domains = tuple(
        tuple(
            host_idx
            for host_idx, neighbors in enumerate(host_adj)
            if len(neighbors) >= len(pattern_adj[pattern_idx])
        )
        for pattern_idx in range(len(pattern_adj))
    )
    return _SubgraphSearchPlan(
        pattern_order=pattern_order,
        pattern_adjacency=tuple(tuple(sorted(row)) for row in pattern_adj),
        candidate_domains=candidate_domains,
        host_adjacency=host_adj,
    )


def _admit_complete_subgraph_search(plan: _SubgraphSearchPlan) -> None:
    """Admit every candidate scan in the degree-filtered search plan."""

    partial_assignments = 1
    work = 0
    for depth, pattern_index in enumerate(plan.pattern_order):
        domain_size = len(plan.candidate_domains[pattern_index])
        work += partial_assignments * domain_size
        if work > MAX_SUBGRAPH_CANDIDATE_CHECKS:
            raise OperationResourceAdmissionError(
                location=("pattern", "host"),
                code="graph.subgraph.search_bound",
                message=(
                    "complete subgraph-pattern search exceeds the "
                    f"{MAX_SUBGRAPH_CANDIDATE_CHECKS}-candidate work budget"
                ),
            )
        # Domains are nested in search order (decreasing degree threshold).
        # Every previous image consumes one of this row's candidates.
        partial_assignments *= domain_size - depth


def _decide_subgraph_embedding(
    pattern: SimpleUndirectedGraph, host: SimpleUndirectedGraph
) -> tuple[int, ...] | None:
    """Run a bounded witness presolve, then an admitted complete search."""

    plan = _build_subgraph_search_plan(
        pattern.vertices, pattern.edges, host.vertices, host.edges
    )
    # For nested domains Hall's condition is exactly the prefix size test.
    if any(
        len(plan.candidate_domains[index]) <= depth
        for depth, index in enumerate(plan.pattern_order)
    ):
        return None
    ledger = OperationWorkLedger(MAX_SUBGRAPH_CANDIDATE_CHECKS)
    presolve_limit = min(_WITNESS_PRESOLVE_WORK, ledger.limit)
    request_checkpoint("before subgraph-pattern search")
    images = [-1] * len(plan.pattern_order)
    used: set[int] = set()

    def extend(position: int) -> bool:
        if position == len(plan.pattern_order):
            return True
        pattern_index = plan.pattern_order[position]
        for host_index in plan.candidate_domains[pattern_index]:
            if ledger.consumed == presolve_limit:
                _admit_complete_subgraph_search(plan)
            ledger.charge()
            if ledger.consumed % 1024 == 0:
                request_checkpoint("during subgraph-pattern search")
            if host_index in used or not _candidate_preserves_pattern_edges(
                host_index,
                pattern_index,
                plan.pattern_adjacency,
                images,
                plan.host_adjacency,
            ):
                continue
            images[pattern_index] = host_index
            used.add(host_index)
            if extend(position + 1):
                return True
            used.remove(host_index)
            images[pattern_index] = -1
        return False

    return tuple(images) if extend(0) else None


def subgraph_pattern_find(
    pattern: SimpleUndirectedGraph, host: SimpleUndirectedGraph
) -> SubgraphPatternFindResult:
    """Find an injective edge-preserving embedding of ``pattern`` in ``host``.

    Ordinary (non-induced) subgraph containment: an injective map from pattern
    vertices to host vertices such that every pattern edge maps to a host edge.
    Returns ``EXISTS`` with one witness vertex map (ordered by pattern vertex
    order) or ``DOES_NOT_EXIST`` after exhaustive bounded search.
    """
    _admit_subgraph_request(pattern, host)
    found = _decide_subgraph_embedding(pattern, host)
    request_checkpoint("before subgraph-pattern result construction")
    if found is not None:
        return SubgraphPatternFindResult._from_kernel(
            pattern=pattern,
            host=host,
            decision="EXISTS",
            vertex_map=tuple(host.vertices[i] for i in found),
        )
    return SubgraphPatternFindResult._from_kernel(
        pattern=pattern,
        host=host,
        decision="DOES_NOT_EXIST",
        vertex_map=(),
    )


def verify_subgraph_pattern_find(claim: SubgraphPatternFindResult) -> bool:
    """Verify a serialized embedding decision and its optional witness."""
    try:
        if (
            type(claim) is not SubgraphPatternFindResult
            or not {"pattern", "host", "decision", "vertex_map"} <= vars(claim).keys()
            or type(claim.decision) is not str
            or type(claim.vertex_map) is not tuple
        ):
            return False
        pattern_characters = _claim_graph_characters(claim.pattern)
        host_characters = _claim_graph_characters(claim.host)
        if pattern_characters is None or host_characters is None:
            return False
        if claim.decision == "EXISTS":
            if not _claim_witness_fits(
                claim.vertex_map,
                len(claim.pattern.vertices),
                pattern_characters + host_characters,
            ):
                return False
            _validate_embedding_witness(claim.pattern, claim.host, claim.vertex_map)
            return True
        if claim.decision != "DOES_NOT_EXIST" or claim.vertex_map:
            return False
        _admit_subgraph_request(claim.pattern, claim.host)
        return _decide_subgraph_embedding(claim.pattern, claim.host) is None
    except OperationResourceAdmissionError:
        raise
    except (TypeError, ValueError):
        return False
