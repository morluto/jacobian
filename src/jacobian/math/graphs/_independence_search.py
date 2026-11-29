"""Worker search states and the evidence needed to promote a feasible set."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictInt, TypeAdapter

from jacobian._execution import BackendFailureReason, OperationBackendError
from jacobian._models import StrictModel
from jacobian.math.graphs._independence_checks import _greedy_independent_vertices
from jacobian.math.graphs._independence_threshold import (
    decide_threshold,
    earlier_selection,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._rup_solver import (
    MAX_REFUTATION_BYTES,
    FeasibleSelection,
    UnfinishedSelection,
)

_Proof = Annotated[str, Field(min_length=1, max_length=MAX_REFUTATION_BYTES)]
_Witness = Annotated[tuple[StrictInt, ...], Field(max_length=128)]
_Block = Annotated[tuple[StrictInt, ...], Field(min_length=2, max_length=128)]


class DisjointBlockBound(StrictModel):
    cliques: Annotated[tuple[_Block, ...], Field(max_length=64)]
    cycles: Annotated[tuple[_Block, ...], Field(max_length=42)]

    def upper_size(self, order: int) -> int:
        # A clique allows one vertex. Each chosen cycle vertex excludes its
        # distinct cyclic successor, so a cycle allows at most floor(k / 2).
        saved = sum(len(clique) - 1 for clique in self.cliques)
        saved += sum((len(cycle) + 1) // 2 for cycle in self.cycles)
        return order - saved


class RefutedUpperBound(StrictModel):
    refutation: _Proof


class IncompleteSearch(StrictModel):
    status: Literal["INCOMPLETE"] = "INCOMPLETE"
    witness: _Witness
    reason: Literal["WALL_TIME", "SOLVER_UNKNOWN"]


class Maximum(StrictModel):
    status: Literal["MAXIMUM"] = "MAXIMUM"
    witness: _Witness
    upper: DisjointBlockBound | RefutedUpperBound


class CanonicalMaximum(StrictModel):
    status: Literal["CANONICAL_MAXIMUM"] = "CANONICAL_MAXIMUM"
    witness: _Witness
    upper: DisjointBlockBound | RefutedUpperBound
    earlier_refutation: _Proof


search_outcome: TypeAdapter[IncompleteSearch | Maximum | CanonicalMaximum] = (
    TypeAdapter(
        Annotated[
            IncompleteSearch | Maximum | CanonicalMaximum, Field(discriminator="status")
        ]
    )
)


def _initial_bounds(
    graph: SimpleUndirectedGraph,
) -> tuple[tuple[int, ...], DisjointBlockBound]:
    if not graph.edges:
        return tuple(range(len(graph.vertices))), DisjointBlockBound(
            cliques=(), cycles=()
        )
    import networkx as nx

    vertex_index = {vertex: i for i, vertex in enumerate(graph.vertices)}
    witness = {vertex_index[vertex] for vertex in _greedy_independent_vertices(graph)}
    network: nx.Graph[int] = nx.Graph()
    network.add_edges_from(
        (vertex_index[left], vertex_index[right]) for left, right in graph.edges
    )
    cycles: list[tuple[int, ...]] = []
    for component in nx.connected_components(network):
        if any(network.degree[vertex] != 2 for vertex in component):
            continue
        first = min(component)
        cycle = [first]
        previous, current = first, min(network[first])
        while current != first:
            cycle.append(current)
            previous, current = (
                current,
                next(v for v in network[current] if v != previous),
            )
        cycles.append(tuple(cycle))
        witness.difference_update(component)
        witness.update(cycle[::2][: len(cycle) // 2])

    network.remove_nodes_from(vertex for cycle in cycles for vertex in cycle)
    available = set(network)
    cliques: list[tuple[int, ...]] = []
    by_degree = sorted(network, key=lambda i: (network.degree[i], graph.vertices[i]))
    for vertex in by_degree:
        if vertex not in available:
            continue
        clique = [vertex]
        for neighbor in network[vertex]:
            if neighbor in available and all(
                other in network[neighbor] for other in clique
            ):
                clique.append(neighbor)
        if len(clique) > 1:
            cliques.append(tuple(clique))
        available.difference_update(clique)

    order = len(graph.vertices)
    bound = DisjointBlockBound(cliques=tuple(cliques), cycles=tuple(cycles))
    if bound.upper_size(order) != len(witness):
        matching = nx.max_weight_matching(network, maxcardinality=True)
        pairs = tuple(tuple(sorted(edge)) for edge in sorted(matching))
        matching_bound = DisjointBlockBound(cliques=pairs, cycles=tuple(cycles))
        if matching_bound.upper_size(order) < bound.upper_size(order):
            bound = matching_bound
    return tuple(sorted(witness)), bound


def _maximum(graph: SimpleUndirectedGraph, proof: Path) -> Maximum | IncompleteSearch:
    witness, blocks = _initial_bounds(graph)
    upper: DisjointBlockBound | RefutedUpperBound = blocks
    upper_size = blocks.upper_size(len(graph.vertices))
    while len(witness) < upper_size:
        threshold = (len(witness) + upper_size + 1) // 2
        decision = decide_threshold(graph, threshold, proof)
        if isinstance(decision, UnfinishedSelection):
            return IncompleteSearch(witness=witness, reason=decision.reason)
        if isinstance(decision, FeasibleSelection):
            if not threshold <= len(decision.indices) <= upper_size:
                raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
            witness = decision.indices
        else:
            upper_size = threshold - 1
            upper = RefutedUpperBound(refutation=decision.additions)
    # For a refuted threshold, the retained proof is for exactly upper_size + 1.
    return Maximum(witness=witness, upper=upper)


def search_maximum(
    graph: SimpleUndirectedGraph, proof: Path, *, canonical: bool
) -> IncompleteSearch | Maximum | CanonicalMaximum:
    optimum = _maximum(graph, proof)
    if not canonical or isinstance(optimum, IncompleteSearch):
        return optimum

    first = earlier_selection(graph, optimum.witness)
    if isinstance(first, UnfinishedSelection):
        return IncompleteSearch(witness=optimum.witness, reason=first.reason)
    if len(first.indices) != len(optimum.witness):
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    decision = decide_threshold(
        graph, len(first.indices), proof, earlier_than=first.indices
    )
    if isinstance(decision, UnfinishedSelection):
        return IncompleteSearch(witness=first.indices, reason=decision.reason)
    if isinstance(decision, FeasibleSelection):
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    return CanonicalMaximum(
        witness=first.indices,
        upper=optimum.upper,
        earlier_refutation=decision.additions,
    )
