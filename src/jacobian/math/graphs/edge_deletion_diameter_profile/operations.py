"""Kernel for edge-deletion diameter profile."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import cast

import networkx as nx

from jacobian._execution import (
    bind_request_deadline,
    current_request_execution,
    request_checkpoint,
    request_execution,
)
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs._networkx import graph_from_value
from jacobian.math.graphs.edge_deletion_diameter_profile._models import (
    EdgeDeletionDiameterEntry,
    EdgeDeletionDiameterProfileResult,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph

MAX_EDGE_DELETION_DIAMETER_WORK = 50_000_000
MAX_RETAINED_LABEL_CHARACTERS = 1_000_000
_OWNER_DEADLINE_SECONDS = 3600.0


def _require_work(work: int) -> None:
    if work > MAX_EDGE_DELETION_DIAMETER_WORK:
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.edge_deletion_diameter.work_exceeds_bound",
            message="edge-deletion diameter profile exceeds the traversal work bound",
        )


def _admit(graph: SimpleUndirectedGraph) -> nx.Graph[str]:
    vertex_count = len(graph.vertices)
    edge_count = len(graph.edges)
    if vertex_count == 0:
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.edge_deletion_diameter.empty_graph",
            message="graph must be nonempty",
        )
    _require_work(vertex_count + edge_count)
    # Each edge appears once in the retained source and once in the profile.
    characters = sum(map(len, graph.vertices)) + 2 * sum(
        len(left) + len(right) for left, right in graph.edges
    )
    if characters > MAX_RETAINED_LABEL_CHARACTERS:
        raise OperationDomainValidationError(
            location=("graph", "vertices"),
            code="graph.edge_deletion_diameter.retained_labels_exceed_bound",
            message=(
                "edge-deletion diameter profile source and entry labels exceed "
                "the retained-character bound"
            ),
        )
    backend_graph = graph_from_value(graph)
    if not nx.is_connected(backend_graph):
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.edge_deletion_diameter.not_connected",
            message="graph must be connected",
        )
    return backend_graph


def edge_deletion_diameter_profile(
    graph: SimpleUndirectedGraph,
) -> EdgeDeletionDiameterProfileResult:
    execution = current_request_execution()
    if execution is None:
        with request_execution(time.monotonic()):
            return edge_deletion_diameter_profile(graph)
    if execution.deadline is None:
        bind_request_deadline(execution.started_at + _OWNER_DEADLINE_SECONDS)
    request_checkpoint("before edge-deletion diameter admission")
    backend_graph = _admit(graph)
    n, m = len(graph.vertices), len(graph.edges)
    if m == n - 1:
        # Connectivity was established at admission, so every edge is a bridge.
        _require_work(3 * (n + m))
        distances = nx.single_source_shortest_path_length(
            backend_graph, graph.vertices[0]
        )
        endpoint = max(distances, key=distances.__getitem__)
        source_diameter = max(
            nx.single_source_shortest_path_length(backend_graph, endpoint).values()
        )
        bridges = set(graph.edges)
    else:
        bridge_edges = cast(Iterable[tuple[str, str]], nx.bridges(backend_graph))
        bridges = {(min(u, v), max(u, v)) for u, v in bridge_edges}
        # Two linear passes for connectivity and bridges. Only connected
        # deletions need the n BFS traversals used by the diameter kernel.
        _require_work((2 + n * (1 + m - len(bridges))) * (n + m))
        source_diameter = int(nx.diameter(backend_graph))

    entries: list[EdgeDeletionDiameterEntry] = []
    for idx, edge in enumerate(graph.edges):
        request_checkpoint("during edge-deletion diameter profile")
        if edge in bridges:
            entry = EdgeDeletionDiameterEntry(
                edge=edge, edge_index=idx, result="DISCONNECTED"
            )
        else:
            backend_graph.remove_edge(*edge)
            diameter = int(nx.diameter(backend_graph))
            backend_graph.add_edge(*edge)
            entry = EdgeDeletionDiameterEntry(
                edge=edge, edge_index=idx, result="DIAMETER", diameter=diameter
            )
        entries.append(entry)
    return EdgeDeletionDiameterProfileResult._from_kernel(
        graph=graph,
        source_diameter=source_diameter,
        entries=tuple(entries),
    )


__all__ = [
    "MAX_EDGE_DELETION_DIAMETER_WORK",
    "MAX_RETAINED_LABEL_CHARACTERS",
    "edge_deletion_diameter_profile",
]
