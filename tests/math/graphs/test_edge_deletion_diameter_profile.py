"""Tests for edge-deletion diameter profile."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from itertools import combinations, pairwise

import pytest
from pydantic import ValidationError

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    bind_request_deadline,
    request_cancellation,
    request_execution,
)
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.edge_deletion_diameter_profile import (
    EdgeDeletionDiameterProfileResult,
    edge_deletion_diameter_profile,
)
from jacobian.math.graphs.edge_deletion_diameter_profile.operations import (
    MAX_RETAINED_LABEL_CHARACTERS,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def _graph(
    vertices: Sequence[str], edges: Sequence[Sequence[str]]
) -> SimpleUndirectedGraph:
    return SimpleUndirectedGraph(
        vertices=tuple(vertices),
        edges=tuple((edge[0], edge[1]) for edge in edges),
    )


def _independent_diameter(
    vertices: tuple[str, ...], edges: tuple[tuple[str, str], ...]
) -> int | None:
    """Return eccentricity-max diameter, or None when the graph is disconnected."""

    adjacency: dict[str, list[str]] = {vertex: [] for vertex in vertices}
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    eccentricities: list[int] = []
    for start in vertices:
        distances = {start: 0}
        queue = deque([start])
        while queue:
            vertex = queue.popleft()
            for neighbor in adjacency[vertex]:
                if neighbor in distances:
                    continue
                distances[neighbor] = distances[vertex] + 1
                queue.append(neighbor)
        if len(distances) != len(vertices):
            return None
        eccentricities.append(max(distances.values()))
    return max(eccentricities)


def _assert_defining_invariant(graph: SimpleUndirectedGraph) -> None:
    result = edge_deletion_diameter_profile(graph)
    assert result.source_diameter == _independent_diameter(graph.vertices, graph.edges)
    assert len(result.entries) == len(graph.edges)
    for index, entry in enumerate(result.entries):
        assert (entry.edge_index, entry.edge) == (index, graph.edges[index])
        remaining = tuple(
            edge for edge_index, edge in enumerate(graph.edges) if edge_index != index
        )
        independent = _independent_diameter(graph.vertices, remaining)
        if independent is None:
            assert entry.result == "DISCONNECTED"
            assert entry.diameter is None
        else:
            assert entry.result == "DIAMETER"
            assert entry.diameter == independent
            assert independent >= result.source_diameter


def test_every_connected_graph_through_four_vertices_matches_independent_deletions() -> (
    None
):
    for size in range(1, 5):
        vertices = tuple(map(str, range(size)))
        possible = tuple(combinations(vertices, 2))
        for count in range(len(possible) + 1):
            for edges in combinations(possible, count):
                if _independent_diameter(vertices, edges) is not None:
                    _assert_defining_invariant(_graph(vertices, edges))


def test_disconnected_rejected() -> None:
    g = _graph(["0", "1", "2"], [["0", "1"]])
    with pytest.raises(OperationDomainValidationError) as exc_info:
        edge_deletion_diameter_profile(g)
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.edge_deletion_diameter.not_connected"
    )


def test_empty_graph_rejected() -> None:
    g = SimpleUndirectedGraph(vertices=(), edges=())
    with pytest.raises(OperationDomainValidationError) as exc_info:
        edge_deletion_diameter_profile(g)
    assert (
        exc_info.value.errors()[0]["type"] == "graph.edge_deletion_diameter.empty_graph"
    )


def test_json_round_trip() -> None:
    g = _graph(["0", "1", "2"], [["0", "1"], ["1", "2"], ["0", "2"]])
    result = edge_deletion_diameter_profile(g)
    json_val = result.model_dump_json()
    replay = type(result).model_validate_json(json_val, strict=True)
    assert replay == result


def test_singleton_has_zero_diameter_and_round_trips() -> None:
    """A connected singleton has eccentricity 0; the public schema must retain it."""

    result = edge_deletion_diameter_profile(_graph(["v"], []))
    assert isinstance(result, EdgeDeletionDiameterProfileResult)
    assert result.source_diameter == 0
    assert result.entries == ()
    replay = type(result).model_validate_json(result.model_dump_json(), strict=True)
    assert replay == result
    assert replay.source_diameter == 0


@pytest.mark.parametrize("cycle", [False, True])
def test_long_path_with_an_optional_triangle_charges_only_connected_deletions(
    cycle: bool,
) -> None:
    size = 420
    vertices = tuple(f"{i:03d}" for i in range(size))
    edges = list(pairwise(vertices))
    if cycle:
        edges.append((vertices[0], vertices[2]))
    result = edge_deletion_diameter_profile(_graph(vertices, edges))
    assert result.source_diameter == size - 1 - int(cycle)
    expected = (
        {
            (vertices[0], vertices[1]): size - 2,
            (vertices[0], vertices[2]): size - 1,
            (vertices[1], vertices[2]): size - 1,
        }
        if cycle
        else {}
    )
    for entry in result.entries:
        assert entry.diameter == expected.get(entry.edge)
        assert entry.result == (
            "DIAMETER" if entry.edge in expected else "DISCONNECTED"
        )


@pytest.mark.parametrize("source,deleted", [(0, 2), (3, 2), (2, 1), (1, 3)])
def test_decoded_diameters_respect_graph_order_and_deletion_monotonicity(
    source: int, deleted: int
) -> None:
    graph = _graph(("a", "b", "c"), (("a", "b"), ("a", "c"), ("b", "c")))
    raw = edge_deletion_diameter_profile(graph).model_dump(mode="json")
    raw["source_diameter"] = source
    raw["entries"][0]["diameter"] = deleted
    with pytest.raises(ValidationError, match="diameter"):
        EdgeDeletionDiameterProfileResult.model_validate(raw)


@pytest.mark.parametrize("remove_edge", [True, False])
def test_decoded_connected_profile_respects_the_minimum_edge_count(
    remove_edge: bool,
) -> None:
    result = edge_deletion_diameter_profile(_graph(("a", "b"), (("a", "b"),)))
    payload = result.model_dump(mode="json")
    if remove_edge:
        payload["graph"]["edges"] = []
        payload["entries"] = []
        expected = "graph.connected_edge_count"
    else:
        payload["entries"][0].update(result="DIAMETER", diameter=1)
        expected = "graph.tree_deletion"
    with pytest.raises(ValidationError) as exc:
        EdgeDeletionDiameterProfileResult.model_validate(payload)
    assert exc.value.errors()[0]["type"] == expected


def test_work_bound_charges_per_vertex_traversals() -> None:
    """Forgetting the n eccentricity factor would admit this complete graph."""

    vertex_count = 50
    vertices = [f"{index:02d}" for index in range(vertex_count)]
    edges = [
        [vertices[left], vertices[right]]
        for left in range(vertex_count)
        for right in range(left + 1, vertex_count)
    ]
    with pytest.raises(OperationDomainValidationError) as exc_info:
        edge_deletion_diameter_profile(_graph(vertices, edges))
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.edge_deletion_diameter.work_exceeds_bound"
    )


def test_native_result_accepts_retained_labels_at_character_bound() -> None:
    graph = _graph(["x" * MAX_RETAINED_LABEL_CHARACTERS], [])
    result = edge_deletion_diameter_profile(graph)
    assert result.source_diameter == 0
    assert result.graph == graph


def test_native_result_rejects_labels_above_retained_character_bound() -> None:
    graph = _graph(["x" * (MAX_RETAINED_LABEL_CHARACTERS + 1)], [])
    with pytest.raises(OperationDomainValidationError) as exc_info:
        edge_deletion_diameter_profile(graph)
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.edge_deletion_diameter.retained_labels_exceed_bound"
    )


def test_entry_projections_count_toward_the_retained_label_bound() -> None:
    label = "x" * (MAX_RETAINED_LABEL_CHARACTERS // 3 + 1)
    graph = _graph([f"a{label}", f"b{label}"], [[f"a{label}", f"b{label}"]])
    with pytest.raises(OperationDomainValidationError) as exc_info:
        edge_deletion_diameter_profile(graph)
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.edge_deletion_diameter.retained_labels_exceed_bound"
    )


def test_cancellation_is_observed_during_the_deletion_loop() -> None:
    class _CancelAfter:
        def __init__(self, remaining: int) -> None:
            self.remaining = remaining

        def is_set(self) -> bool:
            if self.remaining <= 0:
                return True
            self.remaining -= 1
            return False

    graph = _graph(["0", "1", "2"], [["0", "1"], ["0", "2"], ["1", "2"]])
    with (
        request_execution(time.monotonic()),
        request_cancellation(_CancelAfter(2)),
        pytest.raises(
            OperationExecutionCancelledError,
            match="during edge-deletion diameter profile",
        ),
    ):
        edge_deletion_diameter_profile(graph)


def test_expired_owner_deadline_is_observed_before_admission() -> None:
    graph = _graph(["0", "1"], [["0", "1"]])
    with request_execution(time.monotonic()):
        bind_request_deadline(time.monotonic() - 1)
        with pytest.raises(
            OperationExecutionTimeoutError,
            match="before edge-deletion diameter admission",
        ):
            edge_deletion_diameter_profile(graph)
